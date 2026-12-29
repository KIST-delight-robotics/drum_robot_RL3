"""arm_comfort: shoulder and elbow joints outside a comfortable range, per second and joint. A faint
background cost: it picks the comfortable way among ways that play equally well, so that a turn the
shoulders would make is left to the waist.

    arm_comfort = weight * dt * sum_j e_j^2 / (scale^2 + e_j^2)
    e_j = how far joint j is outside its range in COMFORT_DEG [rad], 0 inside

0 inside the range, never more than |weight| * dt per joint: an arm may still go anywhere it needs.

shoulder_1_weight, shoulder_2_weight and elbow_weight, when not 0, replace this for those joints by
a cost that keeps growing, so that a far drum is reached with the waist rather than the shoulder,
and not by straightening the elbow:

    weight_k * dt * sum_j (sqrt(1 + (e_j / scale)^2) - 1)

About the same as the first up to e = scale, then about linear in e.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check

TERMS = ["arm_comfort"]
# Per action joint: whether it is inside its comfortable range (joints without one: 0).
STATS = {"comfort_inside": "joint"}

# Simulator angles [deg] (robot_cfg.py has the directions). From the start pose (shoulder_1 -90,
# shoulder_2 0): shoulder_1 40 inward, 15 outward; shoulder_2 50 forward, 15 backward (user, 12-22).
# Elbows: 0 straight, bent + for the left and - for the right; 60 to 110 deg bent (user, 12-29).
COMFORT_DEG = {
    "left_shoulder_1": (-105.0, -50.0),
    "right_shoulder_1": (-130.0, -75.0),
    "left_shoulder_2": (-15.0, 50.0),
    "right_shoulder_2": (-50.0, 15.0),
    "left_elbow": (60.0, 110.0),
    "right_elbow": (-110.0, -60.0),
}


@dataclass
class ArmComfortCfg:
    weight: float = -0.01
    scale: float = math.radians(15.0)  # [rad] where the cost reaches half of its most
    shoulder_1_weight: float = 0.0  # 0: shoulder_1 as the others; else its weight, growing cost
    shoulder_2_weight: float = 0.0  # the same for shoulder_2
    elbow_weight: float = 0.0  # the same for the elbows

    def __post_init__(self):
        check(self, above_zero=("scale",))
        for name in ("weight", "shoulder_1_weight", "shoulder_2_weight", "elbow_weight"):
            if getattr(self, name) > 0:
                raise ValueError(f"ArmComfortCfg.{name} = {getattr(self, name)!r}: expected a value of at most 0")


class ArmComfort:
    def __init__(self, cfg: ArmComfortCfg, joint_names: list[str] | None, joint_limits: torch.Tensor | None):
        """joint_names: the action joints. joint_limits: (A, 2) their limits [rad]. None: no cost."""
        self.cfg = cfg
        self.listed = None
        if joint_names is None or joint_limits is None:
            return
        device = joint_limits.device
        lo = torch.full((len(joint_names),), -math.inf, device=device)
        hi = torch.full((len(joint_names),), math.inf, device=device)
        for i, name in enumerate(joint_names):
            if name in COMFORT_DEG:
                lo[i], hi[i] = (math.radians(a) for a in COMFORT_DEG[name])
        self.lo, self.hi = lo, hi
        self.listed = torch.isfinite(lo).float()
        self.joint_of = {k: torch.tensor([n.endswith(f"shoulder_{k}") for n in joint_names], device=device) for k in (1, 2)}
        self.joint_of["elbow"] = torch.tensor([n.endswith("elbow") for n in joint_names], device=device)
        self.low, self.span = joint_limits[:, 0], joint_limits[:, 1] - joint_limits[:, 0]

    def compute(self, joint_pos: torch.Tensor, policy_dt: float, terms: dict, stats: dict):
        """joint_pos: (N, A) action joints, -1 at the lower limit, +1 at the upper."""
        if self.listed is None:
            terms["arm_comfort"] = torch.zeros(joint_pos.shape[0], device=joint_pos.device)
            stats["comfort_inside"] = torch.zeros_like(joint_pos)
            return
        angle = self.low + 0.5 * (joint_pos + 1.0) * self.span
        e = torch.maximum(self.lo - angle, angle - self.hi).clamp(min=0.0)  # inf bounds: 0
        q = e.square() / (self.cfg.scale ** 2 + e.square())
        weight = torch.full_like(self.lo, self.cfg.weight)
        for k, w in ((1, self.cfg.shoulder_1_weight), (2, self.cfg.shoulder_2_weight), ("elbow", self.cfg.elbow_weight)):
            if w != 0:
                growing = torch.sqrt(1.0 + (e / self.cfg.scale).square()) - 1.0
                q = torch.where(self.joint_of[k], growing, q)
                weight = torch.where(self.joint_of[k], w, weight)
        terms["arm_comfort"] = policy_dt * (q * weight).sum(dim=1)
        stats["comfort_inside"] = (e == 0).float() * self.listed
