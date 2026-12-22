"""energy: mechanical work of the action joints (state/joint_work.py).

    energy = weight * sum_j s_j work_j      work_j: |torque * joint velocity| summed over the physics steps [J]
    s_j = waist_scale for the waist (the joints of neither arm), 1 for the arms

The torque is an estimate; this is the work of the motion, not the power the motors draw. The
work holds the time already, so it is not multiplied by policy_dt.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check
from drum_robot.rewards.phase import SEGMENTS

TERMS = ["energy"]
# Per action joint: work [J], physics steps with the torque at its limit.
# Per arm (its joints, not the waist), split by that hand's segment weights (Schedule.segments):
# work [J] and time [s], both arms summed.
STATS = {"joint_work": "joint", "torque_limited": "joint"}
STATS.update({f"arm_{what}_{segment}": "env" for what in ("work", "time") for segment in SEGMENTS})


@dataclass
class EnergyCfg:
    # Per J. A trained policy used about 64 W, 35 J a hit; a stroke costs about 0.03, a hit pays 2.
    weight: float = -0.015
    waist_scale: float = 1.0  # the waist's work counts this much

    def __post_init__(self):
        check(self)
        if not self.waist_scale >= 0:
            raise ValueError(f"EnergyCfg.waist_scale = {self.waist_scale!r}: expected a value of at least 0")


class Energy:
    def __init__(self, cfg: EnergyCfg):
        self.cfg = cfg

    def compute(self, work: torch.Tensor, limited: torch.Tensor, segments: dict, hand_joints: torch.Tensor,
                policy_dt: float, terms: dict, stats: dict):
        """work, limited: (N, A) `JointWork` of the policy step. segments: Schedule.segments, (N, 2)
        per hand. hand_joints: (2, A) bool, the joints of the left and the right arm."""
        scale = torch.where(hand_joints.any(dim=0), 1.0, self.cfg.waist_scale)  # (A,)
        terms["energy"] = self.cfg.weight * (work * scale).sum(dim=1)
        stats["joint_work"] = work
        stats["torque_limited"] = limited
        arm = work @ hand_joints.float().T  # (N, 2)
        for segment in SEGMENTS:
            mask = segments[segment]
            stats[f"arm_work_{segment}"] = (arm * mask).sum(dim=1)
            stats[f"arm_time_{segment}"] = mask.sum(dim=1) * policy_dt
