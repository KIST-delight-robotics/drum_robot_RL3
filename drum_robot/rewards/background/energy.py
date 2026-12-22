"""energy: mechanical work of the action joints (state/joint_work.py).

    energy = weight * sum_j p_j work_j      work_j: |torque * joint velocity| summed over the physics steps [J]

p_j, the price of joint j's work, is 1 for every joint unless the shares below are set. Then
p_j ~ 1 / (the share of the work wanted from joint j), scaled to a mean of 1 over the joints: a
joint asked for a large share is cheap, so the policy uses it first, and uses a dear joint only
where it is needed. A share is of the work of the whole robot: share_waist for the waist, and
per arm share_shoulder (split between shoulder_1 and shoulder_2), share_elbow, share_wrist. They
sum to 1 over the robot (waist + 2 x the arm shares).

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
    # Wanted shares of the work; all 0: every joint's work costs the same.
    share_waist: float = 0.0
    share_shoulder: float = 0.0  # per arm, both shoulder joints
    share_elbow: float = 0.0  # per arm
    share_wrist: float = 0.0  # per arm

    def __post_init__(self):
        check(self)
        shares = self.shares()
        if any(s != 0 for s in shares.values()):
            if not all(s > 0 for s in shares.values()):
                raise ValueError(f"EnergyCfg shares {shares}: expected all above 0, or all 0")
            total = self.share_waist + 2 * (self.share_shoulder + self.share_elbow + self.share_wrist)
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"EnergyCfg shares {shares}: waist + 2 x (shoulder + elbow + wrist) = {total:g}, expected 1")

    def shares(self) -> dict:
        return {"waist": self.share_waist, "shoulder": self.share_shoulder, "elbow": self.share_elbow, "wrist": self.share_wrist}


def prices(cfg: EnergyCfg, joint_names: list[str] | None, device=None) -> torch.Tensor | None:
    """(A,) price of each action joint's work, mean 1; None if the shares are not set."""
    if joint_names is None or cfg.share_waist == 0:
        return None
    share = []
    for name in joint_names:
        if name.startswith("waist"):
            share.append(cfg.share_waist)
        elif "shoulder" in name:
            share.append(cfg.share_shoulder / 2)
        elif "elbow" in name:
            share.append(cfg.share_elbow)
        elif "wrist" in name:
            share.append(cfg.share_wrist)
        else:
            raise ValueError(f"energy prices: joint {name!r} is not a waist, shoulder, elbow or wrist joint")
    price = 1.0 / torch.tensor(share, device=device)
    return price / price.mean()


class Energy:
    def __init__(self, cfg: EnergyCfg, joint_names: list[str] | None = None, device=None):
        """joint_names: the action joints, for the prices; None: every joint costs the same."""
        self.cfg = cfg
        self.price = prices(cfg, joint_names, device)

    def compute(self, work: torch.Tensor, limited: torch.Tensor, segments: dict, hand_joints: torch.Tensor,
                policy_dt: float, terms: dict, stats: dict):
        """work, limited: (N, A) `JointWork` of the policy step. segments: Schedule.segments, (N, 2)
        per hand. hand_joints: (2, A) bool, the joints of the left and the right arm."""
        priced = work if self.price is None else work * self.price.to(work.device)
        terms["energy"] = self.cfg.weight * priced.sum(dim=1)
        stats["joint_work"] = work
        stats["torque_limited"] = limited
        arm = work @ hand_joints.float().T  # (N, 2)
        for segment in SEGMENTS:
            mask = segments[segment]
            stats[f"arm_work_{segment}"] = (arm * mask).sum(dim=1)
            stats[f"arm_time_{segment}"] = mask.sum(dim=1) * policy_dt
