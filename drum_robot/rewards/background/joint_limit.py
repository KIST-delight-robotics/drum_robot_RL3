"""joint_limit: joints near the end of their range, per second and joint.

    joint_limit = weight * dt * sum_j (1 + idle * w_idle_j) * b_j^2
    b_j = max(0, |p_j| - ratio) / (1 - ratio)     p_j: -1 at the lower limit, +1 at the upper

0 within ratio of the range around its centre, all of it at the limit. Up to (1 + idle) times for
a resting arm: it does not lean on a limit while resting; the playing pose is left alone. The
limits and the action range themselves are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check

TERMS = ["joint_limit"]
# Per action joint: whether it is beyond ratio of its range.
STATS = {"joint_near_limit": "joint"}


@dataclass
class JointLimitCfg:
    weight: float = -0.50
    ratio: float = 0.95
    idle: float = 9.0

    def __post_init__(self):
        check(self, at_least_zero=("idle",))
        if not 0 <= self.ratio < 1:
            raise ValueError(f"JointLimitCfg.ratio = {self.ratio!r}: expected 0 <= ratio < 1")


class JointLimit:
    def __init__(self, cfg: JointLimitCfg):
        self.cfg = cfg

    def compute(self, joint_pos: torch.Tensor, idle: torch.Tensor, policy_dt: float, terms: dict, stats: dict):
        """joint_pos: (N, A) action joints, -1 at the lower limit, +1 at the upper. idle: (N, A) w_idle per joint."""
        cfg = self.cfg
        beyond = (joint_pos.abs() - cfg.ratio).clamp(min=0.0) / (1.0 - cfg.ratio)
        terms["joint_limit"] = cfg.weight * policy_dt * ((1.0 + cfg.idle * idle) * beyond.square()).sum(dim=1)
        stats["joint_near_limit"] = (beyond > 0).float()
