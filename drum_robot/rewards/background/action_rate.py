"""action_rate: change of the action from the last policy step, per joint.

    action_rate = weight * sum_j (a_j - a_prev_j)^2
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check

TERMS = ["action_rate"]
STATS = {}


@dataclass
class ActionRateCfg:
    weight: float = -0.002

    def __post_init__(self):
        check(self)


class ActionRate:
    def __init__(self, cfg: ActionRateCfg):
        self.cfg = cfg

    def compute(self, actions: torch.Tensor, last_actions: torch.Tensor, terms: dict):
        """actions, last_actions: (N, A) actions of this and of the last policy step."""
        terms["action_rate"] = self.cfg.weight * (actions - last_actions).square().sum(dim=1)
