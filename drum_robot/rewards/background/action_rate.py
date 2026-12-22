"""action_rate: change of the action from the last policy step, per joint.

    action_rate = weight * sum_j s_j (a_j - a_prev_j)^2
    s_j = waist_scale for the waist (the joints of neither arm), 1 for the arms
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
    waist_scale: float = 1.0  # the waist's change counts this much

    def __post_init__(self):
        check(self)
        if not self.waist_scale >= 0:
            raise ValueError(f"ActionRateCfg.waist_scale = {self.waist_scale!r}: expected a value of at least 0")


class ActionRate:
    def __init__(self, cfg: ActionRateCfg, hand_joints: torch.Tensor | None = None):
        """hand_joints: (2, A) bool, the joints of each arm; None: every joint counts 1."""
        self.cfg = cfg
        self.scale = None if hand_joints is None else torch.where(hand_joints.any(dim=0), 1.0, cfg.waist_scale)

    def compute(self, actions: torch.Tensor, last_actions: torch.Tensor, terms: dict):
        """actions, last_actions: (N, A) actions of this and of the last policy step."""
        change = (actions - last_actions).square()
        if self.scale is not None:
            change = change * self.scale
        terms["action_rate"] = self.cfg.weight * change.sum(dim=1)
