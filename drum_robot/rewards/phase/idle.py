"""idle: how close a hand with nothing to play soon is to its idle point over the snare.
Quality only; when it counts is schedule.py's.

    Q_idle = (r^2 - d^2) / (r^2 + d^2)      d: tip to idle point, r = IdleCfg.radius
        d = 0: +1,  d = r: 0,  large d: -1 (already -0.96 at 10 cm: nearly flat far away)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check


@dataclass
class IdleCfg:
    """Idle point: from the snare centre, offset to the hand's side, back towards the waist,
    height above the head. Ratios are of the snare head radius. Estimates; reach not checked."""
    offset_ratio: float = 0.4  # left / right, so that the hands do not cross
    back_ratio: float = 0.2    # towards the waist
    height: float = 0.045      # [m] above the head
    radius: float = 0.015      # [m] distance where Q = 0 (3 to 6 cm above the head)

    def __post_init__(self):
        check(self, above_zero=("height", "radius"), at_least_zero=("offset_ratio", "back_ratio"))
        if self.radius >= self.height:
            raise ValueError("IdleCfg: radius has to be below height, so that the sphere stays above the head")


class Idle:
    """The idle point of each hand, (N, 2, 3), set by `place`."""

    def __init__(self, cfg: IdleCfg, num_envs: int, device):
        self.cfg = cfg
        self.centres = torch.zeros(num_envs, 2, 3, device=device)  # on the head plane, world frame
        self.normal = torch.tensor([0.0, 0.0, 1.0], device=device)  # snare head normal

    def place(self, snare_pos: torch.Tensor, snare_radius: float, snare_normal: torch.Tensor, waist_pos: torch.Tensor):
        """snare_pos, waist_pos: (N, 3) snare head centre and waist joint. snare_normal: (3,)."""
        cfg = self.cfg
        ahead = snare_pos - waist_pos  # waist to snare, horizontal unit vector
        ahead[:, 2] = 0.0
        ahead = ahead / ahead.norm(dim=-1, keepdim=True)
        right = torch.stack([ahead[:, 1], -ahead[:, 0], torch.zeros_like(ahead[:, 0])], dim=-1)  # the robot's right
        offset = cfg.offset_ratio * snare_radius * right
        back = cfg.back_ratio * snare_radius * ahead
        self.centres.copy_(torch.stack([snare_pos - offset - back, snare_pos + offset - back], dim=1))
        self.normal = snare_normal

    def quality(self, tip_pos: torch.Tensor) -> torch.Tensor:
        """(N, 2) from -1 to 1. tip_pos: (N, 2, 3) tips."""
        d2 = (tip_pos - (self.centres + self.cfg.height * self.normal)).square().sum(dim=-1)
        r2 = self.cfg.radius ** 2
        return (r2 - d2) / (r2 + d2)
