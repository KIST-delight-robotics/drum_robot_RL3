"""idle: how far a hand with nothing to play soon is outside the free sphere around its idle
point over the snare. Distance only; when it counts is schedule.py's.

    E_idle = max(d - free_radius, 0) [m]     d: tip to idle point
        0 anywhere in the sphere, so the hand need not sit on one point; outside it grows
        with the distance, so the pull back is the same however far the hand is.
Keeping still is left to action_rate and energy (rewards/background).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check


@dataclass
class IdleCfg:
    """Idle point: from the snare centre, offset to the hand's side, back towards the waist,
    height above the head. Ratios are of the snare head radius. The sticks hover over the snare,
    ready; much lower, the left wrist and the right shoulder_2 have to sit at their limits."""
    offset_ratio: float = 0.4  # left / right, so that the hands do not cross
    back_ratio: float = 0.2    # towards the waist
    height: float = 0.10       # [m] above the head
    free_radius: float = 0.05  # [m] no penalty within this distance of the idle point

    def __post_init__(self):
        check(self, above_zero=("height", "free_radius"), at_least_zero=("offset_ratio", "back_ratio"))
        if self.free_radius >= self.height:
            raise ValueError("IdleCfg: free_radius has to be below height, so that the sphere stays above the head")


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

    def excess(self, tip_pos: torch.Tensor) -> torch.Tensor:
        """E_idle, (N, 2) [m], 0 or more. tip_pos: (N, 2, 3) tips."""
        d = (tip_pos - (self.centres + self.cfg.height * self.normal)).norm(dim=-1)
        return (d - self.cfg.free_radius).clamp(min=0.0)
