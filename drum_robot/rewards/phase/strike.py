"""strike: in the last moments before a hit (aim_start to aim_free, by the scheduled hit time) the
tip is asked to head for the drum's valid contact region, per policy step. Inside it Q_strike is
exactly 1: where in the region is the policy's choice.

    Q_strike = 1 / (1 + (e / sigma_radius)^2)
        pad:    e = max(0, r - radius_ratio * R), r of the tip centre projected on the head
                along its normal, from the centre (hit_detector.CENTER_LIMIT, same point)
        cymbal: e = max(0, r - (R + cymbal_margin)), r of the point where the tip, going on at
                its velocity, comes to the contact height; the projection while it rises or
                comes down slower than v_min
    w = smoothstep up from aim_start to aim_full, 1 to aim_end, down to aim_free, 0 after
        (the hit itself is paid by `hit`)

Why these points (docs/measurements/2026-12-17_strike_aim): a pad is struck nearly straight down,
so the projection seldom calls a normal hit outside; a cymbal's edge is struck from above and
outside, where the projection lies off the cymbal until the last moments and the straight line
does not. How high the stick goes and how it comes down are backswing.py's and downstroke.py's.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import CONTACT_HEIGHT, Aim, check, smoothstep



@dataclass
class StrikeCfg:
    radius_ratio: float = 0.8      # of R, a pad's region (hit_detector.CENTER_LIMIT)
    cymbal_margin: float = 0.0075  # [m] beyond a cymbal's R: the tip radius
    sigma_radius: float = 0.03     # [m]
    v_min: float = 0.2             # [m/s] towards the head, below it a cymbal's tip is projected
    # Times before the scheduled hit [s] of the weight w.
    aim_start: float = 0.06
    aim_full: float = 0.04
    aim_end: float = 0.03
    aim_free: float = 0.01

    def __post_init__(self):
        check(self, above_zero=("radius_ratio", "sigma_radius", "v_min"), at_least_zero=("cymbal_margin",))
        if not 0 <= self.aim_free < self.aim_end <= self.aim_full < self.aim_start:
            raise ValueError("StrikeCfg: expected 0 <= aim_free < aim_end <= aim_full < aim_start")


def in_plane(x: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """(N, 2) length of x (N, 2, 3) in the plane of normal (N, 2, 3)."""
    return (x - (x * normal).sum(dim=-1, keepdim=True) * normal).norm(dim=-1)


class Strike:
    """No state of its own: the quality and the weight of each step."""

    def __init__(self, cfg: StrikeCfg, num_envs: int, device):
        self.cfg = cfg

    def quality(self, aim: Aim, tip_vel: torch.Tensor) -> torch.Tensor:
        """(N, 2) from 0 to 1. tip_vel: (N, 2, 3) world frame."""
        cfg = self.cfg
        n = aim.normal
        height = (aim.to_centre * n).sum(dim=-1) - CONTACT_HEIGHT
        down = -(tip_vel * n).sum(dim=-1)
        ahead = down >= cfg.v_min
        t = torch.where(ahead, height.clamp(min=0.0) / torch.where(ahead, down, 1.0), 0.0)  # 0: the projection
        r_pad = in_plane(aim.to_centre, n)
        r_cymbal = in_plane(aim.to_centre + tip_vel * t[..., None], n)
        error = torch.where(aim.cymbal, (r_cymbal - (aim.radius + cfg.cymbal_margin)).clamp(min=0.0),
                            (r_pad - cfg.radius_ratio * aim.radius).clamp(min=0.0))
        return 1.0 / (1.0 + (error / cfg.sigma_radius).square())

    def weight(self, aim: Aim) -> torch.Tensor:
        """(N, 2) w from 0 to 1, 0 for a hand without a hit."""
        cfg, t = self.cfg, aim.time
        rise = smoothstep((cfg.aim_start - t) / (cfg.aim_start - cfg.aim_full))
        fall = smoothstep((t - cfg.aim_free) / (cfg.aim_end - cfg.aim_free))
        return aim.has_hit * rise * fall
