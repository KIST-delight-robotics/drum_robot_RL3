"""approach: the hand moves towards its next drum. Only progress is rewarded, not holding a place.

    r_approach = 0.5 * w * (gamma * Phi_t - Phi_(t-1)),  Phi = -a d     per hand, no dt
        w = ScheduleCfg.r_approach [1/m], a: the approach gate of schedule.py (0 while idle)
    d = max(0, |tip - c| - r)                distance outside the target sphere
    c = drum centre + ratio * R * u + height * n
        pad:    u towards the waist,           ratio = pad_offset_ratio (1/3)
        cymbal: u towards its near edge,       ratio = cymbal_offset_ratio (3/4: R/4 in from the edge)
        R: the drum's playing radius, n: its normal

Closer: positive, further: negative, inside the sphere: 0. There is no reward for staying, so
after arriving the hand is free to start its stroke when it likes. Phi is a potential: the sum
over an episode does not depend on the path, so going away and coming back pays nothing, and a
hand far from its drum when a rises from 0 to 1 pays for it then. `progress` (d_prev - d,
dropped when the next hit changes or the hand enters the window) is kept for the metrics only.
Which steps are approach steps is decided by schedule.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import Aim, check



@dataclass
class ApproachCfg:
    """Target sphere over the next drum. First guesses; reach not checked."""
    pad_offset_ratio: float = 1 / 3     # of R, from a pad's centre towards the waist
    pad_height: float = 0.08            # [m] above the head
    pad_radius: float = 0.06            # [m]
    cymbal_offset_ratio: float = 3 / 4  # of R, from a cymbal's centre towards its near edge
    cymbal_height: float = 0.08         # [m] above the cymbal plane
    cymbal_radius: float = 0.06         # [m]
    gamma: float = 0.995                # PPO의 gamma와 같게 (rl/ppo_cfg.py)

    def __post_init__(self):
        check(self, above_zero=("pad_radius", "cymbal_radius"),
              at_least_zero=("pad_offset_ratio", "pad_height", "cymbal_offset_ratio", "cymbal_height"))


class Approach:
    """Keeps d of the last policy step for each hand."""

    def __init__(self, cfg: ApproachCfg, num_envs: int, device):
        self.cfg = cfg
        self.d_prev = torch.zeros(num_envs, 2, device=device)
        self.drum_prev = torch.full((num_envs, 2), -1, dtype=torch.long, device=device)
        self.tick_prev = torch.full((num_envs, 2), -1, dtype=torch.long, device=device)
        self.active_prev = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
        self.phi_prev = torch.zeros(num_envs, 2, device=device)
        self.has_phi = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor):
        self.active_prev[env_ids] = False
        self.has_phi[env_ids] = False

    def distance(self, aim: Aim) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance of each tip outside its target sphere, and to its centre: (N, 2) each [m]."""
        cfg = self.cfg
        cymbal = aim.cymbal[..., None]
        u = torch.where(cymbal, aim.side, aim.toward)
        ratio = torch.where(aim.cymbal, cfg.cymbal_offset_ratio, cfg.pad_offset_ratio)
        height = torch.where(aim.cymbal, cfg.cymbal_height, cfg.pad_height)
        radius = torch.where(aim.cymbal, cfg.cymbal_radius, cfg.pad_radius)
        centre = (aim.to_centre - (ratio * aim.radius)[..., None] * u - height[..., None] * aim.normal).norm(dim=-1)
        return (centre - radius).clamp(min=0.0), centre

    def shaping(self, a: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """gamma * Phi_t - Phi_(t-1), Phi = -a d, (N, 2). a: schedule.py의 a, d: `distance`.
        목표가 바뀌는 스텝도 포함: 에피소드 합이 경로와 무관해 왕복으로 쌓을 수 없음 (Ng et al. 1999).
        리셋 뒤 첫 스텝은 0."""
        phi = -a * d
        paid = torch.where(self.has_phi, self.cfg.gamma * phi - self.phi_prev, 0.0)
        self.phi_prev.copy_(phi)
        self.has_phi.fill_(True)
        return paid

    def progress(self, aim: Aim, active: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """active: (N, 2) bool, the hand is in its approach window this step.
        Returns, (N, 2) each: d_prev - d where the step continues an approach to the same hit
        (else 0); d; the distance to the centre; whether the approach to that hit ended this
        step (the hand went on to its stroke)."""
        d, centre = self.distance(aim)
        same_hit = (aim.drum == self.drum_prev) & (aim.tick == self.tick_prev)
        progress = torch.where(active & self.active_prev & same_hit, self.d_prev - d, 0.0)
        ended = self.active_prev & ~active & same_hit & aim.has_hit
        self.d_prev.copy_(d)
        self.drum_prev.copy_(torch.where(aim.has_hit, aim.drum, -1))
        self.tick_prev.copy_(aim.tick)
        self.active_prev.copy_(active)
        return progress, d, centre, ended
