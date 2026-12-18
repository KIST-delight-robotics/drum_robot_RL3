"""backswing: lifting the tip to a height that fits the hit's intensity, paid as progress.

    h_low(I)  = low_per_intensity * I                  [m]
    h_high(I) = high_at_zero + high_per_intensity * I  [m]

    Q_back(h) = h / h_low                              h < h_low
                1                                      h_low <= h <= h_high
                1 / (1 + ((h - h_high) / sigma_h)^2)   h > h_high
        h < 0 counts as 0. With h_low = 0 (I = 0), Q = 1 up to h_high and falls above it.

    H_t = max(H_prev, h_t)                             running highest point of the window
    r_backswing = ScheduleCfg.r_backswing * (Q_back(H_t) - Q_back(H_prev))   per hand, no 0.5

h is the tip centre's height above the head along its normal, from the centre at contact
(rewards/common.StrokeWindow), tracked every physics step. Rising towards the range pays, rising past
it costs, holding, coming down and rising again below H pay nothing. Over a window the
payments add up to Q_back(H_end) - B:
    B = Q_back(h_0)  if h_0 <= h_high
        1            otherwise: a start above the range costs Q_back(h_0) - 1 at once
    h_0: the height where tracking started.
A hit that fails keeps what it was paid; `missed` outweighs it.

The range comes from one measurement: scripted elbow and wrist strokes of the left stick on
the snare, the least energy and RMS torque for a hit speed (docs/measurements/
2026-12-17_swing_height). A first design value, not checked on other drums, the right hand
or other joint use. Pads only; not lowered for fast notes yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import Samples, check


@dataclass
class BackswingCfg:
    low_per_intensity: float = 0.10   # [m] h_low per unit of intensity
    high_at_zero: float = 0.05        # [m] h_high at intensity 0
    high_per_intensity: float = 0.10  # [m] h_high per unit of intensity
    sigma_h: float = 0.05             # [m] fall of Q above h_high

    def __post_init__(self):
        check(self, above_zero=("sigma_h", "high_at_zero"), at_least_zero=("low_per_intensity", "high_per_intensity"))
        if self.low_per_intensity > self.high_at_zero + self.high_per_intensity:
            raise ValueError("BackswingCfg: h_low has to stay at or below h_high up to intensity 1")


class Backswing:
    """Per hand (N, 2): Q_back paid so far in the window, and what the metrics need."""

    def __init__(self, cfg: BackswingCfg, num_envs: int, device):
        self.cfg = cfg
        shape = (num_envs, 2)
        self.q = torch.zeros(shape, device=device)           # Q_back(H) at the last payment
        self.paid = torch.zeros(shape, device=device)        # sum of the progress, unweighted
        self.start_height = torch.zeros(shape, device=device)
        self.start_time = torch.zeros(shape, device=device)  # time to the hit when tracking started [s]
        self.start_in_range = torch.zeros(shape, dtype=torch.bool, device=device)
        self.apex_time = torch.zeros(shape, device=device)   # time to the hit at the apex [s]

    def bounds(self, intensity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h_low, h_high [m] for intensities of any shape."""
        cfg = self.cfg
        return cfg.low_per_intensity * intensity, cfg.high_at_zero + cfg.high_per_intensity * intensity

    def quality(self, height: torch.Tensor, intensity: torch.Tensor) -> torch.Tensor:
        """Q_back from 0 to 1, same shape as height; intensity broadcasts."""
        low, high = self.bounds(intensity)
        h = height.clamp(min=0.0)
        below = torch.where(low > 0, h / low.clamp(min=1e-9), torch.ones_like(h))
        above = 1.0 / (1.0 + ((h - high).clamp(min=0.0) / self.cfg.sigma_h).square())
        return torch.where(h < low, below, above)

    def clear(self, mask: torch.Tensor):
        """Forget the windows where mask (N, 2) is set: a new hit, or a reset."""
        for value in (self.q, self.paid, self.start_height, self.start_time, self.apex_time):
            value.masked_fill_(mask, 0.0)
        self.start_in_range.masked_fill_(mask, False)

    def progress(self, s: Samples, intensity: torch.Tensor) -> torch.Tensor:
        """(N, 2) Q_back(H_end) - Q_back(H_start) of this step, unweighted. intensity: (N, 2)."""
        tracked = s.use.any(dim=0)
        h0 = s.height.gather(0, s.first[None]).squeeze(0)
        t0 = s.time.gather(0, s.first[None]).squeeze(0)
        low, high = self.bounds(intensity)
        base = torch.where(h0 <= high, self.quality(h0, intensity), torch.ones_like(h0))
        q_end = self.quality(s.height_max, intensity)
        q_start = torch.where(s.started, base, self.q)
        step = torch.where(tracked, q_end - q_start, 0.0)
        self.q.copy_(torch.where(tracked, q_end, self.q))
        self.paid += step
        self.start_height.copy_(torch.where(s.started, h0, self.start_height))
        self.start_time.copy_(torch.where(s.started, t0, self.start_time))
        self.start_in_range.copy_(torch.where(s.started, (h0 >= low) & (h0 <= high), self.start_in_range))
        # The last apex of the step, if any.
        k = torch.arange(s.use.shape[0], device=s.use.device)[:, None, None]
        last = torch.where(s.new_max, k, -1).amax(dim=0)
        apex_time = s.time.gather(0, last.clamp(min=0)[None]).squeeze(0)
        self.apex_time.copy_(torch.where(last >= 0, apex_time, self.apex_time))
        return step
