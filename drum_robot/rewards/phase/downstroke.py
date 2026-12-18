"""downstroke: building the downward speed towards the hit's target speed, paid as progress.

    v_t   = min(max(v_down, 0), v_tgt)                 per physics step, in the drive window
    V_t   = max(V_prev, v_t)                           running top speed of the window
    r_downstroke = ScheduleCfg.r_downstroke * (V_t - V_prev) / v_tgt   per hand, no 0.5

    v_down: tip speed towards the head along its normal (rewards/common.Samples.down)
    v_tgt:  min_speed + (max_speed - min_speed) * I, the hit reward's target speed
    drive window: tracked samples (rewards/common.StrokeWindow) with time to the hit <= T_D
                  (schedule.py) and the tip within inside_ratio * R of the drum axis

V starts at the first sample in the window without pay, so a speed brought into the window is
not paid. Over a window the payments add up to (V_end - V_0) / v_tgt <= 1. Speed past v_tgt
pays nothing; matching it is the hit reward's. Reaching the head is not demanded: a stroke
that stops above it is paid all the same.

eta = v_contact / v_peak (keeping the speed to the contact) is a metric only (`quality`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.common import Samples, check

# Speed changes of one physics step counted as speeding up or slowing down, while the tip goes
# down faster than MOVING [m/s]. Metrics only.
SPEED_STEP = 0.005  # [m/s]
MOVING = 0.2        # [m/s]


@dataclass
class DownstrokeCfg:
    eta_ref: float = 0.95  # eta at and above which Q_down is 1 (metric)
    inside_ratio: float = 0.8  # of R: the drive counts only over the playing area
    eps: float = 1e-3      # [m/s]

    def __post_init__(self):
        check(self, above_zero=("eta_ref", "eps", "inside_ratio"))
        if self.eta_ref > 1:
            raise ValueError("DownstrokeCfg.eta_ref has to be at most 1")


class Downstroke:
    """Per hand (N, 2): the downstroke since the last apex."""

    def __init__(self, cfg: DownstrokeCfg, num_envs: int, device):
        self.cfg = cfg
        shape = (num_envs, 2)
        self.peak = torch.zeros(shape, device=device)       # v_peak so far [m/s]
        self.peak_time = torch.zeros(shape, device=device)  # time to the hit at v_peak [s]
        self.last = torch.zeros(shape, device=device)       # speed of the last used sample
        self.last_time = torch.zeros(shape, device=device)  # its time to the hit [s]
        self.has_last = torch.zeros(shape, dtype=torch.bool, device=device)
        self.faster = torch.zeros(shape, device=device)     # physics steps speeding up, moving down
        self.slower = torch.zeros(shape, device=device)     # physics steps slowing down, moving down
        self.moving = torch.zeros(shape, device=device)     # physics steps moving down
        self.top = torch.zeros(shape, device=device)        # V: top capped speed of the drive window [m/s]
        self.driving = torch.zeros(shape, dtype=torch.bool, device=device)  # V has started

    def clear(self, mask: torch.Tensor):
        for value in (self.peak, self.peak_time, self.last, self.last_time, self.faster, self.slower, self.moving, self.top):
            value.masked_fill_(mask, 0.0)
        self.has_last.masked_fill_(mask, False)
        self.driving.masked_fill_(mask, False)

    def drive(self, s: Samples, down_start: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """(V_t - V_prev) / v_tgt over this step, (N, 2). down_start: T_D, target: v_tgt, (N, 2)."""
        inside = s.use & (s.time <= down_start[None] + 1e-6) & (s.radial <= self.cfg.inside_ratio)
        capped = torch.minimum(s.down.clamp(min=0.0), target[None])
        speed = torch.where(inside, capped, -torch.inf)
        any_ = inside.any(dim=0)
        first = capped.gather(0, inside.int().argmax(dim=0)[None]).squeeze(0)
        base = torch.where(self.driving, self.top, first)
        top = torch.maximum(speed.max(dim=0).values, base)
        paid = torch.where(any_, (top - base) / target.clamp(min=1e-6), 0.0)
        self.top.copy_(torch.where(any_, top, self.top))
        self.driving |= any_
        return paid

    def track(self, s: Samples):
        """Follows v_peak over this step's samples; a new apex starts it again."""
        D = s.use.shape[0]
        k = torch.arange(D, device=s.use.device)[:, None, None]
        last_apex = torch.where(s.new_max, k, -1).amax(dim=0)              # (N, 2), -1: none in this step
        after = s.use & (k >= last_apex[None])                             # the samples of the current downstroke
        again = last_apex >= 0
        speed = torch.where(after, s.down, -torch.inf)
        best, at = speed.max(dim=0)
        best_time = s.time.gather(0, at[None]).squeeze(0)
        peak = torch.where(again, torch.zeros_like(self.peak), self.peak)
        peak_time = torch.where(again, torch.zeros_like(self.peak_time), self.peak_time)
        higher = after.any(dim=0) & (best > peak)
        self.peak.copy_(torch.where(higher, best, peak))
        self.peak_time.copy_(torch.where(higher, best_time, peak_time))
        # Speeding up and slowing down, sample to sample, not across the apex.
        previous = torch.cat([self.last[None], s.down[:-1]], dim=0)
        previous_ok = torch.cat([(self.has_last & ~again)[None], s.use[:-1]], dim=0)
        pair = after & (k > last_apex[None]) & previous_ok & (s.down > MOVING)
        change = s.down - previous
        for value, counted in ((self.faster, pair & (change > SPEED_STEP)), (self.slower, pair & (change < -SPEED_STEP)),
                               (self.moving, pair)):
            value.copy_(torch.where(again, 0.0, value) + counted.sum(dim=0))
        used = s.use.any(dim=0)
        last_used = torch.where(s.use, k, -1).amax(dim=0).clamp(min=0)
        self.last.copy_(torch.where(used, s.down.gather(0, last_used[None]).squeeze(0), self.last))
        self.last_time.copy_(torch.where(used, s.time.gather(0, last_used[None]).squeeze(0), self.last_time))
        self.has_last |= used

    def quality(self, contact_speed: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Q_down, eta, v_peak and its time to the hit [s], (N, 2) each, for contact speeds (N, 2).
        Where v_contact is above the tracked peak, the peak is v_contact at the time of the last
        sample before the contact."""
        above = contact_speed > self.peak
        peak = torch.where(above, contact_speed, self.peak)
        peak_time = torch.where(above, self.last_time, self.peak_time)
        eta = contact_speed / (peak + self.cfg.eps)
        return (eta / self.cfg.eta_ref).clamp(0.0, 1.0), eta, peak, peak_time
