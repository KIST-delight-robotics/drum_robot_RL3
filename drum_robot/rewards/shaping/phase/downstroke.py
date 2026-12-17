"""downstroke: keeping the speed built on the way down, once per correct hit on a pad.

    eta    = v_contact / (v_peak + eps)
    Q_down = clip(eta / eta_ref, 0, 1)
    r_downstroke = RewardCfg.r_downstroke * Q_down     per hand, no 0.5

    v_contact: HitMatcher.hit_speed, the speed into the head in the physics step before the
               contact, the same the hit reward reads
    v_peak:    highest tip speed towards the head along its normal, every physics step from
               the last apex (common.StrokeWindow) until the step before the contact; at least
               v_contact, and then its time is that of the last sample before the contact, the
               physics step v_contact is read from

Speeding past the hit speed and braking before the head costs; the speed itself is the hit
reward's. eta_ref leaves room for a small slow-down and for noise. Not a demand that the speed
rises all the way: only the peak and the contact count.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from drum_robot.rewards.shaping.phase.common import Samples, check

# Speed changes of one physics step counted as speeding up or slowing down, while the tip goes
# down faster than MOVING [m/s]. Metrics only.
SPEED_STEP = 0.005  # [m/s]
MOVING = 0.2        # [m/s]


@dataclass
class DownstrokeCfg:
    eta_ref: float = 0.95  # eta at and above which Q_down is 1
    eps: float = 1e-3      # [m/s]

    def __post_init__(self):
        check(self, above_zero=("eta_ref", "eps"))
        if self.eta_ref > 1:
            raise ValueError("DownstrokeCfg.eta_ref has to be at most 1")


class Downstroke:
    """Per hand (N, 2): the downstroke since the last apex."""

    def __init__(self, num_envs: int, device):
        shape = (num_envs, 2)
        self.peak = torch.zeros(shape, device=device)       # v_peak so far [m/s]
        self.peak_time = torch.zeros(shape, device=device)  # time to the hit at v_peak [s]
        self.last = torch.zeros(shape, device=device)       # speed of the last used sample
        self.last_time = torch.zeros(shape, device=device)  # its time to the hit [s]
        self.has_last = torch.zeros(shape, dtype=torch.bool, device=device)
        self.faster = torch.zeros(shape, device=device)     # physics steps speeding up, moving down
        self.slower = torch.zeros(shape, device=device)     # physics steps slowing down, moving down
        self.moving = torch.zeros(shape, device=device)     # physics steps moving down

    def clear(self, mask: torch.Tensor):
        for value in (self.peak, self.peak_time, self.last, self.last_time, self.faster, self.slower, self.moving):
            value.masked_fill_(mask, 0.0)
        self.has_last.masked_fill_(mask, False)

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

    def quality(self, cfg: DownstrokeCfg, contact_speed: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Q_down, eta, v_peak and its time to the hit [s], (N, 2) each, for contact speeds (N, 2).
        Where v_contact is above the tracked peak, the peak is v_contact at the time of the last
        sample before the contact."""
        above = contact_speed > self.peak
        peak = torch.where(above, contact_speed, self.peak)
        peak_time = torch.where(above, self.last_time, self.peak_time)
        eta = contact_speed / (peak + cfg.eps)
        return (eta / cfg.eta_ref).clamp(0.0, 1.0), eta, peak, peak_time
