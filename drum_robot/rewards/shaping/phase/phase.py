"""r_phase: what each hand should do, by the time tau to its next hit (scheduled) and the
interval T from its previous hit (scheduled; infinite for its first). The phases each give a
quality (idle.py, approach.py, strike.py, backswing.py, downstroke.py); this file weighs them.

Weights per hand (`weights`, S = smoothstep, times in ScheduleCfg):
    T_S = min(T, stroke_time)                   the stroke begins
    T_D = min(down_time, down_ratio * T_S)      the downstroke takes over
    a = S((approach_time - tau) / idle_blend)   if T >= idle_interval, else 1; 0 without a hit
    b = S((T_S - tau) / ab_blend)               ab_blend = max(min(ab_blend, ab_ratio * T_S), min_blend)
    c = S((T_D - tau) / bd_blend)               bd_blend = max(min(bd_blend, bd_ratio * T_D), min_blend)
    w_idle = 1 - a, w_approach = a (1 - b), w_backswing = a b (1 - c), w_downstroke = a b c
    w_strike = a * strike.weight (60 to 10 ms)

    idle        r_idle * dt * w_idle * Q_idle
    approach    r_approach * (gamma Phi_t - Phi_(t-1)), Phi = -a d, every step with a hit ahead
    strike      r_strike * dt * w_strike * Q_strike
    backswing   r_backswing * (Q_back(H_t) - Q_back(H_prev)), pads, tracked from T_S       (backswing.py)
    downstroke  r_downstroke * (V_t - V_prev) / v_tgt, pads, tracked from T_D              (downstroke.py)

    r_phase = 0.5 * (idle + approach + strike, over both hands) + backswing + downstroke
        backswing and downstroke are not halved: per hit, like `hit`.

w_backswing and w_downstroke are logged, not applied: both are sums of differences (the
highest point, the top downward speed) that come to the same total whenever they happen, so a
time weight would pick the time of the move and add nothing to the timing of the hit. When
T <= stroke_time the whole interval is the stroke: the backswing is tracked from the step the
previous hit is resolved, also when it came early (tau > T).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from drum_robot.rewards.shaping.phase import approach, backswing, downstroke, idle, strike
from drum_robot.rewards.shaping.phase.common import Aim, StrokeWindow, check
from drum_robot.tasks.score.score import Score

if TYPE_CHECKING:
    from drum_robot.rewards.reward_cfg import RewardCfg


@dataclass
class ScheduleCfg:
    """Times [s]: tau to the next hit, T between a hand's hits (see the module docstring)."""
    idle_interval: float = 1.5  # a hand idles only between hits at least this far apart
    approach_time: float = 0.8  # idle hands to approach here
    idle_blend: float = 0.1
    stroke_time: float = 0.24   # longest stroke
    down_time: float = 0.12
    down_ratio: float = 0.6
    ab_blend: float = 0.08
    ab_ratio: float = 0.4
    bd_blend: float = 0.04
    bd_ratio: float = 0.4
    min_blend: float = 0.02     # two policy steps

    def __post_init__(self):
        check(self, above_zero=tuple(vars(self)))
        if not self.down_time < self.stroke_time < self.approach_time - self.idle_blend:
            raise ValueError("ScheduleCfg: needs down_time < stroke_time < approach_time - idle_blend")
        if not self.approach_time < self.idle_interval:
            raise ValueError("ScheduleCfg: approach_time has to be below idle_interval")
        if not (self.down_ratio <= 1 and self.ab_ratio <= 1 and self.bd_ratio <= 1):
            raise ValueError("ScheduleCfg: the ratios have to be at most 1")


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def weights(s: ScheduleCfg, interval: torch.Tensor, tau: torch.Tensor, has_hit: torch.Tensor) -> dict:
    """(N, 2) each: w_idle, w_approach, w_backswing, w_downstroke, and stroke_start (T_S).
    interval: T [s], inf for a hand's first hit. tau: time to the next hit [s]."""
    t_s = interval.clamp(max=s.stroke_time)
    t_d = torch.minimum(torch.full_like(t_s, s.down_time), s.down_ratio * t_s)
    ab = (s.ab_ratio * t_s).clamp(min=s.min_blend, max=s.ab_blend)
    bd = (s.bd_ratio * t_d).clamp(min=s.min_blend, max=s.bd_blend)
    a = torch.where(interval >= s.idle_interval, smoothstep((s.approach_time - tau) / s.idle_blend), 1.0) * has_hit
    b = smoothstep((t_s - tau) / ab)
    c = smoothstep((t_d - tau) / bd)
    return {"idle": 1.0 - a, "approach": a * (1.0 - b), "backswing": a * b * (1.0 - c), "downstroke": a * b * c,
            "a": a, "stroke_start": t_s}


class Interval:
    """T of each hand: from the scheduled tick of its previous hit to that of its next. (N, 2)."""

    def __init__(self, num_envs: int, device):
        self.next = torch.full((num_envs, 2), -1, dtype=torch.long, device=device)
        self.last = torch.full((num_envs, 2), -1, dtype=torch.long, device=device)

    def reset(self, env_ids: torch.Tensor):
        self.next[env_ids] = -1
        self.last[env_ids] = -1

    def update(self, aim: Aim, physics_dt: float) -> torch.Tensor:
        """Returns T [s], inf where the hand has had no hit yet in the episode."""
        moved = aim.has_hit & (aim.tick != self.next)
        self.last.copy_(torch.where(moved, self.next, self.last))
        self.next.copy_(torch.where(aim.has_hit, aim.tick, self.next))
        return torch.where(self.last >= 0, (self.next - self.last).float() * physics_dt, math.inf)


TERMS = ["r_phase"]
# For TensorBoard, per hand: idle steps, those with d <= r, sum of Q_idle; approaches that ended,
# those inside the sphere at the end; sum of w * Q_strike. Both hands: distance to the sphere's
# centre at the ends [m]. Per environment: the part of r_phase from each phase.
# Strokes, summed over correct hits on pads (both hands): count; backswing: H [m], Q_back(H),
# H within [h_low, h_high], how far below h_low and above h_high [m], apex time before the hit
# [s], time from the start of tracking to the apex [s], progress paid (unweighted), started
# within the range, start height [m]; downstroke: v_contact, v_peak [m/s], eta, Q_down, v_peak
# time before the hit [s], physics steps moving down, speeding up, slowing down. Count, H, in
# range, Q_back, eta, Q_down by intensity bin (PhaseCfg.metric_bins).
STATS = {f"{name}_{side}": "env" for side in ("left", "right")
         for name in ("idle_steps", "idle_inside", "idle_q", "approach_ends", "approach_arrived", "strike_q")}
STATS.update({"approach_centre": "env", "phase_idle": "env", "phase_approach": "env", "phase_strike": "env",
              "phase_backswing": "env", "phase_downstroke": "env"})
# Sum over both hands of each phase weight (the mean per hand step is this / (2 * steps)).
WEIGHTS = ("idle", "approach", "backswing", "downstroke", "strike")
STATS.update({f"weight_{name}": "env" for name in WEIGHTS})
STROKE = ("hits", "back_h", "back_q", "back_in_range", "back_below", "back_above", "back_apex_time", "back_time", "back_paid",
          "back_start_in_range", "back_start_h", "down_contact", "down_peak", "down_eta", "down_q", "down_peak_time",
          "down_moving", "down_faster", "down_slower")
STROKE_BINS = ("hits", "back_h", "back_in_range", "back_q", "down_eta", "down_q")
STATS.update({f"stroke_{name}": "env" for name in STROKE})
STATS.update({f"stroke_{name}_bin": "bin" for name in STROKE_BINS})


class Phase:
    def __init__(self, cfg: RewardCfg, num_envs: int, num_drums: int, device):
        self.approach = approach.Approach(num_envs, device)
        self.interval = Interval(num_envs, device)
        self.window = StrokeWindow(num_envs, device)
        self.backswing = backswing.Backswing(num_envs, device)
        self.downstroke = downstroke.Downstroke(num_envs, device)
        self.bins = torch.tensor(cfg.phase.metric_bins, device=device)
        self.num_envs = num_envs
        # The weights of the last step, (N, 2) each: read by posture.py and energy.py.
        self.weights = weights(cfg.phase.schedule, torch.full((num_envs, 2), math.inf, device=device),
                               torch.zeros(num_envs, 2, device=device), torch.zeros(num_envs, 2, device=device))

    def reset(self, env_ids: torch.Tensor):
        self.approach.reset(env_ids)
        self.interval.reset(env_ids)
        self.window.reset(env_ids)
        rows = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.bins.device)
        rows[env_ids] = True
        self.backswing.clear(rows)
        self.downstroke.clear(rows)

    def compute(self, cfg: RewardCfg, aim: Aim, score: Score, hit: torch.Tensor, hit_speed: torch.Tensor, tip_pos: torch.Tensor,
                tip_vel: torch.Tensor, idle_centres: torch.Tensor, snare_normal: torch.Tensor, steps: dict, drum_pos: torch.Tensor, drum_normal: torch.Tensor,
                drum_radius: torch.Tensor, physics_dt: float, policy_dt: float, terms: dict, stats: dict):
        """aim: `common.find` of this policy step. hit: (N, S, 2) correct hits of this step,
        `hits.compute`. hit_speed: (N, S, 2) HitMatcher.hit_speed. tip_pos, tip_vel: (N, 2, 3), now.
        idle_centres: (N, 2, 3) `idle.idle_centres`. snare_normal: (3,). steps: the step's
        physics steps, "tip_pos", "tip_vel" (D, N, 2, 3) and "tip_onset" (D, N, 2).
        drum_pos: (N, M, 3), drum_normal: (M, 3), drum_radius: (M,)."""
        c, s = cfg.phase, cfg.phase.schedule
        interval = self.interval.update(aim, physics_dt)
        w = weights(s, interval, aim.time, aim.has_hit.float())
        w["strike"] = w["a"] * strike.weight(c.strike, aim)
        w_idle, w_approach, w_strike = w["idle"], w["approach"], w["strike"]
        self.weights = w
        q_idle = idle.quality(c.idle, tip_pos, idle_centres, snare_normal)
        _, d, centre, ended = self.approach.progress(c.approach, aim, w_approach > 0)
        # potential 형태: 구 근처에서 바로 들어 올려 쳐도 손해가 없고, 떠났다 돌아오기로는 쌓이지 않음.
        shaped = self.approach.shaping(c.approach, w["a"], d)
        q_strike = strike.quality(c.strike, aim, tip_vel)

        # Backswing and downstroke over the step's physics steps, in the window of the hit that
        # was next during the step; then the payment for a correct hit of that window.
        win = self.window
        samples = win.samples(physics_dt, steps["tip_pos"], steps["tip_vel"], steps["tip_onset"],
                              drum_pos, drum_normal, drum_radius)
        lift = self.backswing.progress(c.backswing, samples, win.intensity)
        self.downstroke.track(samples)
        down_start = torch.minimum(torch.full_like(w["stroke_start"], s.down_time), s.down_ratio * w["stroke_start"])
        target = cfg.min_speed + (cfg.max_speed - cfg.min_speed) * win.intensity
        drive = self.downstroke.drive(c.downstroke, samples, down_start, target)
        struck_tick = torch.where(hit, score.hit_ticks[:, :, None], -1).amax(dim=1)
        contact = torch.where(hit, hit_speed, 0.0).amax(dim=1)
        struck = win.active & win.pad & (struck_tick >= 0) & (struck_tick == win.tick)
        q_down, eta, peak, peak_time = self.downstroke.quality(c.downstroke, contact)

        part_idle = 0.5 * cfg.r_idle * policy_dt * (w_idle * q_idle).sum(dim=1)
        part_approach = 0.5 * cfg.r_approach * shaped.sum(dim=1)
        part_strike = 0.5 * cfg.r_strike * policy_dt * (w_strike * q_strike).sum(dim=1)
        part_backswing = cfg.r_backswing * lift.sum(dim=1)
        part_downstroke = cfg.r_downstroke * drive.sum(dim=1)
        terms["r_phase"] = part_idle + part_approach + part_strike + part_backswing + part_downstroke

        arrived = ended & (d == 0)
        for hand, side in enumerate(("left", "right")):
            stats[f"idle_steps_{side}"] = w_idle[:, hand]
            stats[f"idle_inside_{side}"] = w_idle[:, hand] * (q_idle[:, hand] >= 0)
            stats[f"idle_q_{side}"] = w_idle[:, hand] * q_idle[:, hand]
            stats[f"approach_ends_{side}"] = ended[:, hand].float()
            stats[f"approach_arrived_{side}"] = arrived[:, hand].float()
            stats[f"strike_q_{side}"] = w_strike[:, hand] * q_strike[:, hand]
        stats["approach_centre"] = (centre * ended).sum(dim=1)
        stats["phase_idle"], stats["phase_approach"], stats["phase_strike"] = part_idle, part_approach, part_strike
        stats["phase_backswing"], stats["phase_downstroke"] = part_backswing, part_downstroke
        for name in WEIGHTS:
            stats[f"weight_{name}"] = w[name].sum(dim=1)

        b, ds = self.backswing, self.downstroke
        height = samples.height_max
        low, high = backswing.bounds(c.backswing, win.intensity)
        values = {
            "hits": torch.ones_like(height), "back_h": height, "back_q": b.q, "back_in_range": ((height >= low) & (height <= high)).float(),
            "back_below": (low - height).clamp(min=0.0), "back_above": (height - high).clamp(min=0.0),
            "back_apex_time": b.apex_time, "back_time": b.start_time - b.apex_time, "back_paid": b.paid,
            "back_start_in_range": b.start_in_range.float(), "back_start_h": b.start_height,
            "down_contact": contact, "down_peak": peak, "down_eta": eta, "down_q": q_down, "down_peak_time": peak_time,
            "down_moving": ds.moving, "down_faster": ds.faster, "down_slower": ds.slower,
        }
        paid = struck.float()
        for name in STROKE:
            stats[f"stroke_{name}"] = (values[name] * paid).sum(dim=1)
        bin_ = torch.bucketize(win.intensity, self.bins, right=True)  # (N, 2)
        for name in STROKE_BINS:
            stats[f"stroke_{name}_bin"] = torch.zeros(bin_.shape[0], len(self.bins) + 1, device=bin_.device).scatter_add_(
                1, bin_, values[name] * paid)

        # Follow each hand's next hit; a new one starts its window afresh.
        # T_S of the next hit; the whole interval when it is at most stroke_time, so an early
        # previous hit (tau > T) still starts the window at once.
        start = torch.where(interval <= s.stroke_time, math.inf, w["stroke_start"])
        new = win.advance(aim, score.target_intensity[:, 0], start)
        self.backswing.clear(new)
        self.downstroke.clear(new)
