"""r_phase: what each hand should do, by its phase, weighed by time into one term.

When each phase counts: per hand, by the time tau to its next hit (scheduled), the interval
T from its previous hit (Score.interval; infinite for its first) and the rest R before it, in
quarter notes, whatever the tempo (Score.rest; infinite before its first). `Schedule.weigh`,
S = smoothstep, times in ScheduleCfg:
    T_S = min(T, stroke_time)                   the stroke begins
    T_D = min(down_time, down_ratio * T_S)      the downstroke takes over
    a = S((approach_time - tau) / idle_blend)   if R >= idle_rest, else 1; 0 without a hit
    b = S((T_S - tau) / ab_blend)               ab_blend = max(min(ab_blend, ab_ratio * T_S), min_blend)
    c = S((T_D - tau) / bd_blend)               bd_blend = max(min(bd_blend, bd_ratio * T_D), min_blend)
    w_idle = 1 - a, w_approach = a (1 - b), w_backswing = a b (1 - c), w_downstroke = a b c
    w_strike = a * Strike.weight (60 to 10 ms)
    w_idle_eff = w_idle * (k + (1 - k) * w_idle of the other hand)   k = single_hand_idle_scale

What each pays (`Schedule.compute`, weights in ScheduleCfg):
    idle        -r_idle * dt * w_idle_eff * E_idle
    approach    r_approach * (gamma Phi_t - Phi_(t-1)), Phi = -a d, every step with a hit ahead
    strike      r_strike * dt * w_strike * Q_strike
    backswing   r_backswing * (Q_back(H_t) - Q_back(H_prev)), pads, tracked from T_S
    downstroke  r_downstroke * (V_t - V_prev) / v_tgt, pads, tracked from T_D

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
from dataclasses import dataclass, field

import torch

from drum_robot.rewards.common import Aim, StrokeWindow, smoothstep, target_speed
from drum_robot.tasks.score import Score

from . import approach, backswing, downstroke, idle, strike


@dataclass
class ScheduleCfg:
    # Weights of the phases in r_phase, both hands together.
    r_idle: float = 10.0      # per metre outside the free sphere, per second, with nothing to play soon
    r_approach: float = 10.0  # per metre the tip comes closer to the sphere over its next drum
    r_strike: float = 2.0     # per second, heading for the valid contact region of the next hit
    # Per hit on a pad, not halved per hand; together at most 0.45 a hit.
    r_backswing: float = 0.15   # for the highest point reaching the intensity's height range, as progress
    r_downstroke: float = 0.3   # for the downward speed reaching the target, as progress

    # Times [s] of `Schedule.weigh`: tau to the next hit, T between a hand's hits.
    # A hand idles only when it rests at least this long before its next hit [quarter notes,
    # rests of any length added up], whatever the tempo; shorter rests it waits at the drum.
    idle_rest: float = 8.0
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
    # A resting hand's idle penalty and action-rate weight while the other hand plays: k of
    # them, all while both rest (`effective_idle`). 0 to 1. At 0 a hand that rests alone is free
    # to move out of the way and let the waist turn.
    single_hand_idle_scale: float = 0.0

    idle: idle.IdleCfg = field(default_factory=idle.IdleCfg)
    approach: approach.ApproachCfg = field(default_factory=approach.ApproachCfg)
    strike: strike.StrikeCfg = field(default_factory=strike.StrikeCfg)
    backswing: backswing.BackswingCfg = field(default_factory=backswing.BackswingCfg)
    downstroke: downstroke.DownstrokeCfg = field(default_factory=downstroke.DownstrokeCfg)
    # Intensity bins of the backswing and downstroke metrics: lower edges after the first bin.
    metric_bins: tuple[float, ...] = (0.5, 0.625, 0.75, 0.875)

    def __post_init__(self):
        for name in WEIGHT_NAMES + TIME_NAMES:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"ScheduleCfg.{name} = {value!r}: expected a number of at least 0")
        for name in TIME_NAMES:
            if not getattr(self, name) > 0:
                raise ValueError(f"ScheduleCfg.{name} = {getattr(self, name)!r}: expected a value above 0")
        if not self.down_time < self.stroke_time < self.approach_time - self.idle_blend:
            raise ValueError("ScheduleCfg: needs down_time < stroke_time < approach_time - idle_blend")
        if isinstance(self.idle_rest, bool) or not isinstance(self.idle_rest, (int, float)) or not self.idle_rest > 0:
            raise ValueError(f"ScheduleCfg.idle_rest = {self.idle_rest!r}: expected a number of quarter notes above 0")
        if not (self.down_ratio <= 1 and self.ab_ratio <= 1 and self.bd_ratio <= 1):
            raise ValueError("ScheduleCfg: the ratios have to be at most 1")
        if list(self.metric_bins) != sorted(self.metric_bins) or not all(0 < b < 1 for b in self.metric_bins):
            raise ValueError("ScheduleCfg: metric_bins have to ascend, between 0 and 1")
        if not 0 <= self.single_hand_idle_scale <= 1 or isinstance(self.single_hand_idle_scale, bool):
            raise ValueError(f"ScheduleCfg.single_hand_idle_scale = {self.single_hand_idle_scale!r}: expected a number from 0 to 1")
        if self.strike.aim_start > self.stroke_time:
            raise ValueError("ScheduleCfg: strike.aim_start has to be at most stroke_time")


WEIGHT_NAMES = ("r_idle", "r_approach", "r_strike", "r_backswing", "r_downstroke")
TIME_NAMES = ("approach_time", "idle_blend", "stroke_time", "down_time", "down_ratio", "ab_blend",
              "ab_ratio", "bd_blend", "bd_ratio", "min_blend")


TERMS = ["r_phase"]
# For TensorBoard, per hand: idle steps, those within the free sphere, sum of E_idle [m]; approaches that ended,
# those inside the sphere at the end; sum of w * Q_strike. Both hands: distance to the sphere's
# centre at the ends [m]. Per environment: the part of r_phase from each phase.
# Strokes, summed over correct hits on pads (both hands): count; backswing: H [m], Q_back(H),
# H within [h_low, h_high], how far below h_low and above h_high [m], apex time before the hit
# [s], time from the start of tracking to the apex [s], progress paid (unweighted), started
# within the range, start height [m]; downstroke: v_contact, v_peak [m/s], eta, Q_down, v_peak
# time before the hit [s], physics steps moving down, speeding up, slowing down. Count, H, in
# range, Q_back, eta, Q_down by intensity bin (ScheduleCfg.metric_bins).
STATS = {f"{name}_{side}": "env" for side in ("left", "right")
         for name in ("idle_steps", "idle_inside", "idle_excess", "approach_ends", "approach_arrived", "strike_q")}
STATS.update({"approach_centre": "env", "phase_idle": "env", "phase_approach": "env", "phase_strike": "env",
              "phase_backswing": "env", "phase_downstroke": "env"})
# Sum over both hands of each phase weight (the mean per hand step is this / (2 * steps)).
WEIGHTS = ("idle", "idle_effective", "approach", "backswing", "downstroke", "strike")
STATS.update({f"weight_{name}": "env" for name in WEIGHTS})
STROKE = ("hits", "back_h", "back_q", "back_in_range", "back_below", "back_above", "back_apex_time", "back_time", "back_paid",
          "back_start_in_range", "back_start_h", "down_contact", "down_peak", "down_eta", "down_q", "down_peak_time",
          "down_moving", "down_faster", "down_slower")
STROKE_BINS = ("hits", "back_h", "back_in_range", "back_q", "down_eta", "down_q")
STATS.update({f"stroke_{name}": "env" for name in STROKE})
STATS.update({f"stroke_{name}_bin": "bin" for name in STROKE_BINS})


def effective_idle(w_idle: torch.Tensor, k: float) -> torch.Tensor:
    """The idle weight the idle penalty and the action rate use, (..., 2) left and right:
    w_idle * (k + (1 - k) * the other hand's w_idle). Both resting: w_idle; the other hand
    playing: k * w_idle."""
    return w_idle * (k + (1.0 - k) * w_idle.flip(dims=(-1,)))


# The parts of a hand's time the outside tells apart (Schedule.segments): metrics only.
SEGMENTS = ("idle", "approach", "stroke")


class Schedule:
    """Weighs the phases of each hand by time into r_phase; holds one object per phase."""

    def __init__(self, cfg: ScheduleCfg, min_speed: float, max_speed: float, num_envs: int, device):
        """min_speed, max_speed: the hit reward's target speeds at intensity 0 and 1 [m/s]
        (RewardCfg), for the downstroke's target (`rewards.common.target_speed`)."""
        self.cfg, self.min_speed, self.max_speed = cfg, min_speed, max_speed
        self.idle = idle.Idle(cfg.idle, num_envs, device)
        self.approach = approach.Approach(cfg.approach, num_envs, device)
        self.strike = strike.Strike(cfg.strike, num_envs, device)
        self.backswing = backswing.Backswing(cfg.backswing, num_envs, device)
        self.downstroke = downstroke.Downstroke(cfg.downstroke, num_envs, device)
        self.window = StrokeWindow(num_envs, device)
        self.bins = torch.tensor(cfg.metric_bins, device=device)
        self.num_envs = num_envs
        # The weights of the last step, (N, 2) each; outside, read through `segments`.
        self.weights = self.weigh(torch.full((num_envs, 2), math.inf, device=device), torch.zeros(num_envs, 2, device=device),
                                  torch.zeros(num_envs, 2, device=device), torch.full((num_envs, 2), math.inf, device=device))
        self.weights["idle_effective"] = effective_idle(self.weights["idle"], cfg.single_hand_idle_scale)

    def place(self, snare_pos: torch.Tensor, snare_radius: float, snare_normal: torch.Tensor, waist_pos: torch.Tensor):
        """Where the snare and the waist are: the idle points (Idle.place). Once, after building."""
        self.idle.place(snare_pos, snare_radius, snare_normal, waist_pos)

    def weigh(self, interval: torch.Tensor, tau: torch.Tensor, has_hit: torch.Tensor, rest: torch.Tensor) -> dict:
        """(N, 2) each: w_idle, w_approach, w_backswing, w_downstroke, and stroke_start (T_S).
        interval: T [s], inf for a hand's first hit. tau: time to the next hit [s]. rest: R
        [quarter notes], inf for a hand's first hit."""
        s = self.cfg
        t_s = interval.clamp(max=s.stroke_time)
        t_d = torch.minimum(torch.full_like(t_s, s.down_time), s.down_ratio * t_s)
        ab = (s.ab_ratio * t_s).clamp(min=s.min_blend, max=s.ab_blend)
        bd = (s.bd_ratio * t_d).clamp(min=s.min_blend, max=s.bd_blend)
        a = torch.where(rest >= s.idle_rest, smoothstep((s.approach_time - tau) / s.idle_blend), 1.0) * has_hit
        b = smoothstep((t_s - tau) / ab)
        c = smoothstep((t_d - tau) / bd)
        return {"idle": 1.0 - a, "approach": a * (1.0 - b), "backswing": a * b * (1.0 - c), "downstroke": a * b * c,
                "a": a, "stroke_start": t_s}

    @property
    def segments(self) -> dict:
        """What the outside reads of the phases: each hand's weight of each of SEGMENTS in the
        last step, (N, 2) each, summing to 1; and "idle_effective" (`effective_idle`), not one of
        them."""
        w = self.weights
        return {"idle": w["idle"], "approach": w["approach"], "stroke": w["backswing"] + w["downstroke"],
                "idle_effective": w["idle_effective"]}

    def reset(self, env_ids: torch.Tensor):
        self.approach.reset(env_ids)
        self.window.reset(env_ids)
        rows = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.bins.device)
        rows[env_ids] = True
        self.backswing.clear(rows)
        self.downstroke.clear(rows)

    def compute(self, aim: Aim, score: Score, hit: torch.Tensor, hit_speed: torch.Tensor, tip_pos: torch.Tensor,
                tip_vel: torch.Tensor, steps: dict, drum_pos: torch.Tensor, drum_normal: torch.Tensor,
                drum_radius: torch.Tensor, physics_dt: float, policy_dt: float, terms: dict, stats: dict):
        """aim: `rewards.common.find` of this policy step. hit: (N, S, 2) correct hits of this step,
        `hits.compute`. hit_speed: (N, S, 2) HitMatcher.hit_speed. tip_pos, tip_vel: (N, 2, 3), now.
        steps: the step's
        physics steps, "tip_pos", "tip_vel" (D, N, 2, 3) and "tip_onset" (D, N, 2).
        drum_pos: (N, M, 3), drum_normal: (M, 3), drum_radius: (M,)."""
        c = s = self.cfg
        w = self.weigh(aim.interval, aim.time, aim.has_hit.float(), aim.rest)
        w["strike"] = w["a"] * self.strike.weight(aim)
        w["idle_effective"] = effective_idle(w["idle"], c.single_hand_idle_scale)
        w_idle, w_approach, w_strike = w["idle"], w["approach"], w["strike"]
        self.weights = w
        e_idle = self.idle.excess(tip_pos)
        _, d, centre, ended = self.approach.progress(aim, w_approach > 0)
        # potential 형태: 구 근처에서 바로 들어 올려 쳐도 손해가 없고, 떠났다 돌아오기로는 쌓이지 않음.
        shaped = self.approach.shaping(w["a"], d)
        q_strike = self.strike.quality(aim, tip_vel)

        # Backswing and downstroke over the step's physics steps, in the window of the hit that
        # was next during the step; then the payment for a correct hit of that window.
        win = self.window
        samples = win.samples(physics_dt, steps["tip_pos"], steps["tip_vel"], steps["tip_onset"],
                              drum_pos, drum_normal, drum_radius)
        lift = self.backswing.progress(samples, win.intensity)
        self.downstroke.track(samples)
        down_start = torch.minimum(torch.full_like(w["stroke_start"], s.down_time), s.down_ratio * w["stroke_start"])
        target = target_speed(self, win.intensity)
        drive = self.downstroke.drive(samples, down_start, target)
        struck_tick = torch.where(hit, score.hit_ticks[:, :, None], -1).amax(dim=1)
        contact = torch.where(hit, hit_speed, 0.0).amax(dim=1)
        struck = win.active & win.pad & (struck_tick >= 0) & (struck_tick == win.tick)
        q_down, eta, peak, peak_time = self.downstroke.quality(contact)

        part_idle = -0.5 * c.r_idle * policy_dt * (w["idle_effective"] * e_idle).sum(dim=1)
        part_approach = 0.5 * c.r_approach * shaped.sum(dim=1)
        part_strike = 0.5 * c.r_strike * policy_dt * (w_strike * q_strike).sum(dim=1)
        part_backswing = c.r_backswing * lift.sum(dim=1)
        part_downstroke = c.r_downstroke * drive.sum(dim=1)
        terms["r_phase"] = part_idle + part_approach + part_strike + part_backswing + part_downstroke

        arrived = ended & (d == 0)
        for hand, side in enumerate(("left", "right")):
            stats[f"idle_steps_{side}"] = w_idle[:, hand]
            stats[f"idle_inside_{side}"] = w_idle[:, hand] * (e_idle[:, hand] == 0)
            stats[f"idle_excess_{side}"] = w_idle[:, hand] * e_idle[:, hand]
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
        low, high = self.backswing.bounds(win.intensity)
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
        start = torch.where(aim.interval <= s.stroke_time, math.inf, w["stroke_start"])
        new = win.advance(aim, score.target_intensity[:, 0], start)
        self.backswing.clear(new)
        self.downstroke.clear(new)
