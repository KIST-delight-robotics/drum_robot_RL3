"""Shared by the reward terms, no reward of its own: where each tip is from the drum of its
hand's next open hit (Aim), the target contact speed of a hit by its intensity, the settings
check, and the stroke window with its physics-step samples (StrokeWindow, for
phase/backswing.py and phase/downstroke.py)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from drum_robot.tasks.score import Score


def target_speed(cfg, intensity: torch.Tensor) -> torch.Tensor:
    """Target contact speed [m/s]: min_speed at intensity 0, max_speed at 1, linear between.
    cfg: anything with min_speed and max_speed (RewardCfg)."""
    return cfg.min_speed + (cfg.max_speed - cfg.min_speed) * intensity


def toward_waist(drum_pos: torch.Tensor, drum_normal: torch.Tensor, waist_pos: torch.Tensor,
                 cymbal_side: torch.Tensor) -> torch.Tensor:
    """(N, M, 3) unit vector from each pad's centre towards the waist, in the head plane; 0 for a cymbal.
    drum_pos: (N, M, 3), drum_normal: (M, 3), waist_pos: (N, 3), cymbal_side: (M, 3)."""
    toward = waist_pos[:, None] - drum_pos
    toward = toward - (toward * drum_normal).sum(dim=-1, keepdim=True) * drum_normal  # into the head plane
    toward = toward / toward.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    pad = (cymbal_side.norm(dim=-1) < 0.5).float()  # (M,)
    return toward * pad[:, None]


@dataclass
class Aim:
    """Per hand, (N, 2), unless noted."""
    drum: torch.Tensor          # drum of the next open hit, 0 if none
    has_hit: torch.Tensor       # bool, the hand has a next hit
    time: torch.Tensor          # time to that hit [s]
    radius: torch.Tensor        # playing radius of the drum [m]
    cymbal: torch.Tensor        # bool, the drum is a cymbal
    side: torch.Tensor          # (N, 2, 3) unit, from a cymbal's axis towards its near edge; 0 for a pad
    to_centre: torch.Tensor     # (N, 2, 3) tip minus the drum's centre
    normal: torch.Tensor        # (N, 2, 3) the drum's normal
    toward: torch.Tensor        # (N, 2, 3) unit, from a pad's centre towards the waist; 0 for a cymbal
    tick: torch.Tensor          # hit tick of the next hit, -1 if none: tells one hit from the next
    interval: torch.Tensor      # T: from the hand's hit before to the next [s], inf if none (Score.interval)
    rest: torch.Tensor          # how long the hand rests before the next hit [quarter notes], inf if none (Score.rest)


def find(score: Score, tip_pos: torch.Tensor, drum_pos: torch.Tensor, drum_normal: torch.Tensor, drum_radius: torch.Tensor,
         cymbal_side: torch.Tensor | None = None, toward: torch.Tensor | None = None) -> Aim:
    """tip_pos: (N, 2, 3) tip centres, world frame. drum_pos: (N, M, 3), drum_normal: (M, 3),
    drum_radius: (M,). Each hand's next hit is the one `Score.future` picked for the
    observation. cymbal_side: (M, 3) unit, towards the edge a cymbal is played at; 0 for a pad
    (None: all pads). toward: (N, M, 3) `toward_waist` (None: 0)."""
    drum = score.next_drum[:, 0]
    has_hit = drum >= 0
    drum = drum.clamp(min=0)
    index = drum[..., None].expand(-1, -1, 3)
    normal = drum_normal[drum]  # (N, 2, 3)
    to_centre = tip_pos - drum_pos.gather(1, index)  # from the centre
    radius = drum_radius[drum]
    if cymbal_side is None:
        cymbal, side = torch.zeros_like(has_hit), torch.zeros_like(tip_pos)
    else:
        side = cymbal_side[drum]  # (N, 2, 3)
        cymbal = side.norm(dim=-1) > 0.5
    toward = torch.zeros_like(tip_pos) if toward is None else toward.gather(1, index)
    return Aim(drum, has_hit, score.time_to_hit[:, 0], radius, cymbal, side, to_centre, normal, toward,
               score.next_tick[:, 0], score.interval, score.rest)


def check(cfg, above_zero=(), at_least_zero=()):
    """Every setting of a dataclass is a finite number (every value of a tuple); the named ones
    are above 0 or at least 0."""
    for name, value in vars(cfg).items():
        for v in value if isinstance(value, tuple) else (value,):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{type(cfg).__name__}.{name} = {value!r}: expected a number")
    for name in above_zero:
        if not getattr(cfg, name) > 0:
            raise ValueError(f"{type(cfg).__name__}.{name} = {getattr(cfg, name)!r}: expected a value above 0")
    for name in at_least_zero:
        if not getattr(cfg, name) >= 0:
            raise ValueError(f"{type(cfg).__name__}.{name} = {getattr(cfg, name)!r}: expected a value of at least 0")


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


# Tip centre above the head at contact [m]: heights of the stroke count from here.
# stick_state.TIP_RADIUS, not imported: the rewards run without Isaac Lab.
CONTACT_HEIGHT = 0.0075


@dataclass
class Samples:
    """One policy step of a hand's stroke window, per physics step: (D, N, 2) each, D = decimation.
    Only samples with `use` count."""
    use: torch.Tensor       # in the window, before any tip contact in the step, tracking started
    height: torch.Tensor    # tip centre above the head along its normal, minus CONTACT_HEIGHT [m]
    down: torch.Tensor      # tip speed towards the head, along its normal [m/s]
    time: torch.Tensor      # time to the hit [s]
    new_max: torch.Tensor   # the running highest point H rose here: a new apex
    started: torch.Tensor   # (N, 2) tracking started in this step
    first: torch.Tensor     # (N, 2) index of the first used sample, for `started`
    height_max: torch.Tensor  # (N, 2) H after the step
    radial: torch.Tensor    # tip distance from the drum axis in the head plane / R


class StrokeWindow:
    """Each hand's stroke window: its next hit on a pad, from `start` before it (schedule.py: T_S,
    or the whole interval) until it is resolved. Tracking starts at the first physics step in the window with the tip over the
    pad (within R of its centre, in the head plane), so a lift to clear another drum on the
    way is not taken as the backswing. A new hit (other drum or hit tick) starts a new window.
    Used by backswing.py and downstroke.py; cymbals are not tracked. (N, 2) each."""

    def __init__(self, num_envs: int, device):
        shape = (num_envs, 2)
        self.drum = torch.full(shape, -1, dtype=torch.long, device=device)
        self.tick = torch.full(shape, -1, dtype=torch.long, device=device)
        self.pad = torch.zeros(shape, dtype=torch.bool, device=device)
        self.intensity = torch.zeros(shape, device=device)
        self.time = torch.zeros(shape, device=device)      # time to the hit at the start of the next step [s]
        self.start = torch.zeros(shape, device=device)     # tracked from this time to the hit [s], inf: at once
        self.active = torch.zeros(shape, dtype=torch.bool, device=device)
        self.height_max = torch.zeros(shape, device=device)  # H [m], valid while active

    def reset(self, env_ids: torch.Tensor):
        self.drum[env_ids] = -1
        self.tick[env_ids] = -1
        self.active[env_ids] = False

    def samples(self, dt: float, tip_pos: torch.Tensor, tip_vel: torch.Tensor, tip_onset: torch.Tensor,
                drum_pos: torch.Tensor, drum_normal: torch.Tensor, drum_radius: torch.Tensor) -> Samples:
        """tip_pos, tip_vel: (D, N, 2, 3) after each physics step of the policy step. tip_onset:
        (D, N, 2) a tip contact began there; that sample and the later ones are after the
        impact. drum_pos: (N, M, 3), drum_normal: (M, 3), drum_radius: (M,). Updates H."""
        D = tip_pos.shape[0]
        drum = self.drum.clamp(min=0)
        centre = drum_pos.gather(1, drum[..., None].expand(-1, -1, 3))  # (N, 2, 3)
        normal, radius = drum_normal[drum], drum_radius[drum]
        k = torch.arange(D, device=tip_pos.device)[:, None, None]
        time = self.time[None] - (k + 1) * dt
        rel = tip_pos - centre[None]
        along = (rel * normal[None]).sum(dim=-1)
        radial = (rel - along[..., None] * normal[None]).norm(dim=-1)
        height = along - CONTACT_HEIGHT
        down = -(tip_vel * normal[None]).sum(dim=-1)
        before = tip_onset.cumsum(dim=0) == 0
        ok = ((self.drum >= 0) & self.pad)[None] & (time <= self.start[None] + 1e-6) & before
        over = ok & (radial <= radius[None])
        use = ok & (self.active[None] | (over.cumsum(dim=0) > 0))
        started = ~self.active & use.any(dim=0)
        first = use.int().argmax(dim=0)
        previous = torch.where(self.active, self.height_max, -math.inf)
        running = torch.maximum(torch.where(use, height, -math.inf).cummax(dim=0).values, previous[None])
        before_k = torch.cat([previous[None], running[:-1]], dim=0)
        new_max = use & (height > before_k)
        self.height_max.copy_(torch.where(use.any(dim=0), running[-1], self.height_max))
        self.active |= started
        return Samples(use, height, down, time, new_max, started, first, self.height_max.clone(), radial / radius[None])

    def advance(self, aim: Aim, intensity: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
        """After the step's payments: follow each hand's next hit. intensity, start: (N, 2) of that hit.
        Returns (N, 2) bool, where a new window began (the trackers reset there)."""
        new = (aim.drum != self.drum) | (aim.tick != self.tick) | ~aim.has_hit
        self.drum.copy_(torch.where(aim.has_hit, aim.drum, -1))
        self.tick.copy_(aim.tick)
        self.pad.copy_(~aim.cymbal)
        self.intensity.copy_(intensity)
        self.time.copy_(aim.time)
        self.start.copy_(start)
        self.active &= ~new
        return new
