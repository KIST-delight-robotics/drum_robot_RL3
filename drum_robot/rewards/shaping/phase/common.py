"""Shared by the phases, no reward of its own: where each tip is from the drum of its hand's
next open hit (Aim), read by approach.py and strike.py; and the stroke window with its
physics-step samples (StrokeWindow), read by backswing.py and downstroke.py."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from drum_robot.tasks.score.score import Score


def check(cfg, above_zero=(), at_least_zero=()):
    """dataclass의 모든 설정이 유한한 수인지 (튜플이면 그 안의 모든 값), 지정된 것은 0 초과
    또는 0 이상인지 확인한다."""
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


def toward_waist(drum_pos: torch.Tensor, drum_normal: torch.Tensor, waist_pos: torch.Tensor,
                 cymbal_side: torch.Tensor) -> torch.Tensor:
    """(N, M, 3) unit vector from each pad's centre towards the waist, in the head plane; 0 for a cymbal.
    drum_pos: (N, M, 3), drum_normal: (M, 3), waist_pos: (N, 3), cymbal_side: (M, 3)."""
    toward = waist_pos[:, None] - drum_pos
    toward = toward - (toward * drum_normal).sum(dim=-1, keepdim=True) * drum_normal  # into the head plane
    toward = toward / toward.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    pad = (cymbal_side.norm(dim=-1) < 0.5).float()  # (M,)
    return toward * pad[:, None]


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


@dataclass
class Aim:
    """따로 적지 않으면 모두 손별 (N, 2)."""
    drum: torch.Tensor          # 다음 미처리 타격의 드럼, 없으면 0
    has_hit: torch.Tensor       # bool, 손에 다음 타격이 있는지
    time: torch.Tensor          # 그 타격까지 남은 시간 [s]
    radius: torch.Tensor        # 드럼의 연주 반경 [m]
    cymbal: torch.Tensor        # bool, 드럼이 심벌인지
    side: torch.Tensor          # (N, 2, 3) 심벌 축에서 가까운 가장자리로 향하는 단위 벡터, 패드는 0
    to_centre: torch.Tensor     # (N, 2, 3) tip minus the drum's centre
    normal: torch.Tensor        # (N, 2, 3) the drum's normal
    toward: torch.Tensor        # (N, 2, 3) unit, from a pad's centre towards the waist; 0 for a cymbal
    tick: torch.Tensor          # hit tick of the next hit, -1 if none: tells one hit from the next


def find(score: Score, tip_pos: torch.Tensor, drum_pos: torch.Tensor, drum_normal: torch.Tensor, drum_radius: torch.Tensor,
         cymbal_side: torch.Tensor | None = None, toward: torch.Tensor | None = None) -> Aim:
    """tip_pos: (N, 2, 3) world frame의 팁 중심. drum_pos: (N, M, 3), drum_normal:
    (M, 3), drum_radius: (M,). 각 손의 다음 타격은 `Score.future`가 관측용으로 고른
    것이다. cymbal_side: (M, 3) 심벌을 치는 가장자리로 향하는 단위 벡터, 패드는 0
    (None: 모두 패드). toward: (N, M, 3) `toward_waist` (None: 0)."""
    drum = score.next_drum[:, 0]
    has_hit = drum >= 0
    drum = drum.clamp(min=0)
    index = drum[..., None].expand(-1, -1, 3)
    normal = drum_normal[drum]  # (N, 2, 3)
    to_centre = tip_pos - drum_pos.gather(1, index)  # 중심 기준
    radius = drum_radius[drum]
    if cymbal_side is None:
        cymbal, side = torch.zeros_like(has_hit), torch.zeros_like(tip_pos)
    else:
        side = cymbal_side[drum]  # (N, 2, 3)
        cymbal = side.norm(dim=-1) > 0.5
    toward = torch.zeros_like(tip_pos) if toward is None else toward.gather(1, index)
    return Aim(drum, has_hit, score.time_to_hit[:, 0], radius, cymbal, side, to_centre, normal, toward,
               score.next_tick[:, 0])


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
    """Each hand's stroke window: its next hit on a pad, from `start` before it (phase.py: T_S,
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
