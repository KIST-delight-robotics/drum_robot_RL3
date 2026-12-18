"""The score: which drum to hit, when, and how hard.

It says which hand plays each hit: the last axis of `drum_ids` and of `intensity` is the
hand, 0 the left and 1 the right. It does not judge hits: the whole score stays in place
for the episode, so that what was played can be compared with it later.

Per environment a score is a list of hit times in physics ticks since the reset, in
ascending order. At a hit time one hand plays or both do:

    left hand only    drum_ids [drum, -1]
    right hand only   drum_ids [-1, drum]
    both hands        drum_ids [left drum, right drum], whatever their indices
    unused entry      drum_ids [-1, -1], no time (NO_TICK)

A score without a note (stage 0) is one hit time without a drum at its end, so that the
episode ends tail_s after it as any other.

The scores come from the stages (tasks/stages): each stage makes a pool of Sheets at the
start, turned into these tensors once (`sheet2tensor`); at a reset an environment gets one
of a stage drawn by its weight. `set` puts in a score from outside.
"""

import math
from dataclasses import dataclass, field

import torch

from drum_robot.tasks.stages import StageMix, mix
from score.base import HANDS, Sheet

NO_TICK = torch.iinfo(torch.int64).max  # hit time of an unused entry
HAND_INDEX = {hand: index for index, hand in enumerate(HANDS)}  # 0 left, 1 right


@dataclass
class ScoreCfg:
    # (weight, StageCfg) pairs: each new score from one of them by its weight.
    stages: StageMix = field(default_factory=lambda: mix([1]))
    # Hit times a score can hold: the size of the buffers.
    max_hits: int = 32
    seed: int = 0

    def __post_init__(self):
        self.stages = tuple((float(w), cfg) for w, cfg in self.stages)
        if not self.stages or any(not math.isfinite(w) or w < 0 for w, _ in self.stages) or sum(w for w, _ in self.stages) <= 0:
            raise ValueError(f"ScoreCfg.stages = {self.stages!r}: expected (weight, StageCfg) pairs, weights of at least 0, some above 0")
        if isinstance(self.max_hits, bool) or not isinstance(self.max_hits, int) or self.max_hits < 1:
            raise ValueError(f"ScoreCfg.max_hits = {self.max_hits!r}: expected a whole number of at least 1")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"ScoreCfg.seed = {self.seed!r}: expected a whole number")


def sheet2tensor(sheets: list[Sheet], drum_names: list[str], physics_dt: float, lead_ticks: int = 0,
                 max_hits: int | None = None, device=None):
    """Sheets to hit tensors. Every note becomes a hit of its hand at its start; notes of the two
    hands at the same start share one hit time; two notes of one hand at one start are an
    error. Rests and written lengths are not kept. A sheet without a note becomes one hit time
    without a drum at its end. drum_names: the index of each instrument. lead_ticks: added to
    every hit time. max_hits: more hit times in one sheet are an error.

    Returns ticks (n, K) ascending, NO_TICK after the last; drum (n, K, 2), -1 = none;
    intensity (n, K, 2); lengths (n,); rest (n, K, 2): how long the hand rests before the hit, in
    quarter notes, from the end of its note before (its start plus its written length), inf for
    its first, 0 where it does not play. K: the most hit times of any of the sheets."""
    if not sheets:
        raise ValueError("sheet2tensor: no sheets")
    index = {name: i for i, name in enumerate(drum_names)}
    rows = []
    for number, sheet in enumerate(sheets):
        hits = {}  # start -> [drum, drum], [intensity, intensity], [rest, rest]
        free = [None, None]  # where each hand's last note ends, in quarter notes
        for start, track, note in sheet.notes():
            if note.instrument not in index:
                raise ValueError(f"sheet {number}: track {track!r}: no drum {note.instrument!r}; the drums are {drum_names}")
            if note.hand not in HAND_INDEX:
                raise ValueError(f"sheet {number}: track {track!r}: a note at {start} has no hand")
            drum, hard, rest = hits.setdefault(start, ([-1, -1], [0.0, 0.0], [0.0, 0.0]))
            hand = HAND_INDEX[note.hand]
            if drum[hand] >= 0:
                raise ValueError(f"sheet {number}: two notes of hand {note.hand} at {start}")
            drum[hand], hard[hand] = index[note.instrument], float(note.intensity)
            rest[hand] = math.inf if free[hand] is None else max(0.0, float(start - free[hand]))
            free[hand] = start + note.length
        if not hits:
            hits[sheet.length] = ([-1, -1], [0.0, 0.0], [0.0, 0.0])
        if max_hits is not None and len(hits) > max_hits:
            raise ValueError(f"sheet {number} has {len(hits)} hit times, more than max_hits = {max_hits}")
        starts = sorted(hits)
        ticks = [lead_ticks + round(sheet.tempo.seconds(start) / physics_dt) for start in starts]
        if any(b <= a for a, b in zip(ticks, ticks[1:])):
            raise ValueError(f"sheet {number}: two hit times fall on the same physics tick")
        rows.append((ticks, [hits[s][0] for s in starts], [hits[s][1] for s in starts], [hits[s][2] for s in starts]))

    n, size = len(rows), max(len(r[0]) for r in rows)
    ticks = torch.full((n, size), NO_TICK, dtype=torch.int64)
    drum = torch.full((n, size, 2), -1, dtype=torch.int64)
    intensity = torch.zeros(n, size, 2)
    rest = torch.zeros(n, size, 2)
    lengths = torch.tensor([len(r[0]) for r in rows], dtype=torch.int64)
    for i, (t, d, h, r) in enumerate(rows):
        ticks[i, :len(t)] = torch.tensor(t, dtype=torch.int64)
        drum[i, :len(t)] = torch.tensor(d, dtype=torch.int64)
        intensity[i, :len(t)] = torch.tensor(h)
        rest[i, :len(t)] = torch.tensor(r)
    return ticks.to(device), drum.to(device), intensity.to(device), lengths.to(device), rest.to(device)


class Score:
    def __init__(self, cfg: ScoreCfg, num_envs: int, drum_names: list[str], future_hits: int, physics_dt: float, device):
        """future_hits: the hits of each hand given ahead (ObservationCfg.future_events)."""
        if not math.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError(f"physics_dt = {physics_dt!r}: expected a time step above 0")
        if num_envs < 1:
            raise ValueError(f"num_envs = {num_envs!r}: expected at least 1")
        if len(drum_names) == 0 or len(set(drum_names)) != len(drum_names):
            raise ValueError(f"drum_names = {drum_names!r}: expected drum names, each once")
        size, drums, window = cfg.max_hits, len(drum_names), future_hits
        if window > size:
            raise ValueError(f"future_hits = {window} is more than ScoreCfg.max_hits = {size}")
        self.cfg = cfg
        self.num_envs, self.physics_dt, self.device = num_envs, physics_dt, device
        self.num_drums = drums

        # The scores, kept for the whole episode.
        self.hit_ticks = torch.full((num_envs, size), NO_TICK, dtype=torch.int64, device=device)  # (N, S)
        self.drum_ids = torch.full((num_envs, size, 2), -1, dtype=torch.int64, device=device)  # (N, S, 2)
        self.intensity = torch.zeros(num_envs, size, 2, device=device)  # (N, S, 2)
        self.rest_before = torch.zeros(num_envs, size, 2, device=device)  # (N, S, 2) quarter notes, sheet2tensor
        self.score_length = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,) hit times in use
        self.end_tick = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,) last hit + tail
        self.part = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,) the stage of the mix, -1 = given
        # The windows show the hits from this many ticks before the first one (StageCfg.reveal_s).
        self.reveal_ticks = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,)

        # Per stage of the mix: its pool and its times in ticks.
        self.stage_names = [stage.name for _, stage in cfg.stages]
        self.part_weights = torch.tensor([weight for weight, _ in cfg.stages], device=device)
        self.lead_ticks = [round(stage.lead_in_s / physics_dt) for _, stage in cfg.stages]
        self.tail_by_part = [round(stage.tail_s / physics_dt) for _, stage in cfg.stages]
        self.reveal_by_part = [NO_TICK if math.isinf(stage.reveal_s) else round(stage.reveal_s / physics_dt) for _, stage in cfg.stages]
        self.pools, gaps = [], []
        for index, (weight, stage) in enumerate(cfg.stages):
            pool = sheet2tensor(stage.module.sheets(), drum_names, physics_dt, self.lead_ticks[index], size, device)
            self.pools.append(pool)
            ticks, _, _, lengths, _ = pool
            if weight > 0 and ticks.shape[1] > 1:
                used = torch.arange(1, ticks.shape[1], device=ticks.device) < lengths[:, None]
                gaps.append(int(torch.where(used, ticks[:, 1:] - ticks[:, :-1], NO_TICK).min().item()))
        in_use = [i for i, (weight, _) in enumerate(cfg.stages) if weight > 0]
        # Over the stages in use: the shortest time between two hit times (NO_TICK if no score
        # has two) and the shortest tail.
        self.min_interval_ticks = min(gaps, default=NO_TICK)
        self.tail_ticks = min(self.tail_by_part[i] for i in in_use)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(cfg.seed)

        # The next hits of each hand, as the observation and the reward take them. Overwritten by `future`.
        self.goal_drum = torch.zeros(num_envs, window, 2, drums, device=device)  # one-hot
        self.time_to_hit = torch.zeros(num_envs, window, 2, device=device)  # [s]
        self.target_intensity = torch.zeros(num_envs, window, 2, device=device)
        self.next_drum = torch.full((num_envs, window, 2), -1, dtype=torch.int64, device=device)  # the drums of goal_drum
        self.next_tick = torch.full((num_envs, window, 2), -1, dtype=torch.int64, device=device)  # their hit ticks: which hit
        # T of each hand: from the hit before its next open hit to that hit [s], inf if none before.
        self.interval = torch.full((num_envs, 2), math.inf, device=device)
        # How long each hand rests before its next open hit, in quarter notes (rest_before).
        self.rest = torch.full((num_envs, 2), math.inf, device=device)

    # -- writing -------------------------------------------------------------------------------

    def generate(self, env_ids: torch.Tensor):
        """Give the given environments a new score each: a stage of the mix drawn by its weight,
        then a sheet of its pool."""
        if len(self.pools) == 1:
            part = torch.zeros(len(env_ids), dtype=torch.int64, device=self.device)
        else:
            part = torch.multinomial(self.part_weights, len(env_ids), replacement=True, generator=self.generator)
        for index, (ticks, drum, intensity, lengths, rest) in enumerate(self.pools):
            ids = env_ids if len(self.pools) == 1 else env_ids[part == index]
            if len(ids) == 0:
                continue
            pick = torch.randint(len(lengths), (len(ids),), generator=self.generator, device=self.device)
            self._store(ids, ticks[pick], drum[pick], intensity[pick], rest[pick], lengths[pick], part=index)

    def set(self, env_ids: torch.Tensor, hit_ticks: torch.Tensor, drum_ids: torch.Tensor, intensity: torch.Tensor,
            rest: torch.Tensor | None = None):
        """Give the given environments this score.

        hit_ticks: (n, K) at least 0 and strictly ascending. drum_ids: (n, K, 2), the drum of
        the left and of the right hand, -1 = the hand does not play; at least one hand per
        hit time. intensity: (n, K, 2) from 0 to 1, 0 for a hand that does not play.
        rest: (n, K, 2) quarter notes the hand rests before each hit (sheet2tensor), at least 0;
        None = inf before each hand's first hit and 0 after it, so that a hand idles only before
        its first hit and after its last. 1 <= K <= ScoreCfg.max_hits. Checked here, as the score comes from outside;
        `generate` builds its own and does not check.
        """
        n = len(env_ids)
        hits = hit_ticks.shape[1] if hit_ticks.dim() == 2 else -1
        if hit_ticks.shape != (n, hits) or not 1 <= hits <= self.cfg.max_hits:
            raise ValueError(f"hit_ticks has shape {tuple(hit_ticks.shape)}: expected ({n}, K) with K from 1 to {self.cfg.max_hits}")
        if drum_ids.shape != (n, hits, 2) or intensity.shape != (n, hits, 2):
            raise ValueError(f"drum_ids {tuple(drum_ids.shape)} and intensity {tuple(intensity.shape)}: expected ({n}, {hits}, 2)")
        if hit_ticks.dtype != torch.int64 or drum_ids.dtype != torch.int64 or not intensity.is_floating_point():
            raise ValueError("hit_ticks and drum_ids have to be int64, intensity floating point")
        if (hit_ticks[:, 0] < 0).any() or (hit_ticks[:, 1:] <= hit_ticks[:, :-1]).any():
            raise ValueError("hit_ticks have to be at least 0 and strictly ascending")
        # Far below NO_TICK, so that arithmetic on hit times cannot overflow.
        if (hit_ticks > torch.iinfo(torch.int32).max).any():
            raise ValueError("hit_ticks are too large")
        if (drum_ids < -1).any() or (drum_ids >= self.num_drums).any():
            raise ValueError(f"drum_ids have to be -1 (empty) or from 0 to {self.num_drums - 1}")
        if (drum_ids < 0).all(dim=-1).any():
            raise ValueError("every hit time needs at least one drum")
        if not intensity.isfinite().all() or (intensity < 0).any() or (intensity > 1).any():
            raise ValueError("intensity has to be from 0 to 1")
        if (intensity[drum_ids < 0] != 0).any():
            raise ValueError("the intensity of a hand that does not play has to be 0")
        if rest is None:
            plays = drum_ids >= 0
            rest = torch.where(plays & (plays.long().cumsum(dim=1) == 1), math.inf, 0.0)
        elif rest.shape != (n, hits, 2) or rest.isnan().any() or (rest < 0).any():
            raise ValueError(f"rest {tuple(rest.shape)}: expected ({n}, {hits}, 2), at least 0")
        self._store(env_ids, hit_ticks, drum_ids, intensity, rest.to(intensity.dtype), part=-1)

    def _store(self, env_ids, ticks, drum, intensity, rest, lengths=None, part=0):
        """Write scores into the buffers. ticks: (n, K), drum, intensity and rest: (n, K, 2) per
        hand, kept in that order, K <= max_hits. lengths: (n,) hit times each environment uses, counted from the
        first, at least 1; None = all K. What lies beyond is ignored and becomes padding:
        no time (NO_TICK), no drum (-1), intensity 0. part: the stage of the mix, whose tail
        and reveal_s the scores take; -1 = given by `set`, which takes those of the first stage."""
        n, hits = ticks.shape
        if lengths is None:
            lengths = torch.full((n,), hits, dtype=torch.int64, device=ticks.device)
        used = torch.arange(hits, device=ticks.device) < lengths[:, None]  # (n, K)
        drum = torch.where(used[:, :, None], drum, -1)
        self.hit_ticks[env_ids] = NO_TICK
        self.drum_ids[env_ids] = -1
        self.intensity[env_ids] = 0.0
        self.hit_ticks[env_ids, :hits] = torch.where(used, ticks, NO_TICK)
        self.drum_ids[env_ids, :hits] = drum
        self.intensity[env_ids, :hits] = intensity * (drum >= 0)
        self.rest_before[env_ids] = 0.0
        self.rest_before[env_ids, :hits] = torch.where(drum >= 0, rest, 0.0)
        self.score_length[env_ids] = lengths
        settings = max(part, 0)
        self.end_tick[env_ids] = ticks.gather(1, lengths[:, None] - 1).squeeze(1) + self.tail_by_part[settings]
        self.part[env_ids] = part
        self.reveal_ticks[env_ids] = self.reveal_by_part[settings]

    # -- reading -------------------------------------------------------------------------------

    def future(self, tick: torch.Tensor, resolved: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The next hits of each hand that are still open.

        tick: (N,) physics ticks since the reset. resolved: (N, S, 2) bool, the hits (hit
        time, hand) that are over, answered or missed (HitMatcher.resolved). A hit stays
        until it is resolved, not until its time: one whose time has passed but that can
        still be answered is still here, with a negative time.

        Each hand has its own window: its next W open hits, taken from the whole score, the
        earliest first. Entry k of the left hand and entry k of the right are in general at
        different times; two drums at once are in both windows, at the same time.

        Returns, per entry and hand (0 left, 1 right): goal_drum (N, W, 2, D) the one-hot of
        the drum, time_to_hit (N, W, 2) [s] and target_intensity (N, W, 2). All zero where a
        hand has no open hit left; whether an entry is a hit is told by goal_drum, as the
        time to a hit can be 0. `next_drum` (N, W, 2) holds the same drums as indices, -1 =
        none; `next_tick` (N, W, 2) their hit ticks, -1 = none, which tells one hit from the next
        on the same drum. `interval` (N, 2) [s]: from the hand's hit before its next open hit, in
        the score, to that hit; inf where there is none before or no next hit. `rest` (N, 2):
        how long the hand rests before its next open hit, in quarter notes (rest_before); inf
        where there is no next hit. Before
        StageCfg.reveal_s ahead of the first hit of a score, every window is empty. This is the one place where the next hits are chosen: the observation and the
        reward both read these tensors. They are reused: the next call overwrites them.
        """
        open_hits = (self.drum_ids >= 0) & ~resolved  # (N, S, 2)
        # Nothing shown until reveal_s before the first hit.
        open_hits &= (self.hit_ticks[:, :1, None] - tick[:, None, None]) <= self.reveal_ticks[:, None, None]
        # The hit times ascend: the lowest W of each hand are its next hits, in time.
        when, index = torch.where(open_hits, self.hit_ticks[:, :, None], NO_TICK).topk(self.goal_drum.shape[1], dim=1, largest=False)
        used = when != NO_TICK  # (N, W, 2)
        drum = self.drum_ids.gather(1, index)

        self.next_drum.copy_(torch.where(used, drum, -1))
        self.next_tick.copy_(torch.where(used, when, -1))
        self.time_to_hit.copy_(torch.where(used, (when - tick[:, None, None]) * self.physics_dt, 0.0))
        first = self.next_tick[:, 0]  # (N, 2), -1 = none
        earlier = (self.drum_ids >= 0) & (self.hit_ticks[:, :, None] < first[:, None])
        before = torch.where(earlier, self.hit_ticks[:, :, None], -1).amax(dim=1)
        self.interval.copy_(torch.where(before >= 0, (first - before).float() * self.physics_dt, math.inf))
        self.rest.copy_(torch.where(used[:, 0], self.rest_before.gather(1, index[:, :1]).squeeze(1), math.inf))
        self.goal_drum.zero_()
        self.goal_drum.scatter_(3, drum.clamp(min=0)[..., None], used[..., None].float())
        self.target_intensity.copy_(torch.where(used, self.intensity.gather(1, index), 0.0))
        return self.goal_drum, self.time_to_hit, self.target_intensity
