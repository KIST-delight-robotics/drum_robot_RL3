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

Drums are indices into the drum names given at construction. The intensity of a hand that
does not play is 0. The hands are chosen by whoever makes the score (the generators, or
the caller of `set`); they are stored and handed on as given.

For now scores are random sequences (ScoreCfg).
"""

import math

import torch

from drum_robot.tasks import score_hands, score_patterns, score_random
from drum_robot.tasks.score_cfg import GRID_STEPS, KINDS, ScoreCfg

NO_TICK = torch.iinfo(torch.int64).max  # hit time of an unused entry



class Score:
    def __init__(self, cfg: ScoreCfg, num_envs: int, drum_names: list[str], drum_pos: torch.Tensor, hand_pos: torch.Tensor,
                 physics_dt: float, device):
        """drum_pos: (D, 3) centres of the drums. hand_pos: (2, 3) the stick tips, left and
        right, at the start of an episode, in the same frame. The generators use them to
        give the hits to the hands."""
        if not math.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError(f"physics_dt = {physics_dt!r}: expected a time step above 0")
        if num_envs < 1:
            raise ValueError(f"num_envs = {num_envs!r}: expected at least 1")
        if len(drum_names) == 0 or len(set(drum_names)) != len(drum_names):
            raise ValueError(f"drum_names = {drum_names!r}: expected drum names, each once")
        unknown = [name for name in (cfg.drums or []) + [name for pair in cfg.excluded_pairs for name in pair] if name not in drum_names]
        if unknown:
            raise ValueError(f"ScoreCfg names drums that do not exist: {unknown}; the drums are {drum_names}")
        if round(cfg.interval_s[0] / physics_dt) < 1:
            raise ValueError(f"ScoreCfg.interval_s = {cfg.interval_s!r} is shorter than a physics step ({physics_dt} s): "
                             "two hit times would fall on the same tick")
        self.cfg, self.num_envs, self.physics_dt, self.device = cfg, num_envs, physics_dt, device
        self.num_drums = len(drum_names)
        size, drums, window = cfg.max_hits, len(drum_names), cfg.future_hits
        if window > size:
            raise ValueError(f"ScoreCfg.future_hits = {window} is more than max_hits = {size}")

        # The scores, kept for the whole episode.
        self.hit_ticks = torch.full((num_envs, size), NO_TICK, dtype=torch.int64, device=device)  # (N, S)
        self.drum_ids = torch.full((num_envs, size, 2), -1, dtype=torch.int64, device=device)  # (N, S, 2)
        self.intensity = torch.zeros(num_envs, size, 2, device=device)  # (N, S, 2)
        self.score_length = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,) hit times in use
        self.end_tick = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,) last hit + tail
        self.kind = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,) index in KINDS

        # Drums to draw from, and which two may be asked for at once: (D, D), 1 = allowed.
        names = drum_names if cfg.drums is None else cfg.drums
        self.allowed = torch.tensor([drum_names.index(name) for name in names], device=device)
        self.pair_allowed = torch.zeros(drums, drums, device=device)
        self.pair_allowed[self.allowed[:, None], self.allowed[None, :]] = 1.0
        self.pair_allowed.fill_diagonal_(0.0)
        for a, b in cfg.excluded_pairs:
            i, j = drum_names.index(a), drum_names.index(b)
            self.pair_allowed[i, j] = self.pair_allowed[j, i] = 0.0
        # Which hands can play which drum; two drums at once need a hand each.
        self.hand_pos = hand_pos.to(device)
        self.hands = score_hands.tables(drum_names, cfg.drum_hands, drum_pos.to(device), self.hand_pos)
        self.pair_allowed *= self.hands["pair"]

        self.lead_ticks = round(cfg.lead_in_s / physics_dt)
        self.interval_ticks = (round(cfg.interval_s[0] / physics_dt), round(cfg.interval_s[1] / physics_dt))
        self.tail_ticks = round(cfg.tail_s / physics_dt)
        # The kinds of score to generate, and what the patterns need.
        kinds = cfg.kinds_in_use()
        self.kind_weights = torch.tensor([float(cfg.kind_weights.get(kind, 0.0)) for kind in KINDS], device=device)
        self.random_in_use, self.patterns_in_use = "random" in kinds, kinds != ["random"]
        step_ticks = round(30.0 / cfg.bpm_range[1] / physics_dt)  # an eighth note at the highest tempo
        if self.patterns_in_use:
            if cfg.max_hits < GRID_STEPS:
                raise ValueError(f"ScoreCfg.max_hits = {cfg.max_hits}: the patterns need {GRID_STEPS} hit times")
            if step_ticks < 1:
                raise ValueError(f"ScoreCfg.bpm_range = {cfg.bpm_range!r}: a step of the grid is shorter than a physics step")
            self.pattern_tables = score_patterns.tables(cfg, drum_names, self.allowed, self.pair_allowed, self.hands)
        # Shortest time between two hit times of any score `generate` can make.
        self.min_interval_ticks = min(([self.interval_ticks[0]] if self.random_in_use else [])
                                      + ([step_ticks] if self.patterns_in_use else []))
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(cfg.seed)

        # The next hits of each hand, as the observation and the reward take them. Overwritten by `future`.
        self.goal_drum = torch.zeros(num_envs, window, 2, drums, device=device)  # one-hot
        self.time_to_hit = torch.zeros(num_envs, window, 2, device=device)  # [s]
        self.target_intensity = torch.zeros(num_envs, window, 2, device=device)
        self.next_drum = torch.full((num_envs, window, 2), -1, dtype=torch.int64, device=device)  # the drums of goal_drum

    # -- writing -------------------------------------------------------------------------------

    def generate(self, env_ids: torch.Tensor):
        """Give the given environments a new score, each of a kind drawn by ScoreCfg.kind_weights."""
        n, g = len(env_ids), self.generator
        if self.random_in_use:
            random = score_random.generate(self.cfg, n, g, self.allowed, self.pair_allowed, self.hands,
                                           self.lead_ticks, self.interval_ticks)
        if not self.patterns_in_use:
            self._store(env_ids, *random[:3], KINDS.index("random"), random[3])
            return
        kind = torch.multinomial(self.kind_weights, n, replacement=True, generator=g)  # (n,)
        ticks, drum, intensity, lengths = score_patterns.generate(
            self.cfg, kind, g, self.pattern_tables, self.allowed, self.hands, self.lead_ticks, self.physics_dt)
        if self.random_in_use:
            # Both were made for every environment; each takes the one of its kind.
            is_random = kind == KINDS.index("random")
            size = max(ticks.shape[1], random[0].shape[1])
            ticks = torch.where(is_random[:, None], _widen(random[0], size, 0), _widen(ticks, size, 0))
            drum = torch.where(is_random[:, None, None], _widen(random[1], size, -1), _widen(drum, size, -1))
            intensity = torch.where(is_random[:, None, None], _widen(random[2], size, 0.0), _widen(intensity, size, 0.0))
            lengths = torch.where(is_random, random[3], lengths)
        self._store(env_ids, ticks, drum, intensity, kind, lengths)

    def set(self, env_ids: torch.Tensor, hit_ticks: torch.Tensor, drum_ids: torch.Tensor, intensity: torch.Tensor):
        """Give the given environments this score.

        hit_ticks: (n, K) at least 0 and strictly ascending. drum_ids: (n, K, 2), the drum of
        the left and of the right hand, -1 = the hand does not play; at least one hand per
        hit time. intensity: (n, K, 2) from 0 to 1, 0 for a hand that does not play.
        1 <= K <= ScoreCfg.max_hits. Checked here, as the score comes from outside;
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
        self._store(env_ids, hit_ticks, drum_ids, intensity, KINDS.index("given"))

    def _store(self, env_ids, ticks, drum, intensity, kind, lengths=None):
        """Write scores into the buffers. ticks: (n, K), drum and intensity: (n, K, 2) per
        hand, kept in that order, K <= max_hits. kind: an index of KINDS, or (n,) of them. lengths: (n,) hit times each environment uses, counted from the
        first, at least 1; None = all K. What lies beyond is ignored and becomes padding:
        no time (NO_TICK), no drum (-1), intensity 0."""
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
        self.score_length[env_ids] = lengths
        self.end_tick[env_ids] = ticks.gather(1, lengths[:, None] - 1).squeeze(1) + self.tail_ticks
        self.kind[env_ids] = kind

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
        none. This is the one place where the next hits are chosen: the observation and the
        reward both read these tensors. They are reused: the next call overwrites them.
        """
        open_hits = (self.drum_ids >= 0) & ~resolved  # (N, S, 2)
        # The hit times ascend: the lowest W of each hand are its next hits, in time.
        when, index = torch.where(open_hits, self.hit_ticks[:, :, None], NO_TICK).topk(self.goal_drum.shape[1], dim=1, largest=False)
        used = when != NO_TICK  # (N, W, 2)
        drum = self.drum_ids.gather(1, index)

        self.next_drum.copy_(torch.where(used, drum, -1))
        self.time_to_hit.copy_(torch.where(used, (when - tick[:, None, None]) * self.physics_dt, 0.0))
        self.goal_drum.zero_()
        self.goal_drum.scatter_(3, drum.clamp(min=0)[..., None], used[..., None].float())
        self.target_intensity.copy_(torch.where(used, self.intensity.gather(1, index), 0.0))
        return self.goal_drum, self.time_to_hit, self.target_intensity


def _widen(x: torch.Tensor, size: int, value) -> torch.Tensor:
    """x (n, K, ...) with its second dimension filled up to `size` with `value`."""
    if x.shape[1] >= size:
        return x
    out = x.new_full((x.shape[0], size) + x.shape[2:], value)
    out[:, :x.shape[1]] = x
    return out
