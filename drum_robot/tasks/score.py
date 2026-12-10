"""The score: which drum to hit, when, and how hard.

It does not say which hand plays; that is left to the policy. It does not judge hits
either: the whole score stays in place for the episode, so that what was played can be
compared with it later.

Per environment a score is a list of hit times in physics ticks since the reset, in
ascending order. A hit time asks for one drum (slot 0) or two at once (slots 0 and 1, the
lower drum index first). Drums are indices into the drum names given at construction;
-1 = empty slot.

For now scores are random sequences (ScoreCfg).
"""

import math

import torch

from drum_robot.tasks.score_cfg import ScoreCfg

NO_TICK = torch.iinfo(torch.int64).max  # hit time of an unused entry


class Score:
    def __init__(self, cfg: ScoreCfg, num_envs: int, drum_names: list[str], physics_dt: float, device):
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
        size, drums, window = cfg.num_hits, len(drum_names), cfg.future_hits

        # The scores, kept for the whole episode.
        self.hit_ticks = torch.full((num_envs, size), NO_TICK, dtype=torch.int64, device=device)  # (N, S)
        self.drum_ids = torch.full((num_envs, size, 2), -1, dtype=torch.int64, device=device)  # (N, S, 2)
        self.intensity = torch.zeros(num_envs, size, 2, device=device)  # (N, S, 2)
        self.score_length = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,) hit times in use
        self.end_tick = torch.zeros(num_envs, dtype=torch.int64, device=device)  # (N,) last hit + tail

        # Drums to draw from, and which two may be asked for at once: (D, D), 1 = allowed.
        names = drum_names if cfg.drums is None else cfg.drums
        self.allowed = torch.tensor([drum_names.index(name) for name in names], device=device)
        self.pair_allowed = torch.zeros(drums, drums, device=device)
        self.pair_allowed[self.allowed[:, None], self.allowed[None, :]] = 1.0
        self.pair_allowed.fill_diagonal_(0.0)
        for a, b in cfg.excluded_pairs:
            i, j = drum_names.index(a), drum_names.index(b)
            self.pair_allowed[i, j] = self.pair_allowed[j, i] = 0.0

        self.lead_ticks = round(cfg.lead_in_s / physics_dt)
        self.interval_ticks = (round(cfg.interval_s[0] / physics_dt), round(cfg.interval_s[1] / physics_dt))
        self.tail_ticks = round(cfg.tail_s / physics_dt)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(cfg.seed)

        # The next hit times, as the observation takes them. Overwritten by `future`.
        self.goal_drum = torch.zeros(num_envs, window, 2, drums, device=device)  # one-hot
        self.time_to_hit = torch.zeros(num_envs, window, device=device)  # [s]
        self.target_intensity = torch.zeros(num_envs, window, 2, device=device)
        self._window = torch.arange(window, device=device)

    # -- writing -------------------------------------------------------------------------------

    def generate(self, env_ids: torch.Tensor):
        """Give the given environments a new random score."""
        cfg, n, size, g = self.cfg, len(env_ids), self.cfg.num_hits, self.generator
        low, high = self.interval_ticks
        ticks = torch.empty(n, size, dtype=torch.int64, device=self.device)
        ticks[:, 0] = self.lead_ticks
        if size > 1:
            gaps = torch.randint(low, high + 1, (n, size - 1), generator=g, device=self.device)
            ticks[:, 1:] = self.lead_ticks + gaps.cumsum(dim=1)

        draws = 1 if cfg.mode == "repeat" else size
        pick = torch.randint(0, len(self.allowed), (n, draws), generator=g, device=self.device)
        first = self.allowed[pick].expand(n, size)
        second = torch.full((n, size), -1, dtype=torch.int64, device=self.device)
        if cfg.double_hit_probability > 0:
            weights = self.pair_allowed[first.reshape(-1)]  # (n * S, D) partners of the first drum
            has_partner = weights.sum(dim=1) > 0
            weights = torch.where(has_partner[:, None], weights, torch.ones_like(weights))  # multinomial needs a nonzero row
            partner = torch.multinomial(weights, 1, generator=g).reshape(n, size)
            double = torch.rand(n, size, generator=g, device=self.device) < cfg.double_hit_probability
            second = torch.where(double & has_partner.reshape(n, size), partner, second)
        drum = torch.stack([first, second], dim=-1)
        low, high = cfg.intensity_range
        intensity = low + (high - low) * torch.rand(n, size, 2, generator=g, device=self.device)
        self._store(env_ids, ticks, drum, (drum >= 0).float() * intensity)

    def set(self, env_ids: torch.Tensor, hit_ticks: torch.Tensor, drum_ids: torch.Tensor, intensity: torch.Tensor):
        """Give the given environments this score.

        hit_ticks: (n, K) at least 0 and strictly ascending. drum_ids: (n, K, 2), -1 = empty
        slot; at least one drum per hit time. intensity: (n, K, 2) from 0 to 1, 0 in an empty
        slot. 1 <= K <= ScoreCfg.num_hits. Checked here, as the score comes from outside;
        `generate` builds its own and does not check.
        """
        n = len(env_ids)
        hits = hit_ticks.shape[1] if hit_ticks.dim() == 2 else -1
        if hit_ticks.shape != (n, hits) or not 1 <= hits <= self.cfg.num_hits:
            raise ValueError(f"hit_ticks has shape {tuple(hit_ticks.shape)}: expected ({n}, K) with K from 1 to {self.cfg.num_hits}")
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
            raise ValueError("the intensity of an empty slot has to be 0")
        self._store(env_ids, hit_ticks, drum_ids, intensity)

    def _store(self, env_ids, ticks, drum, intensity):
        hits = ticks.shape[1]
        # Slot order: lower drum index first, empty slots last; the intensities follow.
        order = torch.where(drum < 0, NO_TICK, drum).argsort(dim=-1)
        self.hit_ticks[env_ids] = NO_TICK
        self.drum_ids[env_ids] = -1
        self.intensity[env_ids] = 0.0
        self.hit_ticks[env_ids, :hits] = ticks
        self.drum_ids[env_ids, :hits] = drum.gather(-1, order)
        self.intensity[env_ids, :hits] = intensity.gather(-1, order)
        self.score_length[env_ids] = hits
        self.end_tick[env_ids] = ticks[:, -1] + self.tail_ticks

    # -- reading -------------------------------------------------------------------------------

    def future(self, tick: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The next hit times at or after `tick` (N,), physics ticks since the reset.

        Returns goal_drum (N, W, 2, D) one-hot, time_to_hit (N, W) [s] and target_intensity
        (N, W, 2), nearest hit time first; all zero where the score has no hit time left.
        The window moves with time, whether or not the hits were played. The tensors are
        reused: the next call overwrites them.
        """
        passed = (self.hit_ticks < tick[:, None]).sum(dim=1)  # (N,)
        index = passed[:, None] + self._window  # (N, W)
        valid = index < self.score_length[:, None]
        index = index.clamp(max=self.hit_ticks.shape[1] - 1)
        both = index[:, :, None].expand(-1, -1, 2)
        drum = self.drum_ids.gather(1, both)  # (N, W, 2)
        used = valid[:, :, None] & (drum >= 0)

        ticks_left = self.hit_ticks.gather(1, index) - tick[:, None]
        self.time_to_hit.copy_(torch.where(valid, ticks_left * self.physics_dt, 0.0))
        self.goal_drum.zero_()
        self.goal_drum.scatter_(3, drum.clamp(min=0)[..., None], used[..., None].float())
        self.target_intensity.copy_(torch.where(used, self.intensity.gather(1, both), 0.0))
        return self.goal_drum, self.time_to_hit, self.target_intensity
