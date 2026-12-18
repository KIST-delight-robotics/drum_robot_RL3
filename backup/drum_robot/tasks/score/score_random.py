"""Random scores: every time between two hits drawn by itself, no beat.

`generate` makes scores for a batch of environments and returns them; it does not touch
the buffers of `Score`, which stores them. `score_patterns.generate` returns the same four
tensors.
"""

import torch

from drum_robot.tasks.score import score_hands
from drum_robot.tasks.score.score_cfg import ScoreCfg


def generate(cfg: ScoreCfg, n: int, generator: torch.Generator, allowed: torch.Tensor, pair_allowed: torch.Tensor,
             hands: dict, lead_ticks: int, interval_ticks: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """n random scores of cfg.num_hits hit times each.

    allowed: (A,) drums to draw from. pair_allowed: (D, D), 1 where two drums may be asked
    for at once. hands: score_hands.tables; the hits are given to the hands one after the
    other (score_hands.sequential). lead_ticks: physics ticks before the first hit. interval_ticks: (lowest,
    highest) ticks between two hit times.

    Returns hit_ticks (n, K) int64, drum_ids (n, K, 2) int64 per hand (0 left, 1 right) with -1 for a hand that does not play,
    intensity (n, K, 2) with 0 for such a hand, and lengths (n,) int64, the hit times each
    score uses (here always all K).
    """
    size, g, device = cfg.num_hits, generator, allowed.device
    low, high = interval_ticks
    ticks = torch.empty(n, size, dtype=torch.int64, device=device)
    ticks[:, 0] = lead_ticks
    if size > 1:
        gaps = torch.randint(low, high + 1, (n, size - 1), generator=g, device=device)
        ticks[:, 1:] = lead_ticks + gaps.cumsum(dim=1)

    # "repeat": one drum per score. "random": a drum drawn anew for every hit time.
    draws = 1 if cfg.mode == "repeat" else size
    pick = torch.randint(0, len(allowed), (n, draws), generator=g, device=device)
    first = allowed[pick].expand(n, size)
    second = torch.full((n, size), -1, dtype=torch.int64, device=device)
    if cfg.double_hit_probability > 0:
        weights = pair_allowed[first.reshape(-1)]  # (n * S, D) partners of the first drum
        has_partner = weights.sum(dim=1) > 0
        weights = torch.where(has_partner[:, None], weights, torch.ones_like(weights))  # multinomial needs a nonzero row
        partner = torch.multinomial(weights, 1, generator=g).reshape(n, size)
        double = torch.rand(n, size, generator=g, device=device) < cfg.double_hit_probability
        second = torch.where(double & has_partner.reshape(n, size), partner, second)
    drum = torch.stack(score_hands.sequential(ticks, first, second, hands), dim=-1)
    low, high = cfg.intensity_range
    intensity = low + (high - low) * torch.rand(n, size, 2, generator=g, device=device)
    lengths = torch.full((n,), size, dtype=torch.int64, device=device)
    return ticks, drum, (drum >= 0).float() * intensity, lengths
