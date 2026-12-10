"""Scores with a beat: patterns on a grid of eighth notes, four bars of 4/4.

The patterns are written here as text, eight characters or names to a bar. To add one,
add a line to a table; it is then drawn like the others.

`generate` makes scores for a batch of environments and returns them, the same four
tensors as `score_random.generate`; it does not touch the buffers of `Score`.

Kinds of score (ScoreCfg.kind_weights):
    repeat        one drum on every step, or on every other one (quarter notes)
    rudiment      two drums in the order of a rudiment, on every step or every other one
    groove        hi-hat or ride keeping time, with the snare
    groove_fill   three bars of a groove, then one bar of a fill
    syncopation   one bar of hits and rests off the beat, drawn anew for every score, on
                  one drum or two

A and B below are drums, not hands: which hand plays is left to the policy.
"""

import torch

from drum_robot.tasks.score_cfg import GRID_STEPS, KINDS, STEPS_PER_BAR, ScoreCfg

# One bar each: x = hit, - = rest. T: the drum that keeps time. S: the snare.
GROOVES = {
    "rock": {"T": "xxxxxxxx", "S": "--x---x-"},
    "half_time": {"T": "xxxxxxxx", "S": "----x---"},
    "offbeat": {"T": "-x-x-x-x", "S": "--x---x-"},
}
TIMEKEEPERS = ["hihat", "ride"]
BACKBEAT = "snare"

# The order of two drums, drawn for every score. Repeated to fill the score.
RUDIMENTS = {
    "single": "ABABABAB",
    "double": "AABBAABB",
    "paradiddle": "ABAABABB",
}

# One bar that replaces the last bar of a groove. None = rest.
FILLS = {
    "down_the_toms": ["snare", "snare", "high", "high", "mid", "mid", "floor", "floor"],
    "up_the_toms": ["floor", "floor", "mid", "mid", "high", "high", "snare", "snare"],
    "quarters_down": ["snare", None, "high", None, "mid", None, "floor", None],
}


def tables(cfg: ScoreCfg, drum_names: list[str], allowed: torch.Tensor, pair_allowed: torch.Tensor) -> dict:
    """The patterns above as tensors, built once. Checks them against the drums that exist
    and may be used, for the kinds that are switched on.

    allowed: (A,) drums to draw from. pair_allowed: (D, D), 1 where two drums may be asked
    for at once.
    """
    device = allowed.device
    in_use = {kind for kind, weight in cfg.kind_weights.items() if weight > 0}
    allowed_names = {drum_names[i] for i in allowed.tolist()}

    def drum(name, kinds):
        """Index of a drum that the given kinds need."""
        if name in allowed_names:
            return drum_names.index(name)
        if in_use & set(kinds):
            raise ValueError(f"The score kinds {sorted(in_use & set(kinds))} need the drum {name!r}, which is not among the drums to use")
        return 0  # never read: those kinds are switched off

    for name, bars in list(GROOVES.items()) + [(name, {"": order}) for name, order in RUDIMENTS.items()] + list(
            (name, {"": bar}) for name, bar in FILLS.items()):
        if any(len(bar) != STEPS_PER_BAR for bar in bars.values()):
            raise ValueError(f"The pattern {name!r} is not {STEPS_PER_BAR} steps long")
    grooves = ("groove", "groove_fill")
    keeper = torch.tensor([[c == "x" for c in groove["T"]] for groove in GROOVES.values()], device=device)
    backbeat = torch.tensor([[c == "x" for c in groove["S"]] for groove in GROOVES.values()], device=device)
    timekeepers = [drum(name, grooves) for name in TIMEKEEPERS]
    snare = drum(BACKBEAT, grooves)
    if in_use & set(grooves) and (keeper & backbeat).any():
        for name, index in zip(TIMEKEEPERS, timekeepers):
            if pair_allowed[index, snare] == 0:
                raise ValueError(f"The grooves ask for {name!r} and {BACKBEAT!r} at once, which is excluded")
    if "rudiment" in in_use and len(allowed) < 2:
        raise ValueError("The score kind 'rudiment' needs at least two drums to use")
    return {
        "groove_keeper": keeper,  # (grooves, 8) bool
        "groove_backbeat": backbeat,  # (grooves, 8) bool
        "timekeeper": torch.tensor(timekeepers, device=device),  # (timekeepers,) drum
        "backbeat": snare,
        # Row 0: one drum throughout (repeat). Then the rudiments: True = drum B.
        "rudiment": torch.tensor([[False] * STEPS_PER_BAR] + [[c == "B" for c in order] for order in RUDIMENTS.values()], device=device),
        "fill": torch.tensor([[-1 if name is None else drum(name, ("groove_fill",)) for name in bar] for bar in FILLS.values()],
                             device=device),  # (fills, 8) drum, -1 = rest
    }


def generate(cfg: ScoreCfg, kind: torch.Tensor, generator: torch.Generator, tables: dict, allowed: torch.Tensor,
             lead_ticks: int, physics_dt: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One score per entry of kind (n,), an index of KINDS. An entry that is not one of the
    kinds of this file gets some score, for the caller to replace.

    Step k of the grid is at lead_ticks + round(k * 30 / BPM / physics_dt): every step is
    rounded by itself, so the beat does not drift.

    Returns hit_ticks (n, K) int64, drum_ids (n, K, 2) int64 with -1 for an empty slot,
    intensity (n, K, 2) with 0 in an empty slot, and lengths (n,) int64: the hit times each
    score uses, counted from the first. K = GRID_STEPS; what lies beyond the length of a
    score is to be ignored.
    """
    n, g, device = len(kind), generator, kind.device
    rows = torch.arange(n, device=device)
    steps = torch.arange(GRID_STEPS, device=device)  # (G,)
    place = steps % STEPS_PER_BAR  # step within its bar

    def draw(high, *shape):
        return torch.randint(0, high, (n, *shape), generator=g, device=device)

    def chance(*shape):
        return torch.rand(n, *shape, generator=g, device=device)

    def is_kind(*names):
        return torch.isin(kind, torch.tensor([KINDS.index(name) for name in names], device=device))[:, None]  # (n, 1)

    bpm = torch.randint(cfg.bpm_range[0], cfg.bpm_range[1] + 1, (n,), generator=g, device=device)
    ticks = lead_ticks + torch.round(steps.double() * (30.0 / bpm.double())[:, None] / physics_dt).long()  # (n, G)
    # Two different drums, if there are two.
    first = draw(len(allowed))
    a = allowed[first][:, None]  # (n, 1)
    b = allowed[(first + 1 + draw(max(len(allowed) - 1, 1))) % len(allowed)][:, None]

    # Repeat and rudiment: on every step, or on every other one.
    stride = torch.where(chance() < cfg.quarter_note_probability, 2, 1)[:, None]  # (n, 1)
    order = torch.where(is_kind("rudiment")[:, 0], 1 + draw(len(RUDIMENTS)), 0)  # row of tables["rudiment"]
    plays_b = tables["rudiment"][order].gather(1, (steps // stride) % STEPS_PER_BAR)  # (n, G)
    drum1 = torch.where(steps % stride == 0, torch.where(plays_b, b, a), -1)
    drum2 = torch.full_like(drum1, -1)

    # Groove: a bar repeated. The last bar of a groove_fill is a fill.
    variant = draw(len(GROOVES))
    keeper = tables["timekeeper"][draw(len(TIMEKEEPERS))][:, None]
    groove = is_kind("groove", "groove_fill")
    drum1 = torch.where(groove, torch.where(tables["groove_keeper"][variant][:, place], keeper, -1), drum1)
    drum2 = torch.where(groove, torch.where(tables["groove_backbeat"][variant][:, place], tables["backbeat"], -1), drum2)
    fill = is_kind("groove_fill") & (steps >= GRID_STEPS - STEPS_PER_BAR)  # (n, G)
    drum1 = torch.where(fill, tables["fill"][draw(len(FILLS))][:, place], drum1)
    drum2 = torch.where(fill, -1, drum2)

    # Syncopation: a bar of hits and rests with at least one hit off the beat and at least
    # one rest on it, repeated. With two drums, one takes the beats and the other the rest.
    bar = chance(STEPS_PER_BAR) < 0.5
    bar[rows, 2 * draw(STEPS_PER_BAR // 2) + 1] = True
    bar[rows, 2 * draw(STEPS_PER_BAR // 2)] = False
    two_drums = chance()[:, None] < 0.5
    syncopation = is_kind("syncopation")
    drum1 = torch.where(syncopation, torch.where(bar[:, place], torch.where(two_drums & (place % 2 == 1), b, a), -1), drum1)
    drum2 = torch.where(syncopation, -1, drum2)

    # Leave out the steps without a hit: the hit times of a score follow each other.
    occupied = (drum1 >= 0) | (drum2 >= 0)
    order = torch.argsort((~occupied).to(torch.uint8), dim=1, stable=True)  # the steps with a hit first, in time
    drum = torch.stack([drum1, drum2], dim=-1).gather(1, order[:, :, None].expand(-1, -1, 2))
    low, high = cfg.intensity_range
    intensity = (low + (high - low) * chance(GRID_STEPS, 2)) * (drum >= 0)
    return ticks.gather(1, order), drum, intensity, occupied.sum(dim=1)
