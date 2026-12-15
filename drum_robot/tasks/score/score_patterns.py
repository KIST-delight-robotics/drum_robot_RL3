"""Scores with a beat: patterns on a grid of eighth notes, four bars of 4/4.

The patterns are written here as text, eight characters or names to a bar. To add one,
add a line to a table; it is then drawn like the others.

`generate` makes scores for a batch of environments and returns them, the same four
tensors as `score_random.generate`; it does not touch the buffers of `Score`.

Kinds of score (ScoreCfg.kind_weights):
    repeat        one drum on every step, or on every other one (quarter notes); the hands
                  take turns
    rudiment      one drum that both hands can play, the hands in the order of a rudiment,
                  on every step or every other one
    groove        hi-hat or ride keeping time with the right hand, the snare with the left
    groove_fill   three bars of a groove, then one bar of a fill, the hands taking turns
    syncopation   one bar of hits and rests off the beat, drawn anew for every score, on
                  one drum or two; the hands by score_hands.sequential

Every hit is given to a hand here. A drum that one hand only can play (ScoreCfg.drum_hands)
goes to that hand, whatever the pattern says.
"""

import torch

from drum_robot.tasks.score import score_hands
from drum_robot.tasks.score.common.natural import NEAR_M, QUICK_MOVE_HITS
from drum_robot.tasks.score.score_cfg import GRID_STEPS, KINDS, STEPS_PER_BAR, ScoreCfg

# One bar each: x = hit, - = rest. T: the drum that keeps time. S: the snare.
GROOVES = {
    "rock": {"T": "xxxxxxxx", "S": "--x---x-"},
    "half_time": {"T": "xxxxxxxx", "S": "----x---"},
    "offbeat": {"T": "-x-x-x-x", "S": "--x---x-"},
}
TIMEKEEPERS = ["hihat", "ride"]
BACKBEAT = "snare"

# The order of the hands, drawn for every score and mirrored for half of them. Repeated to
# fill the score. A repeat takes "single".
RUDIMENTS = {
    "single": "LRLRLRLR",
    "double": "LLRRLLRR",
    "paradiddle": "LRLLRLRR",
}

# One bar that replaces the last bar of a groove. None = rest.
FILLS = {
    "down_the_toms": ["snare", "snare", "high", "high", "mid", "mid", "floor", "floor"],
    "up_the_toms": ["floor", "floor", "mid", "mid", "high", "high", "snare", "snare"],
    "quarters_down": ["snare", None, "high", None, "mid", None, "floor", None],
}


def tables(cfg: ScoreCfg, drum_names: list[str], allowed: torch.Tensor, pair_allowed: torch.Tensor, hands: dict) -> dict:
    """The patterns above as tensors, built once. Checks them against the drums that exist
    and may be used, for the kinds that are switched on.

    allowed: (A,) drums to draw from. pair_allowed: (D, D), 1 where two drums may be asked
    for at once. hands: score_hands.tables.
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
    if in_use & set(grooves):
        for name, index in zip(TIMEKEEPERS, timekeepers):
            if not hands["ok"][index, 1]:
                raise ValueError(f"The grooves play {name!r} with the right hand, which ScoreCfg.drum_hands does not allow")
        if not hands["ok"][snare, 0]:
            raise ValueError(f"The grooves play {BACKBEAT!r} with the left hand, which ScoreCfg.drum_hands does not allow")
    two_handed = allowed[hands["ok"][allowed].all(dim=1)]
    pairs = hands["ok"][allowed].nonzero()  # (P, 2) entry of allowed, hand
    hand_drums = torch.full((2, len(allowed)), -1, dtype=torch.int64, device=device)
    for hand in range(2):
        mine = allowed[hands["ok"][allowed, hand]]
        hand_drums[hand, :len(mine)] = mine
        if cfg.drum_change_every and len(mine) < 2:
            raise ValueError(f"ScoreCfg.drum_change_every: the {('left', 'right')[hand]} hand has fewer than two drums to use")
    valid = hand_drums >= 0
    other = valid[:, :, None] & valid[:, None, :] & ~torch.eye(len(allowed), dtype=torch.bool, device=device)
    if len(two_handed) == 0:
        if "rudiment" in in_use:
            raise ValueError("The score kind 'rudiment' needs a drum to use that both hands can play")
        two_handed = allowed[:1]  # never read
    return {
        "groove_keeper": keeper,  # (grooves, 8) bool
        "groove_backbeat": backbeat,  # (grooves, 8) bool
        "timekeeper": torch.tensor(timekeepers, device=device),  # (timekeepers,) drum
        "backbeat": snare,
        "rudiment": torch.tensor([[c == "R" for c in order] for order in RUDIMENTS.values()], device=device),  # True = right hand
        "two_handed": two_handed,  # (B,) drums to use that both hands can play
        "drum_hand": torch.stack([allowed[pairs[:, 0]], pairs[:, 1]], dim=1),  # (P, 2) drum, hand (0 left, 1 right) that can play it
        "hand_drums": hand_drums,  # (2, H) per hand the drums to use it can play, padded with -1
        "hand_drum_count": (hand_drums >= 0).sum(dim=1),  # (2,)
        # (2, H, H) per hand: another of its drums, and one within NEAR_M of it.
        "hand_other": other,
        "hand_near": other & (hands["distance"][hand_drums.clamp(min=0)[:, :, None], hand_drums.clamp(min=0)[:, None, :]] <= NEAR_M),
        "fill": torch.tensor([[-1 if name is None else drum(name, ("groove_fill",)) for name in bar] for bar in FILLS.values()],
                             device=device),  # (fills, 8) drum, -1 = rest
    }


def generate(cfg: ScoreCfg, kind: torch.Tensor, generator: torch.Generator, tables: dict, allowed: torch.Tensor,
             hands: dict, lead_ticks: int, physics_dt: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One score per entry of kind (n,), an index of KINDS. An entry that is not one of the
    kinds of this file gets some score, for the caller to replace.

    Step k of the grid is at lead_ticks + round(k * 30 / BPM / physics_dt): every step is
    rounded by itself, so the beat does not drift.

    Returns hit_ticks (n, K) int64, drum_ids (n, K, 2) int64 per hand (0 left, 1 right) with -1 for a hand that does not play,
    intensity (n, K, 2) with 0 for such a hand, and lengths (n,) int64: the hit times each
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

    if cfg.bpm_values:
        bpm = torch.tensor(cfg.bpm_values, device=device)[draw(len(cfg.bpm_values))]
    else:
        bpm = torch.randint(cfg.bpm_range[0], cfg.bpm_range[1] + 1, (n,), generator=g, device=device)
    ticks = lead_ticks + torch.round(steps.double() * (30.0 / bpm.double())[:, None] / physics_dt).long()  # (n, G)
    # Two different drums, if there are two.
    first = draw(len(allowed))
    a = allowed[first][:, None]  # (n, 1)
    b = allowed[(first + 1 + draw(max(len(allowed) - 1, 1))) % len(allowed)][:, None]

    # Repeat and rudiment: on every step, or on every other one. A repeat is on any drum,
    # the hands taking turns; a rudiment on a drum that both hands can play.
    stride = torch.where(chance() < cfg.quarter_note_probability, 2, 1)[:, None]  # (n, 1)
    if cfg.note_values:
        # num_hits notes of a drawn value on every step, each step that note long.
        notes = torch.tensor(cfg.note_values, device=device)[draw(len(cfg.note_values))]
        note_ticks = lead_ticks + torch.round(steps.double() * (60.0 / bpm.double() / notes.double())[:, None] / physics_dt).long()
        ticks = torch.where(is_kind("repeat", "rudiment"), note_ticks, ticks)
        stride = torch.ones_like(stride)
    rudiment = is_kind("rudiment")

    def moving(hand: int, own: torch.Tensor) -> torch.Tensor:
        """(n, G) the drum of a hand at its own hit `own`, (G,) or (n, G): k of them on a drum it can play,
        then k on another, never the one before (an offset of 1 to count - 1 from it, around
        its list of drums); k drawn from drum_change_every for each score."""
        count = int(tables["hand_drum_count"][hand])
        every = torch.tensor(cfg.drum_change_every, device=device)[draw(len(cfg.drum_change_every))][:, None]  # (n, 1)
        if cfg.natural:
            # A walk: after fewer than QUICK_MOVE_HITS hits to a drum near the last one
            # (common/natural.py), else to any other; a drum with no near one: any other.
            other, near = tables["hand_other"][hand], tables["hand_near"][hand]  # (H, H)
            entry = torch.empty(n, GRID_STEPS, dtype=torch.int64, device=device)
            entry[:, 0] = (chance() * count).long()
            quick = every[:, 0] < QUICK_MOVE_HITS
            for k in range(1, GRID_STEPS):
                now = entry[:, k - 1]
                to = torch.where((quick & near[now].any(dim=1))[:, None], near[now], other[now])
                entry[:, k] = torch.multinomial(to.float(), 1, generator=g).squeeze(1)
        else:
            moves = 1 + (chance(GRID_STEPS) * (count - 1)).long()  # (n, G): at most one move per hit
            moves[:, 0] = (chance() * count).long()  # the first drum: any
            entry = moves.cumsum(dim=1) % count
        return tables["hand_drums"][hand][entry.gather(1, own.expand(n, -1) // every)]

    order = torch.where(rudiment[:, 0], draw(len(RUDIMENTS)), list(RUDIMENTS).index("single"))  # row of tables["rudiment"]
    mirrored = chance()[:, None] < 0.5  # the other hand starts
    sticking = tables["rudiment"][order].gather(1, (steps // stride) % STEPS_PER_BAR) ^ mirrored  # (n, G) True = right
    one = torch.where(rudiment, tables["two_handed"][draw(len(tables["two_handed"]))][:, None], a)
    if cfg.repeat_hands == "one":  # a pair (drum, hand) of a repeat, each pair as often
        drum_hand = tables["drum_hand"][draw(len(tables["drum_hand"]))]  # (n, 2)
        hand, drum = drum_hand[:, 1:], drum_hand[:, :1]  # (n, 1)
        if cfg.drum_change_every:  # the hand plays every hit, each hand as often
            hand = draw(2)[:, None]
            drum = torch.where(hand == 1, moving(1, steps), moving(0, steps))
        one = torch.where(rudiment, one, drum)
        sticking = torch.where(rudiment, sticking, hand == 1)
    elif cfg.drum_change_every:  # the hands take turns, each moving over its own drums
        own = steps // stride // 2  # the how-manieth hit of its hand a step is
        one = torch.where(rudiment, one, torch.where(sticking, moving(1, own), moving(0, own)))
    played = (steps % stride == 0) & ((steps < cfg.num_hits) if cfg.note_values else True)
    left, right = score_hands.one_hand(torch.where(played, one, -1), sticking, hands)

    # Groove: a bar repeated, the time keeper with the right hand and the snare with the
    # left. The last bar of a groove_fill is a fill, the hands taking turns.
    variant = draw(len(GROOVES))
    keeper = tables["timekeeper"][draw(len(TIMEKEEPERS))][:, None]
    groove = is_kind("groove", "groove_fill")
    left = torch.where(groove, torch.where(tables["groove_backbeat"][variant][:, place], tables["backbeat"], -1), left)
    right = torch.where(groove, torch.where(tables["groove_keeper"][variant][:, place], keeper, -1), right)
    fill = is_kind("groove_fill") & (steps >= GRID_STEPS - STEPS_PER_BAR)  # (n, G)
    fill_drum = tables["fill"][draw(len(FILLS))][:, place]  # (n, G)
    turn = (fill_drum >= 0).cumsum(dim=1) + draw(2)[:, None]  # counts the hits; the first hand is drawn
    fill_left, fill_right = score_hands.one_hand(fill_drum, turn % 2 == 1, hands)
    left, right = torch.where(fill, fill_left, left), torch.where(fill, fill_right, right)

    # Syncopation: a bar of hits and rests with at least one hit off the beat and at least
    # one rest on it, repeated. With two drums, one takes the beats and the other the rest.
    bar = chance(STEPS_PER_BAR) < 0.5
    bar[rows, 2 * draw(STEPS_PER_BAR // 2) + 1] = True
    bar[rows, 2 * draw(STEPS_PER_BAR // 2)] = False
    two_drums = chance()[:, None] < 0.5
    syncopation = is_kind("syncopation")
    if syncopation.any():
        drum = torch.where(bar[:, place], torch.where(two_drums & (place % 2 == 1), b, a), -1)  # (n, G)
        sync_left, sync_right = score_hands.sequential(ticks, drum, torch.full_like(drum, -1), hands)
        left, right = torch.where(syncopation, sync_left, left), torch.where(syncopation, sync_right, right)

    # Leave out the steps without a hit: the hit times of a score follow each other.
    occupied = (left >= 0) | (right >= 0)
    order = torch.argsort((~occupied).to(torch.uint8), dim=1, stable=True)  # the steps with a hit first, in time
    drum = torch.stack([left, right], dim=-1).gather(1, order[:, :, None].expand(-1, -1, 2))
    low, high = cfg.intensity_range
    intensity = (low + (high - low) * chance(GRID_STEPS, 2)) * (drum >= 0)
    return ticks.gather(1, order), drum, intensity, occupied.sum(dim=1)
