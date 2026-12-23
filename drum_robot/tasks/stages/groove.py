"""Stage 10 (groove): two bars of the basic groove with a note of another drum cut in, as in a
song: the right hand on BASE (hi-hat or ride) every eighth, the left on the snare on beats 2
and 4, and then

plain   nothing else
accent  the right hand on another drum on the first beat of bar 1 or 2 (slot 0 or 8),
        instead of BASE, then straight back
toms    the right hand on a pad of TOMS on beat 4 and its "and" of bar 2 (slots 14, 15); the
        left rests on that beat
fill    beat 3 and 4 of bar 2 (slots 12 to 15): R d1, L d1, R d2, L d2, d1 left of d2 in
        score.base.LEFT_TO_RIGHT

So the waist has to turn for one or two notes and back, as in a song; the other stages give it
whole bars on one drum. Every moment keeps the hands where score.base.TWO_HAND_RULE allows
(eight.allowed). The songs in data/songs are kept out: they are a test the policy has not seen.

Its variations: a BASE (2) times a cut (plain 1, accent 2 x 7, toms 4, fill those of the 28
pairs allowed) times a tempo of one.TEMPI (13) times an intensity of one.INTENSITIES (6); the
notes are eighths.
"""

import itertools

from drum_robot.tasks.stages import METER, eight, one, variations
from score.base import DRUMS, EIGHTH, LEFT_TO_RIGHT, Sheet
from score.generator import sequence

KIND = "groove"
SLOTS = 16  # two bars of eighths
BASE = ("hihat", "ride")
SNARE_SLOTS = (2, 6, 10, 14)
TOMS = ("snare", "high", "mid", "floor")
CUTS = (("plain", None),
        *(("accent", (slot, drum)) for slot in (0, 8) for drum in DRUMS),
        *(("toms", drum) for drum in TOMS),
        *(("fill", pair) for pair in itertools.combinations(LEFT_TO_RIGHT, 2)))


def hands(base: str, cut: tuple) -> tuple[list, list]:
    """The right and the left hand's drum at each slot, None for a rest."""
    right = [base] * SLOTS
    left = ["snare" if i in SNARE_SLOTS else None for i in range(SLOTS)]
    kind, what = cut
    if kind == "accent":
        slot, drum = what
        right[slot] = drum
    elif kind == "toms":
        right[14] = right[15] = what
        left[14] = None
    elif kind == "fill":
        d1, d2 = what
        right[12:16] = [d1, None, d2, None]
        left[12:16] = [None, d1, None, d2]
    return right, left


def timeline(base: str, cut: tuple) -> tuple:
    """The notes in time order, the right hand first at a slot both play: for eight.allowed."""
    right, left = hands(base, cut)
    out = []
    for r, l in zip(right, left):
        out += [("R", r)] if r is not None else []
        out += [("L", l)] if l is not None else []
    return tuple(out)


def useful(v: dict) -> bool:
    kind, what = v["cut"]
    if kind == "accent" and what[1] == v["base"]:
        return False  # the groove itself
    return eight.allowed(timeline(v["base"], v["cut"]))


AXES = {"base": BASE, "cut": CUTS, "tempo": one.TEMPI, "intensity": one.INTENSITIES}
VARIATIONS = variations(AXES, exclude=lambda v: not useful(v))


def sheet(v: dict) -> Sheet:
    right, left = hands(v["base"], v["cut"])
    tracks = (sequence(v["tempo"], METER, EIGHTH, tuple(("R", d) if d else None for d in right), v["intensity"], track="right").tracks
              + sequence(v["tempo"], METER, EIGHTH, tuple(("L", d) if d else None for d in left), v["intensity"], track="left").tracks)
    return Sheet(v["tempo"], METER, tracks)


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
