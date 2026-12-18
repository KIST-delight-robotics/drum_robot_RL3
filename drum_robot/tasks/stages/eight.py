"""Stage 8: a fill from left to right. The hands take turns, the right first, EVERY notes on each
of FILL drums in turn, then the next drum to the right: R sn, L sn, R hi, L hi, R mid, ... The
right hand always plays a new drum first, so the arms do not cross (score.base.TWO_HAND_RULE).

Its variations: FILL drums of score.base.LEFT_TO_RIGHT in that order (8 choose 4 = 70; every
pair of hands and moves on the way has to be allowed by the two-hand and one-hand rules) times
EVERY (4 or 2) times a tempo of one.TEMPI (13) times a note length of LENGTHS (3) times an
intensity of one.INTENSITIES (6): 32760 sheets. With 2 notes on each drum the fill takes 8 of
the HITS events and the rest are rests: played twice, it would jump back from the right end
with the arms crossed. Sixteenths are kept: each hand plays every other note.
"""

import itertools

from drum_robot.tasks.stages import HITS, LENGTHS, METER, one, variations
from score.base import LEFT_TO_RIGHT, ONE_HAND_RULE, TWO_HAND_RULE, Sheet
from score.generator import move

KIND = "fill"
FILL = 4
EVERY = (4, 2)


def pattern(every: int) -> tuple:
    notes = FILL * every
    return ("R", "L") * (notes // 2) + (None,) * (HITS - notes)


def allowed(drums: tuple, every: int) -> bool:
    """Every moment keeps the hands where TWO_HAND_RULE allows, every move of one hand ONE_HAND_RULE."""
    two, one_hand = set(TWO_HAND_RULE), set(ONE_HAND_RULE)
    at = {"L": None, "R": None}
    for i, hand in enumerate(pattern(every)):
        if hand is None:
            continue
        drum = drums[(i // every) % len(drums)]
        if at[hand] is not None and at[hand] != drum and (at[hand], drum) not in one_hand:
            return False
        at[hand] = drum
        if at["L"] is not None and at["R"] is not None and (at["L"], at["R"]) not in two:
            return False
    return True


FILLS = tuple(itertools.combinations(LEFT_TO_RIGHT, FILL))
AXES = {"drums": FILLS, "every": EVERY, "tempo": one.TEMPI, "length": LENGTHS, "intensity": one.INTENSITIES}
VARIATIONS = variations(AXES, exclude=lambda v: not allowed(v["drums"], v["every"]))


def sheet(v: dict) -> Sheet:
    bars = int(HITS * v["length"] / METER.bar)
    return move(v["tempo"], METER, bars, v["drums"], v["every"], v["length"], pattern(v["every"]), v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
