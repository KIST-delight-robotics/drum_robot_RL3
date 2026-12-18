"""Stage 7: the hands taking turns, each on its own drum, the right first, HITS notes: R on its
drum, L on its drum, R, L, ... The hands stay where they are; the two drums differ.

Its variations: a pair (left drum, right drum) of score.base.TWO_HAND_RULE but the same drum for
both, which is stage 2, and but the pairs with a hand off its one.HAND_DRUMS (23 pairs), times a tempo of one.TEMPI (13) times a note length of
LENGTHS (3) times an intensity of one.INTENSITIES (6): 5382 sheets. Sixteenths are kept: each
hand plays every other note.
"""

from drum_robot.tasks.stages import HITS, LENGTHS, METER, one, variations
from score.base import TWO_HAND_RULE, Sheet
from score.generator import move

KIND = "turns"
PAIRS = tuple((left, right) for left, right in TWO_HAND_RULE if left != right and one.plays(left, right))
AXES = {"drums": PAIRS, "tempo": one.TEMPI, "length": LENGTHS, "intensity": one.INTENSITIES}
VARIATIONS = variations(AXES)


def sheet(v: dict) -> Sheet:
    bars = int(HITS * v["length"] / METER.bar)
    left, right = v["drums"]
    return move(v["tempo"], METER, bars, (right, left), 1, v["length"], ("R", "L"), v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
