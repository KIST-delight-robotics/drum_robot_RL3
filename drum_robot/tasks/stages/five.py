"""Stage 5: one hand moving between two drums, a number of notes (EVERY) on each in turn, HITS notes.

Its variations: a pair of drums of score.base.ONE_HAND_RULE times a hand (2), both drums among
the hand's one.HAND_DRUMS (20 pairs for the left, 42 for the right), times a tempo of one.TEMPI
(13) times a note length of LENGTHS (4 and 8; 2) times an intensity of one.INTENSITIES (6) times
the notes on each drum before it moves, EVERY (4 or 2): 19344 sheets. No sixteenths: one hand rarely moves between drums at
sixteenths; the hands take turns there.
"""

from drum_robot.tasks.stages import HITS, METER, one, variations
from score.base import EIGHTH, HANDS, ONE_HAND_RULE, QUARTER, Sheet
from score.generator import move

KIND = "move"
EVERY = (4, 2)
LENGTHS = (QUARTER, EIGHTH)
AXES = {"drums": ONE_HAND_RULE, "hand": HANDS, "tempo": one.TEMPI, "length": LENGTHS, "intensity": one.INTENSITIES, "every": EVERY}
VARIATIONS = variations(AXES, exclude=lambda v: not set(v["drums"]) <= set(one.HAND_DRUMS[v["hand"]]))


def sheet(v: dict) -> Sheet:
    bars = HITS * v["length"] / METER.bar
    return move(v["tempo"], METER, int(bars), v["drums"], v["every"], v["length"], (v["hand"],), v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
