"""Stage 6: both hands at once, each on its own drum, HITS times in a row.

Its variations: a pair (left drum, right drum) of score.base.TWO_HAND_RULE but the same drum for
both, which the sticks would hit together, and but the WIDE pairs, which one waist angle likely
does not reach at once, and but the pairs with a hand off its one.HAND_DRUMS (22 pairs), times a tempo of one.TEMPI (13) times a note length
of LENGTHS (3) times an intensity of one.INTENSITIES (6), the same for both hands: 5148
sheets.
"""

from drum_robot.tasks.stages import HITS, LENGTHS, METER, one, variations
from score.base import TWO_HAND_RULE, Sheet
from score.generator import repeat

KIND = "unison"
# Far apart (0.82 to 0.93 m), at the two ends of the kit: allowed one after the other, not at once.
WIDE = {("hihat", "crash_r"), ("hihat", "ride"), ("crash_l", "crash_r")}
PAIRS = tuple((left, right) for left, right in TWO_HAND_RULE
              if left != right and (left, right) not in WIDE and one.plays(left, right))
AXES = {"drums": PAIRS, "tempo": one.TEMPI, "length": LENGTHS, "intensity": one.INTENSITIES}
VARIATIONS = variations(AXES)


def sheet(v: dict) -> Sheet:
    bars = int(HITS * v["length"] / METER.bar)
    left, right = v["drums"]
    tracks = (repeat(v["tempo"], METER, bars, left, v["length"], ("L",), v["intensity"], track="left").tracks
              + repeat(v["tempo"], METER, bars, right, v["length"], ("R",), v["intensity"], track="right").tracks)
    return Sheet(v["tempo"], METER, tracks)


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
