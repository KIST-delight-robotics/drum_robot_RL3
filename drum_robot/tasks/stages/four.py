"""Stage 4: stage 2 with rests. Each sheet of stage 2 (one drum, the hands taking turns, HITS
notes) three times, each with RESTS of its HITS notes made rests, at places drawn for that
sheet: 3744 x 3 = 11232 sheets. A rest leaves a gap in the turns: one hand may then play two
notes in a row. The places are drawn once, with a fixed seed.
"""

from drum_robot.tasks.stages import HITS, METER, rested, two, with_rests
from score.base import Sheet
from score.generator import repeat

KIND = "alternate_rests"
PLACEMENTS = 3
RESTS = 4
SEED = 4
VARIATIONS = with_rests(two.VARIATIONS, PLACEMENTS, RESTS, SEED)


def sheet(v: dict) -> Sheet:
    bars = HITS * v["length"] / METER.bar
    return repeat(v["tempo"], METER, int(bars), v["drum"], v["length"], rested(v["pattern"], v["rests"]), v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
