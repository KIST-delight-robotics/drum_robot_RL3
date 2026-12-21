"""Stage 3: stage 1 with rests. Each sheet of stage 1 (one drum, one hand, HITS notes) three
times, each with RESTS of its HITS notes made rests, at places drawn for that sheet: 3744 x 3
= 11232 sheets. The places are drawn once, with a fixed seed, so the sheets are the same in
every run.
"""

from drum_robot.tasks.stages import HITS, METER, one, rested, with_rests
from score.base import Sheet
from score.generator import repeat

KIND = "repeat_rests"
PLACEMENTS = 3
RESTS = 4
SEED = 3
VARIATIONS = with_rests(one.VARIATIONS, PLACEMENTS, RESTS, SEED)


def sheet(v: dict) -> Sheet:
    bars = HITS * v["length"] / METER.bar
    return repeat(v["tempo"], METER, int(bars), v["drum"], v["length"], rested((v["hand"],), v["rests"]), v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
