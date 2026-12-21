"""Stage 1: one drum, one hand, struck HITS times in a row.

Its variations: a drum (8) times a hand (2) times a tempo of TEMPI (13, 60 to 120 BPM every 5)
times a note length of LENGTHS (3) times an intensity of INTENSITIES (6, 0.5 to 1.0 every 0.1),
every one allowed: 3744 sheets.
"""

from drum_robot.tasks.stages import HITS, LENGTHS, METER, variations
from score.base import DRUMS, HANDS, Sheet, Tempo
from score.generator import repeat

KIND = "repeat"
TEMPI = tuple(Tempo(bpm) for bpm in range(60, 121, 5))
INTENSITIES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
AXES = {"drum": DRUMS, "hand": HANDS, "tempo": TEMPI, "length": LENGTHS, "intensity": INTENSITIES}
VARIATIONS = variations(AXES)


def sheet(v: dict) -> Sheet:
    bars = HITS * v["length"] / METER.bar  # 16 notes fill whole bars of 4/4 at every length
    return repeat(v["tempo"], METER, int(bars), v["drum"], v["length"], (v["hand"],), v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
