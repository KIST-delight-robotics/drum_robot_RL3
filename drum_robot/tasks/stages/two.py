"""Stage 2: one drum, the hands taking turns, HITS notes in a row: two hands together, sticks
kept apart over one drum.

Its variations: a drum (8) times which hand starts (2) times a tempo of TEMPI (13, 60 to 120
BPM every 5) times a note length of LENGTHS (3) times an intensity of INTENSITIES (6, 0.5 to
1.0 every 0.1), only the drums both hands play (BOTH, from one.HAND_DRUMS): 1872 sheets.
Each hand plays every other note; the sticks
meet over the drum 0.125 s apart at the fastest.
"""

from drum_robot.tasks.stages import HITS, LENGTHS, METER, one, variations
from score.base import DRUMS, HANDS, Sheet, Tempo
from score.generator import repeat

KIND = "alternate"
TEMPI = tuple(Tempo(bpm) for bpm in range(60, 121, 5))
INTENSITIES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
PATTERNS = (HANDS, HANDS[::-1])  # which hand starts
AXES = {"drum": DRUMS, "pattern": PATTERNS, "tempo": TEMPI, "length": LENGTHS, "intensity": INTENSITIES}
BOTH = tuple(d for d in one.HAND_DRUMS["L"] if d in one.HAND_DRUMS["R"])
VARIATIONS = variations(AXES, exclude=lambda v: v["drum"] not in BOTH)


def sheet(v: dict) -> Sheet:
    bars = HITS * v["length"] / METER.bar  # 16 notes fill whole bars of 4/4 at every length
    return repeat(v["tempo"], METER, int(bars), v["drum"], v["length"], v["pattern"], v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
