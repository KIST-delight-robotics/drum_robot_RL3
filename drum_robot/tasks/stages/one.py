"""Stage 1: one drum, one hand, struck HITS times in a row.

Its variations: a drum (8) times a hand (2) times a tempo of TEMPI (13, 60 to 120 BPM every 5)
times a note length of LENGTHS (3) times an intensity of INTENSITIES (6, 0.5 to 1.0 every 0.1),
but only the drums of HAND_DRUMS for each hand: 12 pairs, 2808 sheets.
"""

from drum_robot.tasks.stages import HITS, LENGTHS, METER, variations
from score.base import DRUMS, HANDS, Sheet, Tempo
from score.generator import repeat

KIND = "repeat"
# The drums each hand plays. The left arm does not reach the ride and the right crash, and the
# hi-hat only at the end of its elbow and wrist range; the right arm does not reach the left
# crash (static reach, docs/robot_physics.md). With targets a hand cannot strike, the policy
# learns the right hand and leaves the left one hovering over the drums.
HAND_DRUMS = {"L": ("snare", "floor", "mid", "high", "crash_l"),
              "R": ("snare", "floor", "mid", "high", "hihat", "ride", "crash_r")}
TEMPI = tuple(Tempo(bpm) for bpm in range(60, 121, 5))
INTENSITIES = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
AXES = {"drum": DRUMS, "hand": HANDS, "tempo": TEMPI, "length": LENGTHS, "intensity": INTENSITIES}
VARIATIONS = variations(AXES, exclude=lambda v: v["drum"] not in HAND_DRUMS[v["hand"]])


def plays(left: str, right: str) -> bool:
    """Both hands on drums of their own HAND_DRUMS."""
    return left in HAND_DRUMS["L"] and right in HAND_DRUMS["R"]


def sheet(v: dict) -> Sheet:
    bars = HITS * v["length"] / METER.bar  # 16 notes fill whole bars of 4/4 at every length
    return repeat(v["tempo"], METER, int(bars), v["drum"], v["length"], (v["hand"],), v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
