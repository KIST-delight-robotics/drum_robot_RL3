"""Stage 0: nothing to play. The hands wait over the snare (rewards/phase/idle.py), still and without
touching a drum.

A sheet is RESTS rests of one length in 4/4, intensity 0. Its variations: a tempo of TEMPI
(60 to 120 BPM every 5) times a rest length of LENGTHS, 39 sheets, 2 to 16 s. Two pairs are the same in seconds (60 BPM
eighths and 120 BPM quarters, 60 BPM sixteenths and 120 BPM eighths); both are kept.
"""

from drum_robot.tasks.stages import LENGTHS, METER, variations
from score.base import Sheet, Tempo
from score.generator import repeat

KIND = "rest"
RESTS = 16
TEMPI = tuple(Tempo(bpm) for bpm in range(60, 121, 5))
AXES = {"tempo": TEMPI, "length": LENGTHS}
VARIATIONS = variations(AXES)


def sheet(v: dict) -> Sheet:
    bars = RESTS * v["length"] / METER.bar  # 16 rests fill whole bars of 4/4 at every length
    return repeat(v["tempo"], METER, int(bars), "snare", v["length"], (None,), intensity=0.0)  # the instrument is not played


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
