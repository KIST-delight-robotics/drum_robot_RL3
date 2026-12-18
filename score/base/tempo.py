"""How fast the music goes: beats per minute of a quarter note, and quarter notes to seconds.

One tempo for a whole sheet; tempo changes are not modelled.

`quarters` turns seconds back into the nearest fraction with a denominator up to 960; it
approximates, it does not snap to a grid of the meter.
"""

import math
from dataclasses import dataclass
from fractions import Fraction

from score.base.duration import Duration


@dataclass(frozen=True)
class Tempo:
    bpm: int | float | Fraction  # quarter notes per minute

    def __post_init__(self):
        if (isinstance(self.bpm, bool) or not isinstance(self.bpm, (int, float, Fraction))
                or not math.isfinite(self.bpm) or not self.bpm > 0):
            raise ValueError(f"Tempo.bpm {self.bpm!r}: expected a finite number above 0")

    @property
    def quarter_s(self) -> float:
        """Length of a quarter note [s]."""
        return 60.0 / float(self.bpm)

    def seconds(self, quarters: Duration) -> float:
        """A length or position in quarter notes, in seconds."""
        return float(quarters) * self.quarter_s

    def quarters(self, seconds: float) -> Fraction:
        """Seconds in quarter notes, as the nearest fraction with a small denominator."""
        return Fraction(seconds / self.quarter_s).limit_denominator(960)
