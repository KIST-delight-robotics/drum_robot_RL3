"""How beats are grouped: the time signature, and where a position falls in bars and beats.

Positions and lengths are in quarter notes (duration.py), from 0. In 4/4 a bar is 4 quarters
and a beat 1. A beat is the note value of the denominator: in 6/8 a beat is the eighth (1/2)
and a bar 6 of them, not the two dotted quarters a player feels.
"""

from dataclasses import dataclass
from fractions import Fraction

from score.base.duration import Duration


@dataclass(frozen=True)
class Meter:
    numerator: int = 4    # beats per bar
    denominator: int = 4  # the note value of a beat: 4 quarter, 8 eighth

    def __post_init__(self):
        if isinstance(self.numerator, bool) or not isinstance(self.numerator, int) or self.numerator < 1:
            raise ValueError(f"Meter.numerator {self.numerator!r}: expected a whole number of at least 1")
        if isinstance(self.denominator, bool) or not isinstance(self.denominator, int) or self.denominator not in (1, 2, 4, 8, 16, 32):
            raise ValueError(f"Meter.denominator {self.denominator!r}: expected 1, 2, 4, 8, 16 or 32")

    @property
    def beat(self) -> Duration:
        """Length of a beat in quarter notes."""
        return Fraction(4, self.denominator)

    @property
    def bar(self) -> Duration:
        """Length of a bar in quarter notes."""
        return self.numerator * self.beat

    def bar_of(self, position: Duration) -> int:
        """The bar a position falls in, from 0."""
        return int(_at_least_zero(position, "position") // self.bar)

    def beat_of(self, position: Duration) -> Fraction:
        """The beat within its bar, from 0; between beats a fraction."""
        return (_at_least_zero(position, "position") % self.bar) / self.beat

    def bars(self, length: Duration) -> int:
        """Bars needed to hold a length; a part bar counts as one."""
        return -int(-_at_least_zero(length, "length") // self.bar)

    def __str__(self) -> str:
        return f"{self.numerator}/{self.denominator}"


def _at_least_zero(value, what: str) -> Fraction:
    value = Fraction(value)
    if value < 0:
        raise ValueError(f"Meter: {what} {value} is below 0")
    return value
