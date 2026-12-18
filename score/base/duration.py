"""Musical lengths, in quarter notes as exact fractions.

A quarter note is 1, an eighth 1/2, a sixteenth 1/4. Exact fractions keep sums of triplets
and dotted notes free of rounding; seconds come only from a tempo (tempo.py).

The unit is the quarter note, not the whole note: "1/8" is an eighth of a quarter (a
thirty-second note), not an eighth note. An eighth note is EIGHTH = 1/2.
"""

from fractions import Fraction
from numbers import Rational

Duration = Fraction  # length in quarter notes

WHOLE = Fraction(4)
HALF = Fraction(2)
QUARTER = Fraction(1)
EIGHTH = Fraction(1, 2)
SIXTEENTH = Fraction(1, 4)
THIRTY_SECOND = Fraction(1, 8)

NAMES = {WHOLE: "whole", HALF: "half", QUARTER: "quarter", EIGHTH: "eighth", SIXTEENTH: "sixteenth",
         THIRTY_SECOND: "thirty-second"}


def duration(value) -> Duration:
    """A length in quarter notes from a whole number, fraction, string ("3/2") or float; above 0.
    A float is read as written (0.1 is 1/10), not as its binary value."""
    if isinstance(value, bool):
        raise ValueError(f"duration {value!r}: expected a number, not a bool")
    if isinstance(value, float):
        d = Fraction(repr(value))
    elif isinstance(value, (Rational, str)):
        d = Fraction(value)
    else:
        raise ValueError(f"duration {value!r}: expected a number or a string")
    if d <= 0:
        raise ValueError(f"duration {value!r}: expected a length above 0")
    return d


def dotted(d: Duration, dots: int = 1) -> Duration:
    """d with dots: each adds half of the previous part (1 dot: 1.5 d, 2 dots: 1.75 d)."""
    if not _whole(dots) or dots < 0:
        raise ValueError(f"dots {dots!r}: expected a whole number, 0 or more")
    return duration(d) * (2 - Fraction(1, 2 ** dots))


def tuplet(d: Duration, count: int = 3, in_space_of: int = 2) -> Duration:
    """One note of a tuplet: count notes of d in the space of in_space_of (triplet: 3 in 2)."""
    if not (_whole(count) and _whole(in_space_of)) or count < 1 or in_space_of < 1:
        raise ValueError(f"tuplet {count}:{in_space_of}: expected whole numbers of at least 1")
    return duration(d) * Fraction(in_space_of, count)


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def name(d: Duration) -> str:
    """The plain name of a length, or the fraction of quarter notes."""
    return NAMES.get(Fraction(d), f"{Fraction(d)} quarter")
