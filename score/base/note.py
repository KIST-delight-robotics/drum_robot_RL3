"""What is played or left out for a length: a note on an instrument, or a rest.

An instrument is a name of instrument.DRUMS ("snare", "hihat"); whether a robot can play it
is not decided here. The hand is the sticking written in the score
("L", "R"), or None when the score leaves it open.
"""

from dataclasses import dataclass

from score.base.duration import Duration, duration
from score.base.instrument import DRUMS

HANDS = ("L", "R")


@dataclass(frozen=True)
class Note:
    length: Duration
    instrument: str
    intensity: float = 0.5   # from 0 (softest) to 1 (loudest)
    hand: str | None = None  # "L", "R" or None

    def __post_init__(self):
        object.__setattr__(self, "length", duration(self.length))
        if self.instrument not in DRUMS:
            raise ValueError(f"Note.instrument {self.instrument!r}: expected one of {DRUMS}")
        if isinstance(self.intensity, bool) or not isinstance(self.intensity, (int, float)) or not 0.0 <= self.intensity <= 1.0:
            raise ValueError(f"Note.intensity {self.intensity!r}: expected a number from 0 to 1")
        if self.hand is not None and self.hand not in HANDS:
            raise ValueError(f"Note.hand {self.hand!r}: expected one of {HANDS} or None")


@dataclass(frozen=True)
class Rest:
    length: Duration
    hand: str | None = None  # the hand that rests, "L" or "R"; None: the hands of its track

    def __post_init__(self):
        object.__setattr__(self, "length", duration(self.length))
        if self.hand is not None and self.hand not in HANDS:
            raise ValueError(f"Rest.hand {self.hand!r}: expected one of {HANDS} or None")


Event = Note | Rest
