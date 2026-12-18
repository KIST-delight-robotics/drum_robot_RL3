"""One line of the music: notes and rests one after another, each starting where the last ended.

A track is one voice: it plays one note at a time. Notes at the same time (a hand on the
snare while the other is on the hi-hat) go on separate tracks of a sheet (sheet.py).
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator

from score.base.duration import Duration
from score.base.note import Event, Note, Rest


@dataclass(frozen=True)
class Track:
    name: str
    events: tuple[Event, ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Track.name {self.name!r}: expected a name")
        object.__setattr__(self, "events", tuple(self.events))
        for event in self.events:
            if not isinstance(event, (Note, Rest)):
                raise ValueError(f"Track {self.name!r}: {event!r} is neither a Note nor a Rest")

    @property
    def length(self) -> Duration:
        """Sum of the lengths of its events, in quarter notes."""
        return sum((event.length for event in self.events), Fraction(0))

    def timed(self) -> Iterator[tuple[Fraction, Event]]:
        """(start, event) of every event, start in quarter notes from 0."""
        start = Fraction(0)
        for event in self.events:
            yield start, event
            start += event.length

    def notes(self) -> list[tuple[Fraction, Note]]:
        """(start, note) of the notes only."""
        return [(start, event) for start, event in self.timed() if isinstance(event, Note)]

    def rests(self) -> list[tuple[Fraction, Rest]]:
        """(start, rest) of the rests only."""
        return [(start, event) for start, event in self.timed() if isinstance(event, Rest)]

    def then(self, *events: Event) -> "Track":
        """This track with events added at its end."""
        return Track(self.name, self.events + tuple(events))
