"""A sheet written out event by event: each event a (hand, instrument) note or None, a rest, all
of one length. For patterns the other generators do not make, such as the hands on drums that
change apart.

    (("R", "hihat"), ("L", "snare"), ("R", "snare"), ("L", "snare"))
"""

from fractions import Fraction

from score.base.duration import Duration, duration
from score.base.meter import Meter
from score.base.note import HANDS, Note, Rest
from score.base.sheet import Sheet
from score.base.tempo import Tempo
from score.base.track import Track

TRACK = "sequence"


def sequence(tempo: Tempo, meter: Meter, length: Duration, events: tuple, intensity: float = 0.5,
             track: str = TRACK) -> Sheet:
    """A sheet of `events`, each `length` long. The events have to fill whole bars."""
    length = duration(length)
    if isinstance(events, str) or not isinstance(events, (tuple, list)) or not events:
        raise ValueError(f"sequence: events {events!r}: expected (hand, instrument) pairs or None, not empty")
    if not isinstance(meter, Meter):
        raise ValueError(f"sequence: meter {meter!r}: expected a Meter")
    if (Fraction(len(events)) * length / meter.bar).denominator != 1:
        raise ValueError(f"sequence: {len(events)} events of {length} quarters do not fill whole bars of {meter}")
    out = []
    for event in events:
        if event is None:
            out.append(Rest(length))
            continue
        if not isinstance(event, (tuple, list)) or len(event) != 2 or event[0] not in HANDS:
            raise ValueError(f"sequence: event {event!r}: expected (hand of {HANDS}, instrument) or None")
        out.append(Note(length, event[1], intensity, event[0]))  # checks the instrument and intensity
    return Sheet(tempo, meter, (Track(track, tuple(out)),))
