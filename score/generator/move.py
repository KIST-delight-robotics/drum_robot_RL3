"""Instruments in turn, each struck `every` times before the next: a rhythm of one length,
with the hands of a pattern.

    ("snare", "mid"), every 4, ("R",)    snare x4, mid x4, snare x4, ...    one hand moving
    ("snare", "mid"), every 1, ("R",)    snare mid snare mid ...

Like repeat (repeat.py), the instruments and the pattern run on across the whole sheet; a rest
of the pattern takes its place in the turns of the instruments as well.
"""

from fractions import Fraction

from score.base.duration import Duration, duration
from score.base.meter import Meter
from score.base.note import HANDS, Note, Rest
from score.base.sheet import Sheet
from score.base.tempo import Tempo
from score.base.track import Track

TRACK = "move"


def move(tempo: Tempo, meter: Meter, bars: int, instruments: tuple[str, ...], every: int, length: Duration,
         pattern: tuple[str | None, ...] = ("R",), intensity: float = 0.5) -> Sheet:
    """A sheet of `bars` bars of events of one `length`: `instruments` in turn, `every` events
    each, the hands of `pattern` in turn. The bars have to hold a whole number of events."""
    if isinstance(bars, bool) or not isinstance(bars, int) or bars < 1:
        raise ValueError(f"move: bars {bars!r}: expected a whole number of at least 1")
    if isinstance(every, bool) or not isinstance(every, int) or every < 1:
        raise ValueError(f"move: every {every!r}: expected a whole number of at least 1")
    if isinstance(instruments, str) or not isinstance(instruments, (tuple, list)) or not instruments:
        raise ValueError(f"move: instruments {instruments!r}: expected a tuple of instrument names, not empty")
    if isinstance(pattern, str) or not isinstance(pattern, (tuple, list)) or not pattern:
        raise ValueError(f"move: pattern {pattern!r}: expected a tuple of 'L', 'R' or None, not empty")
    for hand in pattern:
        if hand is not None and hand not in HANDS:
            raise ValueError(f"move: pattern {pattern!r}: each entry has to be one of {HANDS} or None")
    length = duration(length)
    notes = [Note(length, instrument, intensity) for instrument in instruments]  # checks names and intensity
    if not isinstance(meter, Meter):
        raise ValueError(f"move: meter {meter!r}: expected a Meter")
    count = Fraction(meter.bar * bars) / length
    if count.denominator != 1:
        raise ValueError(f"move: {bars} bars of {meter} ({meter.bar * bars} quarters) do not hold a whole number "
                         f"of events of {length} quarters")
    events = []
    for i in range(int(count)):
        hand, note = pattern[i % len(pattern)], notes[(i // every) % len(notes)]
        events.append(Rest(length) if hand is None else Note(length, note.instrument, note.intensity, hand))
    return Sheet(tempo, meter, (Track(TRACK, tuple(events)),))
