"""One instrument, struck over and over: a rhythm of one length, with the hands of a pattern.

The pattern is repeated across the whole sheet, not restarted at each bar. Each entry is "L"
or "R" (a note by that hand) or None (a rest):

    ("R",)                R R R R ...        one hand
    ("R", "L")            R L R L ...        hands taking turns
    ("R", "R", "L", "L")  R R L L ...
    ("R", "L", "R", None) R L R - ...

All in pure Python and in quarter notes as exact fractions; no seconds, no robot. Random
tempi, lengths and instruments, and what a robot can play, are chosen elsewhere.
"""

from fractions import Fraction

from score.base.duration import Duration, duration
from score.base.meter import Meter
from score.base.note import HANDS, Note, Rest

REST_OF = {"-" + hand: hand for hand in HANDS}  # pattern entries of a rest of one hand
from score.base.sheet import Sheet
from score.base.tempo import Tempo
from score.base.track import Track

TRACK = "repeat"


def repeat(tempo: Tempo, meter: Meter, bars: int, instrument: str, length: Duration,
           pattern: tuple[str | None, ...] = ("R",), intensity: float = 0.5, track: str = TRACK) -> Sheet:
    """A sheet of `bars` bars of events of one `length`, the hands of `pattern` in turn, in one
    track named `track`. The bars have to hold a whole number of such events. An entry of
    `pattern` is "L" or "R" (a note), None (a rest) or "-L" / "-R" (a rest of that hand)."""
    if isinstance(bars, bool) or not isinstance(bars, int) or bars < 1:
        raise ValueError(f"repeat: bars {bars!r}: expected a whole number of at least 1")
    length = duration(length)
    if isinstance(pattern, str) or not isinstance(pattern, (tuple, list)) or not pattern:
        raise ValueError(f"repeat: pattern {pattern!r}: expected a tuple of 'L', 'R' or None, not empty")
    pattern = tuple(pattern)
    for hand in pattern:
        if hand is not None and hand not in HANDS and hand not in REST_OF:
            raise ValueError(f"repeat: pattern {pattern!r}: each entry has to be one of {HANDS}, None or one of {tuple(REST_OF)}")
    note = Note(length, instrument, intensity)  # checks instrument and intensity, also when every entry is a rest
    if not isinstance(meter, Meter):
        raise ValueError(f"repeat: meter {meter!r}: expected a Meter")
    count = Fraction(meter.bar * bars) / length
    if count.denominator != 1:
        raise ValueError(f"repeat: {bars} bars of {meter} ({meter.bar * bars} quarters) do not hold a whole number "
                         f"of events of {length} quarters")
    events = []
    for i in range(int(count)):
        hand = pattern[i % len(pattern)]
        if hand is None or hand in REST_OF:
            events.append(Rest(length, REST_OF.get(hand)))
        else:
            events.append(Note(length, note.instrument, note.intensity, hand))
    return Sheet(tempo, meter, (Track(track, tuple(events)),))
