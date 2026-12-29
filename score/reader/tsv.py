"""A score from the table `python -m score.reader <song>.mid --out <song>.tsv` writes, after the
hands (or anything else) have been changed by hand: MIDI > TSV > play.

Read from the table:
    head line 1    meter, tempo and the tempo changes ("from quarter q: bpm")
    a note line    bar and beat (where), hand (L or R), drum, intensity
Rest lines, the seconds, length and bpm columns are left out: rests and lengths follow from the
notes of each hand as in midi.py, so a note moved to the other hand takes its rests along.

Refused (ValueError, with the line): a hand playing two notes at one time, more than one note per
hand, an unknown hand or drum, two hit times closer than `min_gap_s`. The hand rules of hands.py
are only reported (Song.hands["broken"], ["at"]: (line, seconds, rules)), not refused.
"""
import re
from collections import Counter
from fractions import Fraction

from score.base import DRUMS, Meter, Sheet, Tempo
from score.reader.hands import HandsCfg, check
from score.reader.midi import Song, tracks_of

COLUMNS = ("seconds", "bar", "beat", "hand", "drum", "intensity", "length", "bpm")
GRID = 48  # beats are written with 6 digits: snapped to 1/48 of a beat (triplets, 32nds)


def _number(text: str, what: str, line: int) -> Fraction:
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"line {line}: {what} {text!r} is not a number") from None


def read(path: str, title: str | None = None, min_gap_s: float = 0.11, hands: HandsCfg = HandsCfg()) -> Song:
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    head = re.search(r"meter (\d+)/(\d+), tempo ([0-9.]+)", lines[0] if lines else "")
    if head is None:
        raise ValueError(f"{path}: line 1 should hold 'meter n/d, tempo bpm' as score.reader writes it")
    meter = Meter(int(head.group(1)), int(head.group(2)))
    tempo = Tempo(Fraction(head.group(3)))
    changes = tuple((Fraction(q), Tempo(Fraction(b))) for q, b in re.findall(r"from quarter ([0-9./]+): ([0-9.]+)", lines[0]))

    notes = {}  # position -> {hand: (drum, intensity, line)}
    columns = None
    for number, text in enumerate(lines, start=1):
        if not text.strip() or text.startswith("#"):
            continue
        cells = text.split("\t")
        if columns is None:
            if tuple(cells[:len(COLUMNS)]) != COLUMNS:
                raise ValueError(f"{path}: line {number}: expected the columns {COLUMNS}")
            columns = cells
            continue
        if len(cells) < 6:
            raise ValueError(f"{path}: line {number}: {len(cells)} columns, expected {len(COLUMNS)}")
        _, bar, beat, hand, drum, intensity = cells[:6]
        if drum == "rest":
            continue
        if hand not in ("L", "R"):
            raise ValueError(f"{path}: line {number}: hand {hand!r}, expected L or R")
        if drum not in DRUMS:
            raise ValueError(f"{path}: line {number}: drum {drum!r}, expected one of {list(DRUMS)} or rest")
        bar_number, beat_number = _number(bar, "bar", number), _number(beat, "beat", number)
        if bar_number < 1 or bar_number.denominator != 1 or beat_number < 1:
            raise ValueError(f"{path}: line {number}: bar {bar} and beat {beat} count from 1")
        position = (bar_number - 1) * meter.bar + (beat_number - 1).limit_denominator(GRID) * meter.beat
        at = notes.setdefault(position, {})
        if hand in at:
            raise ValueError(f"{path}: line {number}: hand {hand} already plays {at[hand][0]} at bar {bar} beat {beat} "
                             f"(line {at[hand][2]}); one note per hand at a time")
        at[hand] = (drum, float(_number(intensity, "intensity", number)), number)
    if not notes:
        raise ValueError(f"{path}: no notes")

    probe = Sheet(tempo, meter, (), "", changes)
    times = [(position, probe.seconds_at(position)) for position in sorted(notes)]
    for (a, sa), (b, sb) in zip(times, times[1:]):
        if sb - sa < min_gap_s:
            first, second = min(x[2] for x in notes[a].values()), min(x[2] for x in notes[b].values())
            raise ValueError(f"{path}: lines {first} and {second}: hit times {sb - sa:.3f} s apart, at least {min_gap_s} s "
                             "(the hit matcher needs more than twice its timing tolerance between them)")

    found, broken = check([(seconds, {h: d for h, (d, _, _) in notes[p].items()}) for p, seconds in times], hands)
    at = [(min(x[2] for x in notes[times[k][0]].values()), round(times[k][1], 3), why) for k, why in found]
    played = [(p, h, d, i) for p, _ in times for h, (d, i, _) in sorted(notes[p].items())]
    per_hand = Counter(h for _, h, _, _ in played)
    name = title if title is not None else path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return Song(Sheet(tempo, meter, tracks_of(played), name, changes), Counter(), {},
                {"notes": dict(per_hand), "broken": broken, "at": at})
