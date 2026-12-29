"""A drum part of a Standard MIDI File as a Sheet: the General MIDI drum notes (channel 10) on the
drums of score.base.DRUMS, with hands from hands.py.

Read without a MIDI library: note-ons, tempo and time signature events of every track.
    kick, pedal hi-hat   left out (no feet), or the kick on the drum `kick`
    snare, side stick    snare
    hi-hat               hihat (open and closed alike)
    ride, ride bell      ride
    crash 1              crash_r
    crash 2, china, splash  crash_l
    toms                 floor, mid, high by pitch within the song (`toms`)
Others (cowbell, tambourine, ...) are left out. The intensity is the velocity / 127, cut to
`intensity`. Positions are the MIDI ticks as exact fractions of a quarter note.
"""
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction

from score.base import QUARTER, Meter, Note, Rest, Sheet, Tempo, Track
from score.reader.hands import HandsCfg, assign

KICK = (35, 36)
PEDAL = (44,)
DRUM_OF = {37: "snare", 38: "snare", 39: "snare", 40: "snare",
           42: "hihat", 46: "hihat",
           51: "ride", 53: "ride", 59: "ride",
           49: "crash_r", 57: "crash_l", 52: "crash_l", 55: "crash_l"}
# General MIDI toms, low to high, in the classes merged first when a song has more than three.
TOM_CLASSES = ((41, 43), (45, 47), (48, 50))
TOMS = tuple(p for c in TOM_CLASSES for p in c)


@dataclass(frozen=True)
class MidiCfg:
    kick: str | None = None  # drum the kick is played on; None: left out
    intensity: tuple[float, float] = (0.5, 1.0)  # velocity / 127 cut to this range
    trim: bool = True  # start at the bar of the first note
    # A hit time closer than this to the last one kept is left out ("close" in dropped): the
    # hit matcher needs more than twice its timing tolerance (0.05 s) between two hit times.
    min_gap_s: float = 0.11
    hands: HandsCfg = field(default_factory=HandsCfg)


@dataclass
class Song:
    sheet: Sheet
    dropped: Counter  # GM pitch or reason -> notes left out
    toms: dict  # GM pitch -> drum
    hands: dict  # what hands.assign reports


def _vlq(data: bytes, i: int) -> tuple[int, int]:
    value = 0
    while True:
        b = data[i]
        i += 1
        value = (value << 7) | (b & 0x7F)
        if not b & 0x80:
            return value, i


def parse(path: str) -> tuple[int, list, list, list]:
    """(ticks per quarter, tempos [(tick, us per quarter)], time signatures [(tick, beats,
    beat unit)], notes [(tick, pitch, velocity)] of channel 10), all tracks merged."""
    data = open(path, "rb").read()
    if data[:4] != b"MThd":
        raise ValueError(f"{path}: not a Standard MIDI File")
    _, count, ppq = struct.unpack(">HHH", data[8:14])
    if ppq & 0x8000:
        raise ValueError(f"{path}: SMPTE time division is not read")
    i = 8 + struct.unpack(">I", data[4:8])[0]
    tempos, meters, notes = [], [], []
    for _ in range(count):
        if data[i:i + 4] != b"MTrk":
            raise ValueError(f"{path}: expected a track at byte {i}")
        end = i + 8 + struct.unpack(">I", data[i + 4:i + 8])[0]
        j, tick, status = i + 8, 0, None
        while j < end:
            delta, j = _vlq(data, j)
            tick += delta
            b = data[j]
            if b == 0xFF:
                kind = data[j + 1]
                n, j = _vlq(data, j + 2)
                if kind == 0x51:
                    tempos.append((tick, int.from_bytes(data[j:j + 3], "big")))
                elif kind == 0x58:
                    meters.append((tick, data[j], 2 ** data[j + 1]))
                j += n
            elif b in (0xF0, 0xF7):
                n, j = _vlq(data, j + 1)
                j += n
            else:
                if b & 0x80:
                    status, j = b, j + 1
                kind, channel = status >> 4, status & 0x0F
                size = 1 if kind in (0xC, 0xD) else 2
                if kind == 0x9 and channel == 9 and data[j + 1] > 0:
                    notes.append((tick, data[j], data[j + 1]))
                j += size
        i = end
    return ppq, sorted(tempos), sorted(meters), sorted(notes)


def tom_drums(pitches) -> dict:
    """The tom pitches of a song on floor, mid and high, low to high. More than three: those of
    a class of TOM_CLASSES merged, low classes first. Two: floor and high; one: mid."""
    groups = [[p] for p in sorted(set(pitches))]
    for cls in TOM_CLASSES:
        if len(groups) <= 3:
            break
        merged = [p for g in groups for p in g if p in cls]
        if len(merged) > 1:
            groups = [g for g in groups if not set(g) & set(cls)] + [merged]
            groups.sort(key=min)
    while len(groups) > 3:  # still more: merge the two lowest
        groups = [groups[0] + groups[1]] + groups[2:]
    names = {1: ("mid",), 2: ("floor", "high"), 3: ("floor", "mid", "high")}.get(len(groups), ())
    return {p: name for g, name in zip(groups, names) for p in g}


def read(path: str, cfg: MidiCfg = MidiCfg(), title: str | None = None) -> Song:
    ppq, tempos, meters, notes = parse(path)
    if not notes:
        raise ValueError(f"{path}: no drum notes on channel 10")
    toms = tom_drums(p for _, p, _ in notes if p in TOMS)
    low, high = cfg.intensity
    dropped = Counter()
    at = defaultdict(dict)  # tick -> drum -> intensity
    for tick, pitch, velocity in notes:
        if pitch in KICK and cfg.kick is not None:
            drum = cfg.kick
        else:
            drum = DRUM_OF.get(pitch) or toms.get(pitch)
        if drum is None:
            dropped["kick" if pitch in KICK else "pedal" if pitch in PEDAL else pitch] += 1
            continue
        hard = min(high, max(low, velocity / 127))
        at[tick][drum] = max(hard, at[tick].get(drum, 0.0))

    beats, unit = (meters[0][1], meters[0][2]) if meters else (4, 4)
    meter = Meter(beats, unit)
    bar = Fraction(beats * 4, unit) * ppq  # ticks per bar
    shift = (min(at) // bar) * bar if cfg.trim else 0
    tempos = tempos or [(0, 500000)]

    def tempo_at(tick: int) -> Tempo:
        us = [u for t, u in tempos if t <= tick]
        return Tempo(Fraction(60_000_000, us[-1] if us else tempos[0][1]))

    changes = tuple((Fraction(t - shift, ppq), Tempo(Fraction(60_000_000, u))) for t, u in tempos if t > shift)
    first = tempo_at(shift)
    probe = Sheet(first, meter, (), "", changes)

    groups, last = [], None
    for t in sorted(at):
        seconds = probe.seconds_at(Fraction(t - shift, ppq))
        if last is not None and seconds - last < cfg.min_gap_s:
            dropped["close"] += len(at[t])
            continue
        groups.append((Fraction(t - shift, ppq), seconds, at[t]))
        last = seconds
    played, report = assign(groups, cfg.hands)
    dropped.update(report.pop("dropped"))

    name = title if title is not None else path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return Song(Sheet(first, meter, tracks_of(played), name, changes), dropped, toms, report)


def tracks_of(played) -> list[Track]:
    """Tracks "L" and "R" of the notes [(position, hand, drum, intensity)] in time order: a note
    lasts to the hand's next note, at most a quarter; rests fill the rest."""
    tracks = []
    for hand in ("L", "R"):
        mine = [(pos, drum, hard) for pos, h, drum, hard in played if h == hand]
        events, now = [], Fraction(0)
        for k, (pos, drum, hard) in enumerate(mine):
            if pos > now:
                events.append(Rest(pos - now, hand))
            following = mine[k + 1][0] if k + 1 < len(mine) else pos + QUARTER
            length = min(following - pos, QUARTER)
            events.append(Note(length, drum, hard, hand))
            now = pos + length
        tracks.append(Track(hand, events))
    return tracks
