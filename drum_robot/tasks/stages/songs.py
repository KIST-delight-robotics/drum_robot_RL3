"""Stage 11 (songs): the songs of SONGS cut into pieces of BARS bars, a new piece every bar, each
at a tempo of SPEEDS times the song's. The policy learns the songs as they are played, in short
pieces; a whole song as one score is StageCfg("song", song=...).

SONGS: the songs in data/songs (not in git), each its table <song>.tsv if there is one (hands
changed by hand, score/reader/tsv.py), else <song>.mid.

A piece starts at its tempo there; notes are kept as the song has them (their hands from
score/reader/hands.py), cut at the end of the piece. Pieces without a note are left out. 2 bars
of sixteenths are 32 hit times, ScoreCfg.max_hits.
"""

from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from score.base import Note, Rest, Sheet, Tempo, Track
from score.reader import read_song

KIND = "song"
FOLDER = Path(__file__).resolve().parents[3] / "data" / "songs"


def _songs() -> tuple[str, ...]:
    stems = sorted({p.stem for p in FOLDER.glob("*.mid")} | {p.stem for p in FOLDER.glob("*.tsv")})
    return tuple(str(FOLDER / f"{stem}.tsv") if (FOLDER / f"{stem}.tsv").exists() else str(FOLDER / f"{stem}.mid")
                 for stem in stems)


SONGS = _songs()
BARS = 2
SPEEDS = (0.85, 1.0)  # faster than the song would bring sixteenths under MidiCfg.min_gap_s


def cut(sheet: Sheet, start: Fraction, length: Fraction, speed: float = 1.0, title: str = "") -> Sheet | None:
    """The part [start, start + length) of `sheet` (quarter notes) as a sheet of its own from 0,
    the tempo times `speed`; None if it has no note."""
    end = start + length
    tempo = sheet.tempo
    for at, t in sheet.tempo_changes:
        if at <= start:
            tempo = t
    changes = tuple((at - start, Tempo(t.bpm * speed)) for at, t in sheet.tempo_changes if start < at < end)
    tracks, any_note = [], False
    for track in sheet.tracks:
        notes = [(s, n) for s, n in track.notes() if start <= s < end]
        events, now = [], start
        for k, (s, n) in enumerate(notes):
            if s > now:
                events.append(Rest(s - now, n.hand))
            following = notes[k + 1][0] if k + 1 < len(notes) else end
            events.append(Note(min(n.length, following - s, end - s), n.instrument, n.intensity, n.hand))
            now = s + events[-1].length
        any_note = any_note or bool(notes)
        tracks.append(Track(track.name, tuple(events)))
    if not any_note:
        return None
    return Sheet(Tempo(tempo.bpm * speed), sheet.meter, tuple(tracks), title, changes)


@lru_cache(maxsize=None)
def pieces() -> tuple[Sheet, ...]:
    out = []
    if not SONGS:
        raise ValueError(f"Stage songs: no .mid or .tsv in {FOLDER} (not in git: see README)")
    for path in SONGS:
        sheet = read_song(path).sheet
        bar = sheet.meter.bar
        for first in range(max(1, sheet.bars - BARS + 1)):
            for speed in SPEEDS:
                piece = cut(sheet, first * bar, BARS * bar, speed, f"{sheet.title} bar {first + 1} x{speed}")
                if piece is not None:
                    out.append(piece)
    return tuple(out)


def sheets() -> list[Sheet]:
    return list(pieces())
