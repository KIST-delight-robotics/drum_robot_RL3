"""A whole piece: tempo, time signature and its tracks, laid out from position 0.

`tempo` holds from 0; `tempo_changes` (position, Tempo) pairs, positions ascending and above 0,
each holds from its position on. `seconds_at` follows them.

Every track starts at 0; a track that comes in later starts with a rest. A track shorter
than the sheet is silent after its end. `bars` counts the bars the music needs; the last one
is not filled up to its end.
"""

from dataclasses import dataclass, field
from fractions import Fraction

from score.base.duration import Duration
from score.base.meter import Meter
from score.base.note import Note
from score.base.tempo import Tempo
from score.base.track import Track


@dataclass(frozen=True)
class Sheet:
    tempo: Tempo
    meter: Meter = field(default_factory=Meter)
    tracks: tuple[Track, ...] = ()
    title: str = ""
    tempo_changes: tuple[tuple[Fraction, Tempo], ...] = ()

    def __post_init__(self):
        if not isinstance(self.tempo, Tempo):
            raise ValueError(f"Sheet.tempo {self.tempo!r}: expected a Tempo")
        if not isinstance(self.meter, Meter):
            raise ValueError(f"Sheet.meter {self.meter!r}: expected a Meter")
        object.__setattr__(self, "tracks", tuple(self.tracks))
        for track in self.tracks:
            if not isinstance(track, Track):
                raise ValueError(f"Sheet {self.title!r}: {track!r} is not a Track")
        changes = tuple((Fraction(at), tempo) for at, tempo in self.tempo_changes)
        object.__setattr__(self, "tempo_changes", changes)
        for at, tempo in changes:
            if not isinstance(tempo, Tempo) or at <= 0:
                raise ValueError(f"Sheet {self.title!r}: tempo change {(at, tempo)!r}: expected a position above 0 and a Tempo")
        if any(b <= a for (a, _), (b, _) in zip(changes, changes[1:])):
            raise ValueError(f"Sheet {self.title!r}: the tempo changes have to be at ascending positions")
        names = [track.name for track in self.tracks]
        if len(set(names)) != len(names):
            raise ValueError(f"Sheet {self.title!r}: track names {names} are not unique")

    @property
    def length(self) -> Duration:
        """Length of the longest track, in quarter notes."""
        return max((track.length for track in self.tracks), default=Fraction(0))

    @property
    def bars(self) -> int:
        return self.meter.bars(self.length)

    @property
    def seconds(self) -> float:
        return self.seconds_at(self.length)

    def seconds_at(self, position: Duration) -> float:
        """A position in quarter notes, in seconds from 0, through the tempo changes."""
        position, seconds, at, tempo = Fraction(position), 0.0, Fraction(0), self.tempo
        for change, next_tempo in self.tempo_changes:
            if change >= position:
                break
            seconds += tempo.seconds(change - at)
            at, tempo = change, next_tempo
        return seconds + tempo.seconds(position - at)

    def track(self, name: str) -> Track:
        for track in self.tracks:
            if track.name == name:
                return track
        raise KeyError(f"Sheet {self.title!r}: no track {name!r}")

    def notes(self) -> list[tuple[Fraction, str, Note]]:
        """(start, track name, note) of every note of every track, in time order; notes at the
        same start in the order of the tracks."""
        order = {track.name: i for i, track in enumerate(self.tracks)}
        found = [(start, track.name, note) for track in self.tracks for start, note in track.notes()]
        return sorted(found, key=lambda item: (item[0], order[item[1]]))

    def with_track(self, track: Track) -> "Sheet":
        """This sheet with a track added at the end, or put in place of the one of the same name."""
        if any(t.name == track.name for t in self.tracks):
            tracks = tuple(track if t.name == track.name else t for t in self.tracks)
        else:
            tracks = self.tracks + (track,)
        return Sheet(self.tempo, self.meter, tracks, self.title, self.tempo_changes)
