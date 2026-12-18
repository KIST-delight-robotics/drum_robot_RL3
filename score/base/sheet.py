"""A whole piece: tempo, time signature and its tracks, laid out from position 0.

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

    def __post_init__(self):
        if not isinstance(self.tempo, Tempo):
            raise ValueError(f"Sheet.tempo {self.tempo!r}: expected a Tempo")
        if not isinstance(self.meter, Meter):
            raise ValueError(f"Sheet.meter {self.meter!r}: expected a Meter")
        object.__setattr__(self, "tracks", tuple(self.tracks))
        for track in self.tracks:
            if not isinstance(track, Track):
                raise ValueError(f"Sheet {self.title!r}: {track!r} is not a Track")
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
        return self.tempo.seconds(self.length)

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
        return Sheet(self.tempo, self.meter, tracks, self.title)
