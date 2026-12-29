"""The training stages: what is played, not how it is rewarded.

Each stage is a module here with:

    KIND         what its scores are, for the logs
    sheets()     every Sheet of the stage: the product of its variations (`variations`)

The musical elements (Tempo, Meter, lengths, hands) are those of score.base; the values below
are what the stages choose from them. Either hand plays every drum of score.base.DRUMS,
assumed: the left reaches the hi-hat (measured: with the waist at +0.6 to +1.3 rad), the ride
and the right crash, and the right the left crash, with the waist turned; not all of it
measured. `train.py --stage 1` plays stage 1, `--stage 0 1
--stage_weights 0.3 1` a mix (`mix`).
"""

import dataclasses
import importlib
import itertools
import math
import random
from dataclasses import dataclass

from score.base import EIGHTH, QUARTER, SIXTEENTH, Meter

# Stage number -> module of this package.
MODULES = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "far", 10: "groove", 11: "songs"}
# Stages that only weight up part of another stage (far: of stage 1); recall_hand_core leaves them out.
EXTRA = ("far",)

# What the stages play, of the elements of score.base: in 4/4, sheets of HITS notes of one of
# LENGTHS. Each stage sets its own tempi and intensities.
METER = Meter()
HITS = 16
LENGTHS = (QUARTER, EIGHTH, SIXTEENTH)


def variations(axes: dict[str, tuple], exclude=None, key=None) -> list[dict]:
    """Every combination of the values of `axes` (name -> values), in order, as dicts. Those
    `exclude(v)` is true for are left out. With `key`, of those with the same `key(v)` only
    the first is kept."""
    out, seen = [], set()
    for values in itertools.product(*axes.values()):
        v = dict(zip(axes, values))
        if exclude is not None and exclude(v):
            continue
        k = key(v) if key is not None else tuple(values)
        if k not in seen:
            seen.add(k)
            out.append(v)
    return out


def with_rests(base: list[dict], placements: int, rests: int, seed: int) -> list[dict]:
    """Each variation of `base` `placements` times, with "rests": the indices of `rests` of its
    HITS events made rests, a different set each time, drawn with random.Random(seed)."""
    sets = list(itertools.combinations(range(HITS), rests))
    rng = random.Random(seed)
    return [{**v, "rests": chosen} for v in base for chosen in rng.sample(sets, placements)]


def rested(pattern: tuple, rests: tuple) -> tuple:
    """`pattern` spread over HITS events, a rest of the hand whose turn it was at the indices of
    `rests` ("-L" or "-R", score/generator/repeat.py)."""
    return tuple("-" + pattern[i % len(pattern)] if i in rests else pattern[i % len(pattern)] for i in range(HITS))


@dataclass(frozen=True)
class StageCfg:
    name: str  # module of this package, or "song" with `song`
    # Time before the first hit time [s]; the windows show the hits from reveal_s before it
    # (inf: from the start); time after the last hit time [s], then the episode ends. The
    # hands wait over the snare while their windows are empty (rewards/phase/idle.py).
    lead_in_s: float = 2.5
    reveal_s: float = 1.0
    tail_s: float = 2.0
    # name "song": the one sheet of this MIDI file (score/reader/midi.py; the kick on the drum
    # `kick` or left out) or table (.tsv, score/reader/tsv.py).
    song: str | None = None
    kick: str | None = None

    def __post_init__(self):
        if (self.name == "song") != (self.song is not None):
            raise ValueError(f"StageCfg: name {self.name!r} with song {self.song!r}: a song goes with the name 'song' and only with it")
        if self.name != "song" and self.name not in MODULES.values():
            raise ValueError(f"StageCfg.name = {self.name!r}: expected one of {list(MODULES.values())} or 'song'")
        for field in ("lead_in_s", "tail_s"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"StageCfg.{field} = {value!r}: expected a time of at least 0")
        if not self.reveal_s > 0:
            raise ValueError(f"StageCfg.reveal_s = {self.reveal_s!r}: expected a time above 0")

    @property
    def module(self):
        return importlib.import_module(f"drum_robot.tasks.stages.{self.name}")

    def sheets(self) -> list:
        """The sheets of the stage: of its module, or the song."""
        if self.song is None:
            return self.module.sheets()
        from score.reader import read_song
        return [read_song(self.song, self.kick).sheet]


STAGES = {number: StageCfg(name) for number, name in MODULES.items()}
# (weight, StageCfg) pairs.
StageMix = tuple[tuple[float, StageCfg], ...]


def mix(stages: list[int], weights: list[float] | None = None) -> StageMix:
    """These stages, each new score from one of them by its weight (default: the same for all)."""
    weights = weights or [1.0] * len(stages)
    if len(weights) != len(stages):
        raise ValueError(f"{len(stages)} stages and {len(weights)} weights")
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise ValueError(f"No stages {unknown}; there are {sorted(STAGES)}")
    return tuple((float(weight), STAGES[stage]) for stage, weight in zip(stages, weights))


def replace_all(stages: StageMix, **changes) -> StageMix:
    """The mix with these StageCfg fields changed in every stage."""
    return tuple((weight, dataclasses.replace(cfg, **changes)) for weight, cfg in stages)
