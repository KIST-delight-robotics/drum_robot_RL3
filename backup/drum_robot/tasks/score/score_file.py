"""Scores read from files (data/songs/*.json), for training and tests.

A file:

    {"name": "...", "bpm": 72,
     "hits": [{"beat": 0.0, "drum": "hihat", "hand": "R", "intensity": 0.75}, ...]}

    beat       from 0, in beats of `bpm` (0.5 an eighth, 0.25 a sixteenth)
    drum       a drum of the kit; the names of drum_cfg.py or one of ALIASES
    hand       "L" or "R"; may be left out for a drum that one hand only plays
    intensity  from 0 to 1, default 0.5

Hits at the same beat are played at once, one per hand. Other keys (lead_in_s, tail_s)
are ignored: the ScoreCfg of the part sets the lead-in and the tail.

A part with ScoreCfg.files plays these files: per episode one file and in it a window of
up to ScoreCfg.max_hits hit times, from a hit time drawn at random. A song longer than the
buffer is thus learned in pieces; with max_hits at least as many as its hit times, the
window is the whole song.

    python -m drum_robot.tasks.score.score_file data/songs/song.json   # what a file holds, and what drummers would not play
"""

import functools
import json
import math
from pathlib import Path

import torch

from drum_robot.tasks.score.common import natural
from drum_robot.tasks.score.common.drum_hands import DRUM_HANDS

REPO = Path(__file__).resolve().parents[3]
ALIASES = {"left_crash": "crash_l", "right_crash": "crash_r", "floor_tom": "floor", "mid_tom": "mid",
           "high_tom": "high", "hi_hat": "hihat", "hi-hat": "hihat"}
HANDS = {"L": 0, "R": 1}


def resolve(path: str) -> Path:
    """A path as given, else from the repository; a folder: its .json files."""
    found = Path(path) if Path(path).exists() else REPO / path
    if not found.exists():
        raise FileNotFoundError(f"No score file {path!r}")
    return found


def expand(paths) -> tuple[str, ...]:
    """Files and folders of files, as a sorted tuple of files."""
    out = []
    for path in paths:
        found = resolve(path)
        out += sorted(str(p) for p in found.glob("*.json")) if found.is_dir() else [str(found)]
    if not out:
        raise FileNotFoundError(f"No score files in {list(paths)}")
    return tuple(out)


@functools.cache
def read(path: str, drum_names: tuple[str, ...]) -> tuple[list[float], list[list[int]], list[list[float]]]:
    """The hit times [s] of a file, with the drum (-1 = none) and intensity of each hand."""
    found = resolve(path)
    data = json.loads(found.read_text())
    bpm = data.get("bpm")
    if not isinstance(bpm, (int, float)) or not bpm > 0:
        raise ValueError(f"{found.name}: bpm {bpm!r}, expected a number above 0")
    hits = data.get("hits")
    if not isinstance(hits, list) or not hits:
        raise ValueError(f"{found.name}: no hits")
    times: dict[float, tuple[list[int], list[float]]] = {}
    for number, hit in enumerate(hits):
        where = f"{found.name}, hit {number} ({hit})"
        drum = ALIASES.get(hit.get("drum"), hit.get("drum"))
        if drum not in drum_names:
            raise ValueError(f"{where}: unknown drum; the drums are {list(drum_names)} or {list(ALIASES)}")
        able = DRUM_HANDS[drum]
        hand = hit.get("hand")
        if hand is None and able != "both":
            hand = able[0].upper()
        if hand not in HANDS:
            raise ValueError(f"{where}: hand has to be \"L\" or \"R\"")
        if able != "both" and HANDS[hand] != ("left", "right").index(able):
            raise ValueError(f"{where}: {drum} is played by the {able} hand only (common/drum_hands.py)")
        beat, intensity = hit.get("beat"), hit.get("intensity", 0.5)
        if not isinstance(beat, (int, float)) or not math.isfinite(beat) or beat < 0:
            raise ValueError(f"{where}: beat has to be a number from 0")
        if not isinstance(intensity, (int, float)) or not 0 <= intensity <= 1:
            raise ValueError(f"{where}: intensity has to be from 0 to 1")
        drums, strengths = times.setdefault(float(beat), ([-1, -1], [0.0, 0.0]))
        if drums[HANDS[hand]] >= 0:
            raise ValueError(f"{where}: the {hand} hand already plays at this beat")
        drums[HANDS[hand]], strengths[HANDS[hand]] = drum_names.index(drum), float(intensity)
    beats = sorted(times)
    return [b * 60.0 / bpm for b in beats], [times[b][0] for b in beats], [times[b][1] for b in beats]


def longest_window_s(paths, size: int) -> float:
    """Longest a window of `size` hit times of these files lasts, first to last hit [s]."""
    longest = 0.0
    for path in paths:
        seconds = [t for t in hit_seconds(path)]
        for start in range(max(len(seconds) - size, 0) + 1):
            longest = max(longest, seconds[min(start + size, len(seconds)) - 1] - seconds[start])
    return longest


@functools.cache
def hit_seconds(path: str) -> list[float]:
    """The hit times of a file [s], without checking its drums."""
    data = json.loads(resolve(path).read_text())
    return [b * 60.0 / data["bpm"] for b in sorted({float(hit["beat"]) for hit in data["hits"]})]


class FileScores:
    """The files of a part, padded into tensors; `generate` cuts the windows."""

    def __init__(self, paths, drum_names: list[str], size: int, physics_dt: float, device):
        scores = [read(path, tuple(drum_names)) for path in paths]
        longest = max(len(seconds) for seconds, _, _ in scores)
        self.size, self.device = size, device
        self.ticks = torch.zeros(len(scores), longest, dtype=torch.int64, device=device)
        self.drum = torch.full((len(scores), longest, 2), -1, dtype=torch.int64, device=device)
        self.intensity = torch.zeros(len(scores), longest, 2, device=device)
        self.count = torch.tensor([len(seconds) for seconds, _, _ in scores], device=device)
        for f, (seconds, drum, intensity) in enumerate(scores):
            ticks = torch.tensor([round(s / physics_dt) for s in seconds], device=device)
            if (ticks[1:] <= ticks[:-1]).any():
                raise ValueError(f"{Path(paths[f]).name}: two hit times fall on the same physics step")
            self.ticks[f, :len(seconds)] = ticks
            self.drum[f, :len(seconds)] = torch.tensor(drum, device=device)
            self.intensity[f, :len(seconds)] = torch.tensor(intensity, device=device)
        # Shortest time between two hit times of any file.
        gaps = [b - a for seconds, _, _ in scores for a, b in zip(seconds[:-1], seconds[1:])]
        self.min_interval_ticks = round(min(gaps) / physics_dt) if gaps else 10**9

    def generate(self, n: int, g: torch.Generator, lead_ticks: int):
        """n windows: (ticks (n, size), drum (n, size, 2), intensity (n, size, 2), lengths (n,)),
        the first hit at lead_ticks."""
        rand = lambda: torch.rand(n, generator=g, device=self.device)
        f = (rand() * len(self.count)).long()
        count = self.count[f]
        start = (rand() * ((count - self.size).clamp(min=0) + 1)).long()
        index = (start[:, None] + torch.arange(self.size, device=self.device)).clamp(max=self.ticks.shape[1] - 1)
        ticks = self.ticks[f[:, None], index]
        ticks = ticks - ticks[:, :1] + lead_ticks
        return ticks, self.drum[f[:, None], index], self.intensity[f[:, None], index], torch.minimum(count - start, torch.tensor(self.size))


def problems(path: str, drum_names: list[str]) -> list[str]:
    """What common/natural.py would leave out of a generated score, beat by beat."""
    seconds, drums, _ = read(path, tuple(drum_names))
    out, last, crash = [], [None, None], [None, None]  # per hand: (time, drum) of its last hit
    for t, pair in zip(seconds, drums):
        names = [drum_names[d] if d >= 0 else None for d in pair]
        if all(names) and not natural.pair_ok(*names):
            out.append(f"{t:6.2f} s  at once: left {names[0]}, right {names[1]}")
        for hand in range(2):
            if names[hand] is None:
                continue
            other = last[1 - hand]
            if other and (last[hand] is None or other[0] >= last[hand][0]):  # the other hand played last
                left, right = (names[0], other[1]) if hand == 0 else (other[1], names[1])
                if not natural.pair_ok(left, right):
                    out.append(f"{t:6.2f} s  in a row: left {left}, right {right}")
            if last[hand] and t - last[hand][0] < natural.MIN_HAND_INTERVAL_S - 1e-9:
                out.append(f"{t:6.2f} s  {'LR'[hand]} hand again after {t - last[hand][0]:.3f} s")
            if names[hand] in natural.CRASHES:
                if crash[hand] is not None and t - crash[hand] < natural.CRASH_INTERVAL_S - 1e-9:
                    out.append(f"{t:6.2f} s  crash again after {t - crash[hand]:.3f} s")
                crash[hand] = t
        for hand in range(2):
            if names[hand]:
                last[hand] = (t, names[hand])
    return out


if __name__ == "__main__":
    import sys

    names = list(DRUM_HANDS)  # the kit, without the simulator; drum_cfg.py has the same order
    for path in expand(sys.argv[1:] or ["data/songs"]):
        seconds, drums, _ = read(path, tuple(names))
        hand_hits = [sum(1 for pair in drums if pair[h] >= 0) for h in range(2)]
        print(f"{Path(path).name}: {len(seconds)} hit times, {seconds[-1]:.1f} s; left {hand_hits[0]}, right {hand_hits[1]} hits")
        for line in problems(path, names) or ["nothing drummers would not play"]:
            print("  " + line)
