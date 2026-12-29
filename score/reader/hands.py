"""Hands for a score that has none: each group of drums at one time to the left and right hand.

Greedy, in time order, each group by the lowest cost of its choices (one drum: either hand;
two: either way round). Both hands start over the snare, and a hand that has not played for
`free_after_s` is taken to be back over it: a resting hand gets out of the way.
    hard (cost `broken`, counted in the report)
        the two drums of the hands after it are a pair of TWO_HAND_RULE
        crossed (CROSSED) before or after it: the left hand stays on its drum
        a hand plays again no sooner than `min_gap_s`
    soft
        `move` per drum the hand passes in LEFT_TO_RIGHT
        `right_drums` played by the left: `left_cost`
        one drum: the hand that played last, `again`
More than two drums at one time: those of `keep` first, the rest left out.

`check` replays hands given by hand (score/reader/tsv.py) and reports where they break the hard
rules.
"""
from collections import Counter
from dataclasses import dataclass

from score.base import CROSSED, LEFT_TO_RIGHT, TWO_HAND_RULE

PAIRS, CROSS = set(TWO_HAND_RULE), set(CROSSED)
ORDER = {drum: i for i, drum in enumerate(LEFT_TO_RIGHT)}


@dataclass(frozen=True)
class HandsCfg:
    min_gap_s: float = 0.12
    free_after_s: float = 0.3
    move: float = 0.3
    right_drums: tuple[str, ...] = ("hihat", "ride", "crash_r")
    left_cost: float = 1.5
    again: float = 0.4
    broken: float = 1000.0
    keep: tuple[str, ...] = ("crash_r", "crash_l", "snare", "ride", "hihat", "high", "mid", "floor")


def broken_rules(drum: dict, last: dict, seconds: float, option: dict, cfg: HandsCfg) -> list[str]:
    """The hard rules `option` ({hand: drum} at `seconds`) breaks, from the hands at `drum` that last
    played at `last` [s]."""
    why = []
    new = {**drum, **option}
    if (new["L"], new["R"]) not in PAIRS:
        why.append("pair")
    if ((drum["L"], drum["R"]) in CROSS or (new["L"], new["R"]) in CROSS) and new["L"] != drum["L"]:
        why.append("crossed")
    for hand in option:
        if last[hand] is not None and seconds - last[hand] < cfg.min_gap_s:
            why.append("gap")
    return why


def _back_to_snare(drum: dict, last: dict, seconds: float, cfg: HandsCfg):
    for hand in drum:
        if last[hand] is None or seconds - last[hand] >= cfg.free_after_s:
            drum[hand] = "snare"


def check(groups, cfg: HandsCfg = HandsCfg()):
    """groups: (seconds, {hand: drum}) in time order, the hands given. Returns [(index of the
    group, broken rules)] for the groups that break one, and their count by kind."""
    drum = {"L": "snare", "R": "snare"}
    last = {"L": None, "R": None}
    found, broken = [], Counter()
    for k, (seconds, option) in enumerate(groups):
        _back_to_snare(drum, last, seconds, cfg)
        why = broken_rules(drum, last, seconds, option, cfg)
        if why:
            found.append((k, why))
            broken.update(why)
        for hand, target in option.items():
            drum[hand], last[hand] = target, seconds
    return found, dict(broken)


def assign(groups, cfg: HandsCfg = HandsCfg()):
    """groups: (position, seconds, {drum: intensity}) in time order. Returns the notes
    [(position, hand, drum, intensity)] and a report: notes per hand, broken rules by kind,
    "dropped" (Counter of drums left out)."""
    drum = {"L": "snare", "R": "snare"}
    last = {"L": None, "R": None}  # seconds of the hand's last note
    played, broken, dropped, per_hand = [], Counter(), Counter(), Counter()
    for position, seconds, drums in groups:
        _back_to_snare(drum, last, seconds, cfg)
        names = sorted(drums, key=cfg.keep.index)
        for extra in names[2:]:
            dropped[extra] += 1
        names = names[:2]
        if len(names) == 1:
            options = [{"L": names[0]}, {"R": names[0]}]
        else:
            options = [{"L": names[0], "R": names[1]}, {"L": names[1], "R": names[0]}]

        def cost(option):
            total, why = 0.0, broken_rules(drum, last, seconds, option, cfg)
            for hand, target in option.items():
                total += cfg.move * abs(ORDER[target] - ORDER[drum[hand]])
                if hand == "L" and target in cfg.right_drums:
                    total += cfg.left_cost
            if len(option) == 1:
                hand = next(iter(option))
                other = "R" if hand == "L" else "L"
                if last[hand] is not None and (last[other] is None or last[hand] > last[other]):
                    total += cfg.again
            return total + cfg.broken * len(why), why

        scored = [(cost(o), k, o) for k, o in enumerate(options)]
        (_, why), _, best = min(scored, key=lambda s: (s[0][0], s[1]))
        broken.update(why)
        for hand, target in best.items():
            played.append((position, hand, target, drums[target]))
            drum[hand], last[hand] = target, seconds
            per_hand[hand] += 1
    return played, {"notes": dict(per_hand), "broken": dict(broken), "dropped": dropped}
