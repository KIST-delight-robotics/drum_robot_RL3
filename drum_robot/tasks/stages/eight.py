"""Stage 8: both hands moving between drums, in turns, the right first. Two kinds:

fill   a fill from left to right: EVERY notes on each of FILL drums of score.base.LEFT_TO_RIGHT
       in turn, R sn, L sn, R hi, L hi, ... The right hand always plays a new drum first, so the
       arms do not cross. With 2 notes on each drum the fill takes 8 of the HITS events and the
       rest are rests: played twice, it would jump back from the right end with the arms crossed.
join   the hands on their own drums (as in stage 7), then one hand comes over to the other's
       drum and both play it (as in stage 2), EVERY notes each, back and forth:
       R hh, L sn, R hh, L sn, R sn, L sn, R sn, L sn, R hh, ...

Every moment has to keep the hands where score.base.TWO_HAND_RULE allows, every move of one hand
ONE_HAND_RULE, the left hand may not move while crossed (score.base.CROSSED), nor into or
out of it, and each hand plays only drums of its one.HAND_DRUMS. Its variations:
    fill  FILL drums in order of LEFT_TO_RIGHT x EVERY (4 or 2) x a tempo of one.TEMPI (13) x
          a note length of LENGTHS (3) x an intensity of one.INTENSITIES (6). Both hands play
          every drum of a fill, so only the drums both play are left: snare and the three toms,
          one fill, 468 sheets;
    join  a pair (left drum, right drum) of TWO_HAND_RULE but the same drum x the hand that
          moves (2) x EVERY (2) x 13 x 3 x 6, with the rules above: 29 (pair, hand), 13572 sheets.
14040 sheets in all. Sixteenths are kept: each hand plays every other note.
"""

import itertools

from drum_robot.tasks.stages import HITS, LENGTHS, METER, one, variations
from score.base import CROSSED, HANDS, LEFT_TO_RIGHT, ONE_HAND_RULE, TWO_HAND_RULE, Sheet
from score.generator import sequence

FILL = 4
EVERY = (4, 2)


def fill_events(drums: tuple, every: int) -> tuple:
    notes = FILL * every
    return tuple(("RL"[i % 2], drums[i // every]) for i in range(notes)) + (None,) * (HITS - notes)


def join_events(left: str, right: str, mover: str, every: int) -> tuple:
    apart = {"L": left, "R": right}
    together = dict(apart, **{mover: right if mover == "L" else left})
    return tuple(("RL"[i % 2], (apart, together)[(i // every) % 2]["RL"[i % 2]]) for i in range(HITS))


def allowed(events: tuple) -> bool:
    """Every moment keeps the hands where TWO_HAND_RULE allows, every move of one hand ONE_HAND_RULE;
    the left hand does not move while crossed, nor into or out of it (CROSSED); each hand plays
    only drums of its one.HAND_DRUMS."""
    two, one_hand, crossed = set(TWO_HAND_RULE), set(ONE_HAND_RULE), set(CROSSED)
    at = {"L": None, "R": None}
    for event in events:
        if event is None:
            continue
        hand, drum = event
        if drum not in one.HAND_DRUMS[hand]:
            return False
        moves = at[hand] is not None and at[hand] != drum
        if moves and (at[hand], drum) not in one_hand:
            return False
        if moves and hand == "L" and ((at["L"], at["R"]) in crossed or (drum, at["R"]) in crossed):
            return False
        at[hand] = drum
        if at["L"] is not None and at["R"] is not None and (at["L"], at["R"]) not in two:
            return False
    return True


def events(v: dict) -> tuple:
    if v["kind"] == "fill":
        return fill_events(v["drums"], v["every"])
    return join_events(*v["drums"], v["mover"], v["every"])


COMMON = {"every": EVERY, "tempo": one.TEMPI, "length": LENGTHS, "intensity": one.INTENSITIES}
FILLS = tuple(itertools.combinations(LEFT_TO_RIGHT, FILL))
PAIRS = tuple((left, right) for left, right in TWO_HAND_RULE if left != right and one.plays(left, right))
VARIATIONS = (variations({"kind": ("fill",), "drums": FILLS, **COMMON}, exclude=lambda v: not allowed(events(v)))
              + variations({"kind": ("join",), "drums": PAIRS, "mover": HANDS, **COMMON},
                           exclude=lambda v: not allowed(events(v))))
KIND = "fill_join"


def sheet(v: dict) -> Sheet:
    return sequence(v["tempo"], METER, v["length"], events(v), v["intensity"])


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
