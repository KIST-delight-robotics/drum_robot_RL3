"""Where the two hands may be at once, or one right after the other: the table below, read as
row (the drum of the left hand) and column (the drum of the right hand), the drums from left
to right as they stand in the kit.

    O    allowed: the left hand left of the right, or on the same drum, or close enough
         (snare and high tom, mid and floor tom, under 10 cm apart from left to right)
    X    not allowed: the arms would cross
    O*   allowed although the arms cross: the right hand over the left, which plays the
         snare (on the hi-hat, on the left crash). The right hand makes and ends the
         crossing; the left does not move while crossed, nor into or out of it, as it would
         pass under the right arm.

The question is how a drummer plays, not what an arm could reach. TWO_HAND_RULE lists the allowed
pairs (left drum, right drum), CROSSED those of O*; LEFT_TO_RIGHT the drums in the order of
the table.
"""

from score.base.instrument import DRUMS

TABLE = """
    L \\ R     hihat  crash_l  snare  high  mid  floor  ride  crash_r
    hihat       O      O        O     O     O     O     O      O
    crash_l     X      O        O     O     O     O     O      O
    snare       O*     O*       O     O     O     O     O      O
    high        X      X        O     O     O     O     O      O
    mid         X      X        X     X     O     O     O      O
    floor       X      X        X     X     O     O     O      O
    ride        X      X        X     X     X     X     O      O
    crash_r     X      X        X     X     X     X     X      O
"""


def _read(table: str, marks: tuple = ("O", "O*")) -> tuple[tuple[str, str], ...]:
    rows = [line.split() for line in table.strip().splitlines()]
    header, body = rows[0][3:], rows[1:]  # past "L \ R"
    if sorted(header) != sorted(DRUMS) or [row[0] for row in body] != header:
        raise ValueError(f"two_hand: the rows and the columns have to be the drums {DRUMS}, each once, in the same order")
    pairs = []
    for row in body:
        if len(row) != len(header) + 1:
            raise ValueError(f"two_hand: row {row[0]}: expected {len(header)} marks")
        for right, mark in zip(header, row[1:]):
            if mark not in ("O", "O*", "X"):
                raise ValueError(f"two_hand: left {row[0]}, right {right}: mark {mark!r}; expected O, O* or X")
            if mark in marks:
                pairs.append((row[0], right))
    return tuple(pairs)


TWO_HAND_RULE = _read(TABLE)
CROSSED = _read(TABLE, ("O*",))
LEFT_TO_RIGHT = tuple(TABLE.split("\n")[1].split()[3:])
