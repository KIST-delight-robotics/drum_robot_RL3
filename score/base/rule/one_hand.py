"""Which instrument one hand may play right after another: the table below, read as row (from)
to column (to).

    O    allowed
    X    not allowed
    -    the same instrument (a repeat, always allowed)

ONE_HAND_RULE lists the allowed ordered pairs (from, to) of different instruments.
"""

from score.base.instrument import DRUMS

TABLE = """
            snare  floor  mid  high  hihat  ride  crash_r  crash_l
    snare     -      O     O     O     O      O      O        O
    floor     O      -     O     O     O      O      O        O
    mid       O      O     -     O     O      O      O        O
    high      O      O     O     -     O      O      O        O
    hihat     O      O     O     O     -      O      O        O
    ride      O      O     O     O     O      -      O        O
    crash_r   O      O     O     O     O      O      -        O
    crash_l   O      O     O     O     O      O      O        -
"""


def _read(table: str) -> tuple[tuple[str, str], ...]:
    rows = [line.split() for line in table.strip().splitlines()]
    header, body = rows[0], rows[1:]
    if tuple(header) != DRUMS or tuple(row[0] for row in body) != DRUMS:
        raise ValueError(f"one_hand: the rows and columns have to be {DRUMS}")
    moves = []
    for row in body:
        if len(row) != len(DRUMS) + 1:
            raise ValueError(f"one_hand: row {row[0]}: expected {len(DRUMS)} marks")
        for to, mark in zip(DRUMS, row[1:]):
            if (mark == "-") != (to == row[0]) or mark not in "OX-":
                raise ValueError(f"one_hand: {row[0]} to {to}: mark {mark!r}; expected - on the diagonal, O or X elsewhere")
            if mark == "O":
                moves.append((row[0], to))
    return tuple(moves)


ONE_HAND_RULE = _read(TABLE)
