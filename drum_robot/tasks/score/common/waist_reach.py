"""Which waist modes let each hand play each drum, and the mode each prefers.

The modes (rewards/waist.py: waist_modes): 0 faces the snare (+19.1 deg), 1 halfway to the
floor tom (-8.2 deg), 2 halfway to the right crash (-17.4 deg). A hand plays a drum in a mode
if, with the waist there, its stick tip reaches 5 cm above the drum centre at 20 deg with at
least 0.05 of each joint's range left (docs, 2026-12-15; still, not a stroke):

    left   snare 0.17 0.19 0.15   floor  -  0.07 0.11   mid  -    0.02 0.23
           high  0.17 0.33 0.35   crash_l 0.16 0.33 0.24
    right  snare 0.17 0.05 0.01   floor 0.10 0.23 0.25   mid 0.29 0.32 0.26
           high  0.32 0.16  -     hihat 0.12  -    -     ride 0.22 0.32 0.20   crash_r 0.13 0.23 0.28

The score keeps two hits in a row by different hands to drums that one mode serves
(ScoreCfg.natural, natural.py), and the waist reward keeps its mode while it serves both hands.
"""

WAIST_REACH = {
    "left": {"snare": (0, 1, 2), "high": (0, 1, 2), "crash_l": (0, 1, 2), "floor": (1, 2), "mid": (2,)},
    "right": {"snare": (0, 1), "high": (0, 1), "hihat": (0,), "floor": (0, 1, 2), "mid": (0, 1, 2), "ride": (0, 1, 2),
              "crash_r": (0, 1, 2)},
}
# The mode a hand turns the waist to for a drum when it has to choose; 0 if not listed.
# Left mid tom: played across the trunk; left floor tom: not reached in mode 0.
PREFERRED_MODE = {("right", "floor"): 1, ("right", "ride"): 1, ("left", "floor"): 1, ("right", "crash_r"): 2, ("left", "mid"): 2}


def reachable_pair(left: str, right: str) -> bool:
    """Whether one waist mode serves the left hand on `left` and the right on `right`."""
    return bool(set(WAIST_REACH["left"].get(left, ())) & set(WAIST_REACH["right"].get(right, ())))
