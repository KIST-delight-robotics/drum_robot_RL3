"""Rules of the robot that the scores follow.

Either hand plays every drum of score.base.DRUMS, assumed: the left reaches the hi-hat
(measured: with the waist at +0.6 to +1.3 rad), the ride and the right crash, and the right the
left crash, with the waist turned; not all of it measured.

    WAIST_REACH    the waist modes in which each hand plays each drum (below)

Waist modes:
Which waist modes let each hand play each drum, and the mode each prefers.

The modes (rewards/waist.py: waist_modes): 0 faces the snare (+19.1 deg), 1 halfway to the
floor tom (-8.2 deg), 2 halfway to the right crash (-17.4 deg). A hand plays a drum in a mode
if, with the waist there, its stick tip reaches it with at least 0.05 of each joint's range
left, the wrists kept from bending the stick down (robot_cfg.JOINT_LIMITS_DEG): a pad's centre
from above with the stick at 10 to 60 deg to the head, a cymbal's near edge from the side
with the stick within 30 deg of its plane (docs, 2026-12-16; static, still not a stroke):

    left   snare 0.17 0.26 0.24   floor  -  0.04 0.11   mid  -    -   0.00
           high   -   0.08 0.08   crash_l 0.13 0.38 0.31
    right  snare 0.17 0.05 0.01   floor 0.14 0.24 0.20   mid 0.17 0.22  -
           high  0.07  -    -     hihat 0.08  -    -     ride 0.26 0.38 0.28   crash_r 0.12 0.19 0.24

The left mid tom is kept, in mode 2, though at the end of a joint's range (0.00): the songs
play it. The two hands share a mode on the snare (0, 1) and the floor tom (2), not on the
high and mid toms.
The waist reward keeps its mode while it serves both hands.
"""


WAIST_REACH = {
    "left": {"snare": (0, 1, 2), "floor": (2,), "mid": (2,), "high": (1, 2), "crash_l": (0, 1, 2)},
    "right": {"snare": (0, 1), "floor": (0, 1, 2), "mid": (0, 1), "high": (0,), "hihat": (0,), "ride": (0, 1, 2),
              "crash_r": (0, 1, 2)},
}
# The mode a hand turns the waist to for a drum when it has to choose; 0 if not listed.
PREFERRED_MODE = {("right", "floor"): 1, ("right", "ride"): 1, ("left", "floor"): 2, ("left", "high"): 1,
                  ("right", "crash_r"): 2, ("right", "mid"): 1, ("left", "mid"): 2}

