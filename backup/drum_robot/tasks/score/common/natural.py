"""What drummers do not play, left out of generated scores with ScoreCfg.natural.

    pairs     a hit of one hand and the next of the other, or two at once, on drums that no
              waist mode serves together (waist_reach.py), or with the arms crossed the wrong
              way: the left on a drum to the right of the right hand's. Crossed the usual way,
              the right on the hi-hat and the left on the snare or the high tom, is kept.
    speed     a hand playing twice within MIN_HAND_INTERVAL_S: a sixteenth at 120 BPM by one hand
    crashes   a hand playing a crash again within CRASH_INTERVAL_S: a crash is an accent
    moves     a hand that leaves a drum after fewer than QUICK_MOVE_HITS of its own hits goes to
              one within NEAR_M of it, not across the kit
"""

from drum_robot.tasks.score.common.waist_reach import reachable_pair

# (left, right) crossed the wrong way.
CROSSED = {("floor", "snare"), ("floor", "high"), ("floor", "hihat"), ("floor", "mid"),
           ("mid", "snare"), ("mid", "high"), ("mid", "hihat")}
MIN_HAND_INTERVAL_S = 0.13
CRASHES = ("crash_r", "crash_l")
CRASH_INTERVAL_S = 0.45
QUICK_MOVE_HITS = 4
# Between the drum centres [m]. Every drum has two or more drums of its own hand this near.
NEAR_M = 0.41


def pair_ok(left: str, right: str) -> bool:
    """Whether the left hand on `left` and the right on `right` may follow each other or play at once."""
    return reachable_pair(left, right) and (left, right) not in CROSSED
