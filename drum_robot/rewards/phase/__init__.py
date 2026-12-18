"""r_phase: where each hand should be, by its phase: idle -> approach -> stroke (backswing,
downstroke, strike). A shaping term (reward.SHAPING), scaled away with shaping_scale.

    idle.py        Q_idle: over the snare while there is nothing to play soon
    approach.py    progress towards a sphere over the next drum
    strike.py      Q_strike: heading for the valid contact region of the next hit
    backswing.py   progress of the highest point towards a height range set by the intensity
    downstroke.py  the downward speed reaching the target, as progress
    schedule.py    when each counts, and their sum r_phase (Schedule, ScheduleCfg)

Settings are changed in the code, not from the command line. What the phases share with the
other terms (Aim, StrokeWindow, check) is in rewards/common.py.
"""

from .schedule import SEGMENTS, STATS, TERMS, Schedule, ScheduleCfg

__all__ = ["SEGMENTS", "STATS", "TERMS", "Schedule", "ScheduleCfg"]
