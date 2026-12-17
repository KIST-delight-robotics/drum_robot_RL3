"""Where each hand should be, by its phase: idle -> approach -> stroke (phase.py); the stroke is backswing, downstroke, strike.

    common.py      where each tip is from its hand's next hit (Aim) and the stroke window
                   (StrokeWindow), shared, no reward
    idle.py        Q_idle: over the snare while there is nothing to play soon
    approach.py    progress towards a sphere over the next drum
    strike.py      Q_strike: heading for the valid contact region of the next hit
    backswing.py   progress of the highest point towards a height range set by the intensity
    downstroke.py  once per hit on a pad: the contact speed against the peak speed on the way down
    phase.py       the schedule: when each counts, summed into one term, r_phase

Each module has its settings, gathered in PhaseCfg below and held by RewardCfg.phase; the
weights (r_idle, r_approach, r_strike, r_backswing, r_downstroke) are RewardCfg's. Changed in
the code, not from the command line.
"""

from dataclasses import dataclass, field

from drum_robot.rewards.shaping.phase.approach import ApproachCfg
from drum_robot.rewards.shaping.phase.backswing import BackswingCfg
from drum_robot.rewards.shaping.phase.downstroke import DownstrokeCfg
from drum_robot.rewards.shaping.phase.idle import IdleCfg
from drum_robot.rewards.shaping.phase.phase import ScheduleCfg
from drum_robot.rewards.shaping.phase.strike import StrikeCfg


@dataclass
class PhaseCfg:
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    idle: IdleCfg = field(default_factory=IdleCfg)
    approach: ApproachCfg = field(default_factory=ApproachCfg)
    strike: StrikeCfg = field(default_factory=StrikeCfg)
    backswing: BackswingCfg = field(default_factory=BackswingCfg)
    downstroke: DownstrokeCfg = field(default_factory=DownstrokeCfg)
    # Intensity bins of the backswing and downstroke metrics: lower edges after the first bin.
    metric_bins: tuple[float, ...] = (0.5, 0.625, 0.75, 0.875)

    def __post_init__(self):
        if list(self.metric_bins) != sorted(self.metric_bins) or not all(0 < b < 1 for b in self.metric_bins):
            raise ValueError("PhaseCfg: metric_bins have to ascend, between 0 and 1")
        if self.strike.aim_start > self.schedule.stroke_time:
            raise ValueError("PhaseCfg: strike.aim_start has to be at most schedule.stroke_time")
