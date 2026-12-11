"""Settings of the hit matcher. A plain dataclass, so that the matcher and its tests do not
need the simulator."""

import math
from dataclasses import dataclass


@dataclass
class HitMatcherCfg:
    # A hit counts for a target if it lands within this time of it, both ends included [s].
    # First setting for experiments. The shortest interval of the score has to stay longer
    # than twice this, or the windows of two targets overlap.
    timing_tolerance_s: float = 0.05

    # A hit counts only if the tip came down on the surface at least this fast [m/s]
    # (speed along the drum normal, one physics step before the contact). PROVISIONAL, for
    # every drum: measured on the snare (scripts/checks/measure_hits.py), a stick that arrives at
    # 0.42 m/s or slower stays on the head, one at 0.55 m/s or faster bounces off. Not
    # measured for the cymbals.
    min_hit_speed: float = 0.5

    # A hit on the drum of a target that comes this long before the target's time, and
    # before its tolerance, ends the target as missed: one try per target [s]. Without it a
    # stick that keeps tapping a drum hits every target sooner or later, at the price of
    # the wrong hits only. Half the shortest interval of the scores (0.3 s), so that a wrong
    # hit ends the nearest target only. At timing_tolerance_s or below the rule is off.
    early_fail_s: float = 0.15

    def __post_init__(self):
        for name in ("timing_tolerance_s", "min_hit_speed", "early_fail_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"HitMatcherCfg.{name} = {value!r}: expected a number of at least 0")
