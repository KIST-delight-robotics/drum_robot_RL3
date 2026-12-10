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
    # every drum: measured on the snare (scripts/measure_hits.py), a stick that arrives at
    # 0.42 m/s or slower stays on the head, one at 0.55 m/s or faster bounces off. Not
    # measured for the cymbals.
    min_hit_speed: float = 0.5

    def __post_init__(self):
        for name in ("timing_tolerance_s", "min_hit_speed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"HitMatcherCfg.{name} = {value!r}: expected a number of at least 0")
