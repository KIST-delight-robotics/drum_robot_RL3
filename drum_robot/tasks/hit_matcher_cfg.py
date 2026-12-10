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

    def __post_init__(self):
        value = self.timing_tolerance_s
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"HitMatcherCfg.timing_tolerance_s = {value!r}: expected a time of at least 0")
