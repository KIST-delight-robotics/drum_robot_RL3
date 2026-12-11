"""Settings of the reward. A plain dataclass, so that the reward and its tests do not need
the simulator. First settings for the first training, not tuned ones."""

import math
from dataclasses import dataclass


@dataclass
class RewardCfg:
    # What an intensity of the score means: the speed of the tip towards the surface just
    # before the hit, min_speed at intensity 0 and max_speed at 1, linear between [m/s].
    # min_speed is the lowest speed that counts as a hit (HitMatcherCfg.min_hit_speed).
    # max_speed is a chosen goal that assumes a stroke of the whole arm, NOT a measured
    # limit: the wrist alone reached 2.5 to 2.65 m/s (scripts/checks/measure_hits.py). A target
    # above what the robot can do makes the policy hit as fast as it can.
    min_speed: float = 0.5
    max_speed: float = 5.0

    # A correct hit earns  hit + timing * Qt + speed * Qv,  2.0 at most:
    #   Qt = exp(-0.5 * (timing error / timing_sigma_s)^2)
    #   Qv = 1 / (1 + (speed error / speed_scale)^2)   long tails: a hit far from the
    #        target speed still gains from getting closer
    hit: float = 1.0
    timing: float = 0.5
    timing_sigma_s: float = 0.02
    speed: float = 0.5
    speed_scale: float = 0.5  # [m/s]

    # Per event. A stick left to bounce hits again, which is a wrong hit; a policy that has
    # not learned to lift it gets one or two per correct hit, so this starts small.
    wrong: float = -0.25
    missed: float = -1.0

    # For a tip near the drum of the next pending target, per second:
    #   proximity / (1 + d^2 / proximity_scale^2),
    #   d^2 = (distance from the drum centre along the surface)^2
    #         + proximity_normal_weight * (height over the surface)^2
    # The height counts little, so that lifting the stick over the drum costs almost
    # nothing; 0 leaves it out.
    proximity: float = 0.5
    proximity_scale: float = 0.3  # [m]
    proximity_normal_weight: float = 0.1

    # Per second that a stick rests on the drums (its tip or body on them for longer than
    # REST_TIME of the hit detector), each stick counted by itself.
    resting: float = -1.0
    # Times the squared change of the action from the last policy step, summed over the joints.
    action_rate: float = -0.01

    # Not a reward: a correct hit this close to its target is a full success.
    success_timing_s: float = 0.02
    success_speed: float = 0.3  # [m/s]

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"RewardCfg.{name} = {value!r}: expected a number")
        for name in ("timing_sigma_s", "speed_scale", "proximity_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"RewardCfg.{name} = {getattr(self, name)!r}: expected a value above 0")
        for name in ("min_speed", "proximity_normal_weight", "success_timing_s", "success_speed"):
            if getattr(self, name) < 0:
                raise ValueError(f"RewardCfg.{name} = {getattr(self, name)!r}: expected a value of at least 0")
        if self.max_speed <= self.min_speed:
            raise ValueError("RewardCfg.max_speed has to be above min_speed")
