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

    # Per event. A stick left to bounce hits again, which is a wrong hit: a policy that has
    # not learned to lift it gets one or two per correct hit. First -0.25 and -1.0; made
    # stronger on 2026-12-11, before any training with the hands in the score, against
    # hitting again and again and against not hitting at all. With two bounces a correct
    # hit of 1.0 to 2.0 now loses 1.0: watch wrong_hits against correct_hits.
    wrong: float = -0.50
    missed: float = -2.0

    # For each hand whose tip is ready over the drum of its next open hit, per second:
    #   0.5 * proximity * Qs * Qt        both hands ready: `proximity` per second
    # Ready is anywhere in a cylinder over the playing surface, along its normal: from
    # ready_height_min to ready_height_max above it, within ready_radius_ratio of the
    # playing radius from its axis. No pose is asked for; inside, Qs = 1 everywhere.
    #   Qs = 1 / (1 + (eh / ready_sigma_height)^2 + (er / ready_sigma_radius)^2)
    #        eh, er: how far the tip is outside the cylinder in height and in radius.
    #        Long tails: at the start pose, 0.4 m above the cylinder, Qs is still 0.03 and
    #        grows on the way (a Gaussian would give 4e-7 there).
    #   Qt = smoothstep((time to the hit - ready_time_free) / (ready_time_full - ready_time_free))
    #        1 from ready_time_full before the hit on, 0 from ready_time_free before it:
    #        leaving the cylinder to strike costs nothing. Staying long before a hit is
    #        paid in full, so that a hand can go to its next drum while the other plays.
    # 2.0 per second: the training with 0.5 never hit, the one with 2.0 did (2026-12-10).
    proximity: float = 2.0
    ready_height_min: float = 0.05  # [m]
    ready_height_max: float = 0.20  # [m]
    ready_radius_ratio: float = 0.75
    ready_sigma_height: float = 0.08  # [m]
    ready_sigma_radius: float = 0.10  # [m]
    ready_time_full: float = 0.20  # [s]
    ready_time_free: float = 0.05  # [s]

    # Per second that a stick rests on the drums (its tip or body on them for longer than
    # REST_TIME of the hit detector), each stick counted by itself.
    resting: float = -1.0
    # Times the squared change of the action from the last policy step, summed over the joints.
    action_rate: float = -0.01

    # Not a reward: a correct hit this close to its target is a full success.
    success_timing_s: float = 0.02
    success_speed: float = 0.3  # [m/s]

    # For the waist joint not at the angle of its mode, per second:
    #   waist * min(1, max(0, |angle - angle of the mode| - waist_angle_allow) / waist_angle_scale)^2
    # Three modes with a fixed angle each (reward.py: waist_modes), to give the arms room:
    # 0 towards the snare, 1 and 2 turned to the right. A hand's next open hit asks for the
    # mode of its drum; the earlier of the two hands' hits decides, the larger mode if they
    # are at the same time, mode 0 with nothing left to play. Nothing within
    # waist_angle_allow, the whole from waist_angle_allow + waist_angle_scale on.
    # -2.0, 3 deg, 15 deg since 2026-12-15 (before: -0.30, 15 deg, 45 deg towards the drums,
    # which the policy did not follow); modes 1 and 2 are 9 deg apart.
    waist: float = -2.0
    waist_angle_allow: float = math.radians(3.0)  # [rad]
    waist_angle_scale: float = math.radians(15.0)  # [rad]
    # For turning the waist, per second: waist_motion * (speed of the waist joint [rad/s])^2,
    # at any time, also while it turns to another mode. `waist` asks for the angle, this for
    # a quiet waist.
    waist_motion: float = -0.2

    # For a correct hit whose speed the wrist made, on top of `hit`:
    #   stroke_quality * (Qratio + Qwrist) / 2 * Qv
    #   The speed of the tip towards the surface before the hit is v = v_wrist + v_other:
    #   what the wrist joint turning adds, and what the rest of the arm does.
    #   Qratio = max(0, v_wrist) / (|v_wrist| + |v_other|)   share of the wrist
    #   Qwrist = min(1, max(0, v_wrist) / target speed)      and enough of it
    #   Qv     as in `hit`: the speed is the one asked for
    # A stick pushed down along its length, or swung from the elbow with the wrist held,
    # has v_wrist = 0 and gets nothing. The angle of the stick to the surface is recorded
    # and not rewarded.
    # The mean of the two and not their product, and 0.5 and not 0.3 (2026-12-11, before
    # any training with it): as a product a stroke with a little wrist earned next to
    # nothing, while pushing the stick down still earns all of `hit`. Not tuned.
    stroke_quality: float = 0.50

    # For joints near the end of their range, per second and joint:
    #   joint_limit * (max(0, |p| - joint_limit_ratio) / (1 - joint_limit_ratio))^2
    # p: the joint position, -1 at its lower limit and +1 at its upper one. Nothing within
    # joint_limit_ratio of the range from its middle, the whole at the limit. The limits
    # themselves and the range of the action stay as they are.
    joint_limit: float = -0.50
    joint_limit_ratio: float = 0.95

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"RewardCfg.{name} = {value!r}: expected a number")
        for name in ("timing_sigma_s", "speed_scale", "ready_sigma_height", "ready_sigma_radius", "ready_radius_ratio",
                     "waist_angle_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"RewardCfg.{name} = {getattr(self, name)!r}: expected a value above 0")
        for name in ("min_speed", "ready_height_min", "ready_time_free", "success_timing_s", "success_speed",
                     "waist_angle_allow"):
            if getattr(self, name) < 0:
                raise ValueError(f"RewardCfg.{name} = {getattr(self, name)!r}: expected a value of at least 0")
        if self.ready_height_max < self.ready_height_min or self.ready_time_full <= self.ready_time_free:
            raise ValueError("RewardCfg: ready_height_max has to be at least ready_height_min, ready_time_full above ready_time_free")
        if not 0 <= self.joint_limit_ratio < 1:
            raise ValueError("RewardCfg.joint_limit_ratio has to be at least 0 and below 1")
        if self.max_speed <= self.min_speed:
            raise ValueError("RewardCfg.max_speed has to be above min_speed")
