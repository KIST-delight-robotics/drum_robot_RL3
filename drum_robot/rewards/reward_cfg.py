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

    # For each hand, over the drum of its next open hit, per second:
    #   0.5 * proximity * (wr * Qs + ws * Qc)    both hands: `proximity` per second
    # By the time t to the hit (smoothstep S between the times given):
    #   more than ready_time_full       ready, all of it
    #   ready_time_full .. ready_time_free   ready fades out
    #   ready_time_free .. strike_time_start nothing: room for the backswing
    #   strike_time_start .. strike_time_full  over the centre, fading in
    #   strike_time_full .. strike_time_end    over the centre, all of it
    #   strike_time_end .. strike_time_free    fading out; nothing after
    # The gap is there because a stick cocked up by the wrist pulls its tip back towards the
    # robot (5 cm at 40 deg, 18 cm at 70 deg, for a stroke ending 19 deg down), out of the
    # centre zone: with the centre asked for from 200 ms on, only a stroke of the arm with a
    # flat stick was free (2026-12-15). At 50 ms the trained policy's stick already pointed down.
    # Ready (Qs, wr):
    # Ready is anywhere in a cylinder over the playing surface, along its normal: from
    # ready_height_min to ready_height_max above it, within ready_radius_ratio of the
    # playing radius from its axis. No pose is asked for; inside, Qs = 1 everywhere.
    #   Qs = 1 / (1 + (eh / ready_sigma_height)^2 + (er / ready_sigma_radius)^2)
    #        eh, er: how far the tip is outside the cylinder in height and in radius.
    #        Long tails: at the start pose, 0.4 m above the cylinder, Qs is still 0.03 and
    #        grows on the way (a Gaussian would give 4e-7 there).
    #   wr = S((t - ready_time_free) / (ready_time_full - ready_time_free))
    #        Staying long before a hit is paid in full, so that a hand can go to its next
    #        drum while the other plays.
    # Before the strike (Qc, ws): over the centre, at any height.
    #   Qc = 1 / (1 + (ec / strike_sigma_radius)^2)
    #        ec: how far the tip is outside strike_radius_ratio of the playing radius.
    #   ws = S((strike_time_start - t) / (strike_time_start - strike_time_full))
    #        * S((t - strike_time_free) / (strike_time_end - strike_time_free))
    #        nothing from strike_time_free before the hit on: the hit itself is paid by `hit`.
    # No height, no angle of the stick and no path is asked for on the way down: the trained
    # policy came in from the side (0.97 of the radius out 0.1 s before the hit, as fast
    # along the surface as towards it at the hit, 2026-12-15); this draws it over the centre.
    # 2.0 per second: the training with 0.5 never hit, the one with 2.0 did (2026-12-10).
    proximity: float = 2.0
    ready_height_min: float = 0.05  # [m]
    ready_height_max: float = 0.20  # [m]
    ready_radius_ratio: float = 0.75
    ready_sigma_height: float = 0.08  # [m]
    ready_sigma_radius: float = 0.10  # [m]
    ready_time_full: float = 0.20  # [s]
    ready_time_free: float = 0.12  # [s]
    strike_radius_ratio: float = 0.30
    strike_sigma_radius: float = 0.03  # [m]
    strike_time_start: float = 0.06  # [s]
    strike_time_full: float = 0.04  # [s]
    strike_time_end: float = 0.03  # [s]
    strike_time_free: float = 0.01  # [s]
    # A cymbal is struck at its edge, from the side (the wrists may not bend the stick down,
    # robot_cfg.JOINT_LIMITS_DEG: from above the hi-hat, the ride and the left crash are out of
    # reach). Its point is the near edge, towards the robot (Reward's cymbal_side); ready is
    # within cymbal_ready_radius of a point cymbal_ready_out further out, before the strike
    # within cymbal_strike_radius of the edge, with the sigmas of the pads. ESTIMATES.
    cymbal_ready_out: float = 0.10  # [m]
    cymbal_ready_radius: float = 0.08  # [m]
    cymbal_strike_radius: float = 0.03  # [m]

    # For each hand with nothing in its window, over its half of the snare, per second:
    #   0.5 * idle_pose * Q        both hands: `idle_pose` per second
    # The window is empty before the score shows its hits (ScoreCfg.reveal_s) and once the
    # hand has nothing left to play; the waist is then asked for mode 0 too. Between the
    # hits of a score a hand does not go back to the snare, however long the wait.
    # The zone of each hand: a cylinder along the head's normal, idle_height_min to
    # idle_height_max above the head, of idle_radius_ratio of the head radius, its axis
    # idle_offset_ratio of the head radius to that hand's side of the line from the waist
    # to the centre (rewards/idle.py). The zones are 0.2 of the radius (3 cm) apart at
    # their nearest, 1.5 cm between the sticks: with each tip on its own side they do not cross. Long tails as in
    # proximity: Q = 1 / (1 + (eh / idle_sigma_height)^2 + (er / idle_sigma_radius)^2).
    # Half of proximity: waiting comes after playing. Every hand reaches the middle of its
    # zone at every waist mode, at 8, 14 and 20 cm (least margin to a joint limit 0.05 of
    # its range, mode 2; 2026-12-15).
    idle_pose: float = 1.0
    idle_offset_ratio: float = 0.4
    idle_radius_ratio: float = 0.3
    idle_height_min: float = 0.08  # [m]
    idle_height_max: float = 0.20  # [m]
    idle_sigma_height: float = 0.08  # [m]
    idle_sigma_radius: float = 0.05  # [m]
    # While the left hand's next hit is on the mid or the floor tom (idle.OUTER_DRUMS), the
    # right hand waits over the floor tom instead (idle.outer_centre), out of the left arm's
    # way: the zone of the snare's, its centre idle_outer_offset_ratio of the floor tom's
    # radius from its centre, on the far side from the snare (0.4: 1.5 to 10.7 cm from its
    # centre; with the left hand on the floor tom both sticks are then over it, the right
    # 8 to 20 cm up: to be watched in play, 0.8 moves it over the far rim). The left hand
    # always waits over the snare: when the right one plays the hi-hat it crosses over it.
    # User, 2026-12-16; reach checked that day.
    idle_outer_offset_ratio: float = 0.4

    # Per second that a stick rests on the drums (its tip or body on them for longer than
    # REST_TIME of the hit detector), each stick counted by itself.
    resting: float = -1.0
    # Times the squared change of the action from the last policy step, summed over the joints.
    action_rate: float = -0.01
    # Per joule of mechanical work of the joints of the action, |torque * joint velocity|
    # added up over the physics steps (state/joint_work.py: an estimate of the torque, and
    # the work of moving, not the power the motors draw). The trained policy spent 64 W,
    # 35 J per hit, 77 % of it with no hit within 0.3 s (2026-12-15): -0.32 per second at
    # this weight, 9 % of what its hits earn. The stroke itself costs about 0.03, a hit pays 2.
    energy: float = -0.005

    # For the two sticks close to each other, per second:
    #   stick_collision * clip((stick_distance - gap) / stick_distance, 0, 1)^2
    # gap: between the surfaces of the sticks, capsules of 7.5 mm radius (stick_state.py),
    # at every physics step. Nothing beyond stick_distance, the whole when they touch.
    # 1 cm: to keep them from striking each other, not to keep the hands apart; they do
    # collide in the simulation.
    stick_collision: float = -5.0
    stick_distance: float = 0.01  # [m]
    # Per bad contact that begins: the body of a stick on a pad's rim or shell or a cymbal's
    # bow (hit_detector.BODY_BAD_ZONES; not on a cymbal's edge or the ride's bell, struck with
    # the shoulder of the stick), or its tip on a zone that is not played (a pad's rim, shell).
    # Not a hit, so never a wrong hit as well; as much as one. Before 2026-12-15 every body
    # contact counted: 80 % of those of the trained policy were on the edges of the cymbals.
    bad_contact: float = -0.50

    # Not a reward: a correct hit this close to its target is a full success.
    success_timing_s: float = 0.02
    success_speed: float = 0.3  # [m/s]

    # For the waist joint not at the angle of its mode, per second:
    #   waist * min(1, max(0, |angle - angle of the mode| - waist_angle_allow) / waist_angle_scale)^2
    # Three modes with a fixed angle each (waist.py: waist_modes), to give the arms room:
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

    # For a correct hit that the wrist and the elbow took part in, on top of `hit`:
    #   stroke_quality * (Qwrist + Qelbow) / 2 * Qv
    #   The speed of the tip towards the surface before the hit is v = v_wrist + v_elbow + v_rest:
    #   what the wrist joint turning adds, what the elbow joint turning adds (each its joint
    #   velocity x the lever to the tip, stick_state), and what the shoulders and the waist do.
    #   share_j = max(0, v_j) / (|v_wrist| + |v_elbow| + |v_rest|)
    #   Qwrist  = min(1, share_wrist / stroke_wrist_share)
    #   Qelbow  = min(1, share_elbow / stroke_elbow_share)
    #   Qv      as in `hit`: the speed is the one asked for
    # Full when the wrist and the elbow each make at least their share; how the rest is shared
    # is the policy's. A stick pushed down by the shoulders gets nothing; one swung from the
    # elbow with the wrist held, half. The angle of the stick is recorded and not rewarded.
    # 2026-12-16: the wrists may no longer bend the stick down (robot_cfg.JOINT_LIMITS_DEG);
    # after it the policy's wrist made 0.33 of the speed (0.62 before) and wrist + elbow
    # replaced the wrist alone at 0.5 (since 2026-12-15). 0.3 and 0.3 are choices, not measured.
    stroke_quality: float = 0.50
    stroke_wrist_share: float = 0.3
    stroke_elbow_share: float = 0.3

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
        for name in ("cymbal_ready_out", "cymbal_ready_radius", "cymbal_strike_radius"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"RewardCfg.{name} has to be at least 0")
        for name in ("timing_sigma_s", "speed_scale", "ready_sigma_height", "ready_sigma_radius", "ready_radius_ratio",
                     "strike_radius_ratio", "strike_sigma_radius", "stroke_wrist_share", "stroke_elbow_share", "stick_distance",
                     "idle_radius_ratio", "idle_sigma_height", "idle_sigma_radius",
                     "waist_angle_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"RewardCfg.{name} = {getattr(self, name)!r}: expected a value above 0")
        for name in ("min_speed", "idle_height_min", "idle_offset_ratio", "idle_outer_offset_ratio", "ready_height_min", "ready_time_free",
                     "success_timing_s", "success_speed",
                     "waist_angle_allow"):
            if getattr(self, name) < 0:
                raise ValueError(f"RewardCfg.{name} = {getattr(self, name)!r}: expected a value of at least 0")
        if self.ready_height_max < self.ready_height_min or self.ready_time_full <= self.ready_time_free:
            raise ValueError("RewardCfg: ready_height_max has to be at least ready_height_min, ready_time_full above ready_time_free")
        if self.idle_height_max < self.idle_height_min or self.idle_offset_ratio < self.idle_radius_ratio:
            raise ValueError("RewardCfg: idle_height_max has to be at least idle_height_min, and idle_offset_ratio at "
                             "least idle_radius_ratio, so that the idle zones of the two hands do not overlap")
        if not 0 <= self.strike_time_free < self.strike_time_end <= self.strike_time_full < self.strike_time_start <= self.ready_time_free:
            raise ValueError("RewardCfg: expected 0 <= strike_time_free < strike_time_end <= strike_time_full "
                             "< strike_time_start <= ready_time_free")
        if not 0 <= self.joint_limit_ratio < 1:
            raise ValueError("RewardCfg.joint_limit_ratio has to be at least 0 and below 1")
        if self.max_speed <= self.min_speed:
            raise ValueError("RewardCfg.max_speed has to be above min_speed")
