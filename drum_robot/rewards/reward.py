"""Reward of one policy step, from what the hit matcher found and where the sticks are.

Call `compute` once per policy step, after the physics steps and `Score.future`, and before
any reset: it reads the score, the next hits `future` chose and the state of the matcher,
which a reset replaces.

`terms` holds the parts of the reward, already weighted, and `stats` what is counted for
the evaluation; both per environment and for the last policy step only.

    hit          correct hits, each worth more the closer it is in time and speed
    stroke_quality  correct hits whose speed the wrist made (RewardCfg)
    wrong        hits that answered no target
    missed       targets that went by
    proximity    each hand ready over the drum of its next open hit (RewardCfg)
    waist        the trunk not facing where the hands play next (RewardCfg)

Call `reset` for the environments that start a new episode.
    joint_limit  joints near the end of their range (RewardCfg)
    resting      a stick lying on the drums
    action_rate  change of the action
"""

import math

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score import Score

TERMS = ["hit", "stroke_quality", "wrong", "missed", "proximity", "waist", "waist_motion", "joint_limit", "resting", "action_rate"]
# Counted per policy step, (N,): numbers of events, and sums over the correct hits.
STATS = ["correct_hits", "wrong_hits", "missed_targets", "full_success", "timing_abs", "timing_signed", "speed_abs", "speed_signed",
         "timing_quality", "speed_quality", "left_hits", "right_hits", "resting_time",
         # Per hand: policy steps in which it is to be ready (a next hit at least
         # ready_time_full ahead: later it is to leave the cylinder and strike), those of them
         # inside the ready cylinder, and the sum of Qs * Qt over all steps. Both hands
         # together, over the steps in which they are to be ready: how far outside the cylinder [m].
         "ready_steps_left", "ready_steps_right", "ready_left", "ready_right", "proximity_left", "proximity_right",
         "ready_height_error", "ready_radius_error",
         # Sums over the policy steps: how far the waist joint is from the angle of its mode
         # [rad], its speed [rad/s], and the changes of the mode.
         "waist_error", "waist_speed", "waist_switches",
         # Sums over the correct hits: (Qratio + Qwrist) / 2 * Qv, Qratio, the speed towards the
         # surface that the wrist made and the rest of it [m/s], the angle of the stick to it [rad].
         "stroke_q", "stroke_ratio", "stroke_wrist_speed", "stroke_other_speed", "stroke_angle"]
# Per drum, (N, M): targets that were answered or missed, and those answered.
DRUM_STATS = ["drum_targets", "drum_correct"]
# Per joint of the action, (N, A): whether it is beyond joint_limit_ratio of its range.
JOINT_STATS = ["joint_near_limit"]
# Per waist mode, (N, 3): policy steps in it and the sum of the waist error in them [rad];
# targets whose own drum and hand ask for it that were answered or missed, and those answered.
MODE_STATS = ["mode_steps", "mode_error", "mode_targets", "mode_correct"]

# Waist modes other than 0, by (hand, drum). Left mid tom: played across the trunk; left
# floor tom: not reached in mode 0 (docs, 2026-12-15).
WAIST_MODE = {("right", "floor"): 1, ("right", "ride"): 1, ("left", "floor"): 1, ("right", "crash_r"): 2, ("left", "mid"): 2}


def waist_modes(drum_names: list[str], drum_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The angle of the waist joint for the modes 0, 1, 2, (3,) [rad], and the mode each
    hand's drum asks for, (2, M) long: left, right.

    drum_xy: (M, 2) the drums seen from above, from the waist axis, x to the robot's right
    and y to its front. Mode 0 faces the snare, mode 1 halfway to the floor tom, mode 2
    halfway to the right crash. The waist joint turns the trunk to the left for a positive
    angle (tests/test_env.py), so a drum on the right has a negative one.
    """
    to_right = {name: math.atan2(drum_xy[drum_names.index(name), 0].item(), drum_xy[drum_names.index(name), 1].item())
                for name in ("snare", "floor", "crash_r")}
    snare = to_right["snare"]
    angles = [snare, snare + 0.5 * (to_right["floor"] - snare), snare + 0.5 * (to_right["crash_r"] - snare)]
    if not angles[0] < angles[1] < angles[2]:
        raise ValueError(f"waist modes: the angles {angles} do not go from the snare to the right")
    table = torch.zeros(2, len(drum_names), dtype=torch.long, device=drum_xy.device)
    for (hand, drum), mode in WAIST_MODE.items():
        table[("left", "right").index(hand), drum_names.index(drum)] = mode
    return -torch.tensor(angles, device=drum_xy.device), table


class Reward:
    def __init__(self, cfg: RewardCfg, score: Score, matcher: HitMatcher, drum_pos: torch.Tensor,
                 drum_normal: torch.Tensor, drum_radius: torch.Tensor, waist_angles: torch.Tensor, waist_mode: torch.Tensor,
                 num_joints: int, physics_dt: float, policy_dt: float):
        """drum_pos: (N, M, 3) centre of every playing surface in the world frame.
        drum_normal: (M, 3). drum_radius: (M,) radius of the playing surface [m].
        waist_angles, waist_mode: `waist_modes`. num_joints: joints of the action."""
        self.cfg, self.score, self.matcher = cfg, score, matcher
        self.drum_pos, self.drum_normal, self.drum_radius = drum_pos, drum_normal, drum_radius
        self.physics_dt, self.policy_dt = physics_dt, policy_dt
        self.success_ticks = round(cfg.success_timing_s / physics_dt)
        num_envs, num_drums, device = drum_pos.shape[0], drum_pos.shape[1], drum_pos.device
        self._rows = torch.arange(num_envs, device=device)
        self.waist_angles, self.waist_mode = waist_angles, waist_mode
        # The mode of the last policy step (-1: none yet) and its angle for the waist joint.
        self.mode = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.waist_goal = waist_angles[0].repeat(num_envs)
        self.total = torch.zeros(num_envs, device=device)
        self.terms = {name: torch.zeros(num_envs, device=device) for name in TERMS}
        self.stats = {name: torch.zeros(num_envs, device=device) for name in STATS}
        self.stats.update({name: torch.zeros(num_envs, num_drums, device=device) for name in DRUM_STATS})
        self.stats.update({name: torch.zeros(num_envs, num_joints, device=device) for name in JOINT_STATS})
        self.stats.update({name: torch.zeros(num_envs, 3, device=device) for name in MODE_STATS})

    def reset(self, env_ids: torch.Tensor):
        """A new episode for the given environments: no waist mode yet, so the first is not a change."""
        self.mode[env_ids] = -1
        self.waist_goal[env_ids] = self.waist_angles[0]

    def compute(self, tip_pos: torch.Tensor, waist_joint_pos: torch.Tensor, waist_joint_vel: torch.Tensor,
                joint_pos: torch.Tensor, resting: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor) -> torch.Tensor:
        """Reward of the policy step that just ended, (N,).

        tip_pos: (N, 2, 3) tip centres in the world frame, now. waist_joint_pos,
        waist_joint_vel: (N,) [rad], [rad/s] of the waist joint, now. joint_pos: (N, A) the joints of the action, -1 at the
        lower limit and +1 at the upper one. resting: (D, N, 2) bool,
        whether each stick rested on the drums at each physics step of the policy step.
        actions, last_actions: (N, A) the action of this policy step and of the one before.
        """
        cfg, score, m = self.cfg, self.score, self.matcher
        num_envs = tip_pos.shape[0]
        terms, stats = self.terms, self.stats

        # Correct hits of this policy step: (N, S, 2) per target.
        hit = m.matched_now
        error_ticks = m.timing_error()  # after the target: positive
        error_s = error_ticks * self.physics_dt
        target_speed = cfg.min_speed + (cfg.max_speed - cfg.min_speed) * score.intensity
        speed_error = m.hit_speed - target_speed
        q_time = torch.exp(-0.5 * (error_s / cfg.timing_sigma_s) ** 2)
        q_speed = 1.0 / (1.0 + (speed_error / cfg.speed_scale) ** 2)
        terms["hit"] = ((cfg.hit + cfg.timing * q_time + cfg.speed * q_speed) * hit).sum(dim=(1, 2))
        # How the speed of each of them was made: by the wrist joint, by the rest of the arm.
        wrist_speed = m.hit_swing_speed
        other_speed = m.hit_speed - wrist_speed
        by_wrist = wrist_speed.clamp(min=0.0)
        q_ratio = by_wrist / (wrist_speed.abs() + other_speed.abs() + 1e-6)
        q_stroke = 0.5 * (q_ratio + (by_wrist / target_speed).clamp(max=1.0)) * q_speed
        terms["stroke_quality"] = cfg.stroke_quality * (q_stroke * hit).sum(dim=(1, 2))
        terms["wrong"] = cfg.wrong * m.wrong_count
        terms["missed"] = cfg.missed * m.missed_count

        # Proximity: each hand over the drum of its next open hit, as `Score.future` chose
        # it for the observation. All (N, 2) per hand.
        drum = score.next_drum[:, 0]
        has_hit = drum >= 0
        drum = drum.clamp(min=0)
        normal = self.drum_normal[drum]  # (N, 2, 3)
        offset = tip_pos - self.drum_pos[self._rows[:, None], drum]
        height = (offset * normal).sum(dim=-1)
        radial = (offset - height[..., None] * normal).norm(dim=-1)
        error_h = (cfg.ready_height_min - height).clamp(min=0.0) + (height - cfg.ready_height_max).clamp(min=0.0)
        error_r = (radial - cfg.ready_radius_ratio * self.drum_radius[drum]).clamp(min=0.0)
        q_space = 1.0 / (1.0 + (error_h / cfg.ready_sigma_height).square() + (error_r / cfg.ready_sigma_radius).square())
        u = ((score.time_to_hit[:, 0] - cfg.ready_time_free) / (cfg.ready_time_full - cfg.ready_time_free)).clamp(0.0, 1.0)
        q_ready = has_hit * q_space * u.square() * (3.0 - 2.0 * u)
        # Halved whether or not the other hand has a hit: a hand's reward does not depend on the other.
        terms["proximity"] = 0.5 * cfg.proximity * self.policy_dt * q_ready.sum(dim=1)

        # Waist: at the angle of the mode that the earlier of the two hands' next hits asks
        # for (the same hits as above); the larger mode if they are at the same time.
        time = score.time_to_hit[:, 0]  # (N, 2)
        earliest = torch.where(has_hit, time, torch.inf).min(dim=1, keepdim=True).values
        first = has_hit & (time <= earliest + 0.5 * self.physics_dt)
        asked = torch.stack([self.waist_mode[0][drum[:, 0]], self.waist_mode[1][drum[:, 1]]], dim=1)  # (N, 2)
        mode = (asked * first).max(dim=1).values
        switched = (mode != self.mode) & (self.mode >= 0)
        self.mode = mode
        self.waist_goal = self.waist_angles[mode]
        waist_error = (waist_joint_pos - self.waist_goal).abs()
        excess = ((waist_error - cfg.waist_angle_allow) / cfg.waist_angle_scale).clamp(0.0, 1.0)
        terms["waist"] = cfg.waist * self.policy_dt * excess.square()
        terms["waist_motion"] = cfg.waist_motion * self.policy_dt * waist_joint_vel.square()

        beyond = (joint_pos.abs() - cfg.joint_limit_ratio).clamp(min=0.0) / (1.0 - cfg.joint_limit_ratio)
        terms["joint_limit"] = cfg.joint_limit * self.policy_dt * beyond.square().sum(dim=1)

        resting_time = resting.sum(dim=(0, 2)) * self.physics_dt  # (N,) [s], both sticks added
        terms["resting"] = cfg.resting * resting_time
        terms["action_rate"] = cfg.action_rate * (actions - last_actions).square().sum(dim=1)

        self.total.zero_()
        for value in terms.values():
            self.total += value

        # For the evaluation.
        stats["correct_hits"], stats["wrong_hits"] = m.correct_count.float(), m.wrong_count.float()
        stats["missed_targets"] = m.missed_count.float()
        full = hit & (error_ticks.abs() <= self.success_ticks) & (speed_error.abs() <= cfg.success_speed)
        stats["full_success"] = full.sum(dim=(1, 2)).float()
        stats["timing_abs"] = (error_s.abs() * hit).sum(dim=(1, 2))  # [s]
        stats["timing_signed"] = (error_s * hit).sum(dim=(1, 2))  # positive: late
        stats["speed_abs"] = (speed_error.abs() * hit).sum(dim=(1, 2))  # [m/s]
        stats["speed_signed"] = (speed_error * hit).sum(dim=(1, 2))  # positive: too fast
        # The two parts of the hit reward by themselves, each 0 to 1 per correct hit.
        stats["timing_quality"] = (q_time * hit).sum(dim=(1, 2))
        stats["speed_quality"] = (q_speed * hit).sum(dim=(1, 2))
        stats["left_hits"] = (hit & (m.stick == 0)).sum(dim=(1, 2)).float()
        stats["right_hits"] = (hit & (m.stick == 1)).sum(dim=(1, 2)).float()
        stats["resting_time"] = resting_time
        to_be_ready = has_hit & (score.time_to_hit[:, 0] >= cfg.ready_time_full)
        inside = to_be_ready & (error_h == 0) & (error_r == 0)
        for hand, side in enumerate(("left", "right")):
            stats[f"ready_steps_{side}"] = to_be_ready[:, hand].float()
            stats[f"ready_{side}"] = inside[:, hand].float()
            stats[f"proximity_{side}"] = q_ready[:, hand]
        stats["ready_height_error"] = (error_h * to_be_ready).sum(dim=1)
        stats["ready_radius_error"] = (error_r * to_be_ready).sum(dim=1)
        stats["joint_near_limit"] = (beyond > 0).float()
        stats["waist_error"] = waist_error
        stats["waist_speed"] = waist_joint_vel.abs()
        stats["waist_switches"] = switched.float()
        in_mode = torch.nn.functional.one_hot(mode, 3).float()
        stats["mode_steps"] = in_mode
        stats["mode_error"] = in_mode * waist_error[:, None]
        for name, value in (("stroke_q", q_stroke), ("stroke_ratio", q_ratio), ("stroke_wrist_speed", wrist_speed),
                            ("stroke_other_speed", other_speed), ("stroke_angle", m.hit_angle)):
            stats[name] = (value * hit).sum(dim=(1, 2))
        drums = score.drum_ids.clamp(min=0).view(num_envs, -1)  # (N, T); empty slots are never hit or missed
        stats["drum_correct"] = torch.zeros_like(stats["drum_correct"]).scatter_add_(1, drums, hit.view(num_envs, -1).float())
        stats["drum_targets"] = torch.zeros_like(stats["drum_targets"]).scatter_add_(
            1, drums, (hit | m.missed_now).view(num_envs, -1).float())
        own = torch.stack([self.waist_mode[0][score.drum_ids[..., 0].clamp(min=0)],
                           self.waist_mode[1][score.drum_ids[..., 1].clamp(min=0)]], dim=-1).view(num_envs, -1)  # mode of each target
        stats["mode_correct"] = torch.zeros_like(stats["mode_correct"]).scatter_add_(1, own, hit.view(num_envs, -1).float())
        stats["mode_targets"] = torch.zeros_like(stats["mode_targets"]).scatter_add_(
            1, own, (hit | m.missed_now).view(num_envs, -1).float())
        return self.total
