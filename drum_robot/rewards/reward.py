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

TERMS = ["hit", "stroke_quality", "wrong", "missed", "proximity", "waist", "joint_limit", "resting", "action_rate"]
# Counted per policy step, (N,): numbers of events, and sums over the correct hits.
STATS = ["correct_hits", "wrong_hits", "missed_targets", "full_success", "timing_abs", "timing_signed", "speed_abs", "speed_signed",
         "timing_quality", "speed_quality", "left_hits", "right_hits", "resting_time",
         # Per hand: policy steps in which it is to be ready (a next hit at least
         # ready_time_full ahead: later it is to leave the cylinder and strike), those of them
         # inside the ready cylinder, and the sum of Qs * Qt over all steps. Both hands
         # together, over the steps in which they are to be ready: how far outside the cylinder [m].
         "ready_steps_left", "ready_steps_right", "ready_left", "ready_right", "proximity_left", "proximity_right",
         "ready_height_error", "ready_radius_error",
         # Policy steps with a drum to face, the sum of the angle to it [rad] and those within
         # waist_angle_allow.
         "waist_steps", "waist_angle", "waist_inside",
         # Sums over the correct hits: (Qratio + Qwrist) / 2 * Qv, Qratio, the speed towards the
         # surface that the wrist made and the rest of it [m/s], the angle of the stick to it [rad].
         "stroke_q", "stroke_ratio", "stroke_wrist_speed", "stroke_other_speed", "stroke_angle"]
# Per drum, (N, M): targets that were answered or missed, and those answered.
DRUM_STATS = ["drum_targets", "drum_correct"]
# Per joint of the action, (N, A): whether it is beyond joint_limit_ratio of its range.
JOINT_STATS = ["joint_near_limit"]


class Reward:
    def __init__(self, cfg: RewardCfg, score: Score, matcher: HitMatcher, drum_pos: torch.Tensor,
                 drum_normal: torch.Tensor, drum_radius: torch.Tensor, num_joints: int, physics_dt: float, policy_dt: float):
        """drum_pos: (N, M, 3) centre of every playing surface in the world frame.
        drum_normal: (M, 3). drum_radius: (M,) radius of the playing surface [m].
        num_joints: joints of the action."""
        self.cfg, self.score, self.matcher = cfg, score, matcher
        self.drum_pos, self.drum_normal, self.drum_radius = drum_pos, drum_normal, drum_radius
        self.physics_dt, self.policy_dt = physics_dt, policy_dt
        self.success_ticks = round(cfg.success_timing_s / physics_dt)
        num_envs, num_drums, device = drum_pos.shape[0], drum_pos.shape[1], drum_pos.device
        self._rows = torch.arange(num_envs, device=device)
        # The point the trunk is to face, filtered, and whether the filter has to start anew.
        self.waist_target = torch.zeros(num_envs, 3, device=device)
        self._waist_new = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._waist_gain = 1.0 - math.exp(-policy_dt / cfg.waist_filter_s)
        self.total = torch.zeros(num_envs, device=device)
        self.terms = {name: torch.zeros(num_envs, device=device) for name in TERMS}
        self.stats = {name: torch.zeros(num_envs, device=device) for name in STATS}
        self.stats.update({name: torch.zeros(num_envs, num_drums, device=device) for name in DRUM_STATS})
        self.stats.update({name: torch.zeros(num_envs, num_joints, device=device) for name in JOINT_STATS})

    def reset(self, env_ids: torch.Tensor):
        """Start the filter of the waist target anew for the given environments."""
        self._waist_new[env_ids] = True

    def compute(self, tip_pos: torch.Tensor, waist_pos: torch.Tensor, waist_forward: torch.Tensor,
                joint_pos: torch.Tensor, resting: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor) -> torch.Tensor:
        """Reward of the policy step that just ended, (N,).

        tip_pos: (N, 2, 3) tip centres in the world frame, now. waist_pos, waist_forward:
        (N, 3) a point on the waist axis and the front of the trunk as the waist has turned
        it, in the world frame, now. joint_pos: (N, A) the joints of the action, -1 at the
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

        # Waist: the trunk towards a point between the drums of the two hands' next hits (the
        # same as above), the earlier one counting more; seen from above.
        time = score.time_to_hit[:, 0]  # (N, 2)
        earliest = torch.where(has_hit, time, torch.inf).min(dim=1, keepdim=True).values
        weight = torch.where(has_hit, torch.exp(-(time - earliest) / cfg.waist_time_scale), 0.0)
        wanted = (weight[..., None] * self.drum_pos[self._rows[:, None], drum]).sum(dim=1) / weight.sum(dim=1, keepdim=True).clamp(min=1e-6)
        playing = has_hit.any(dim=1)
        # Follow it through the filter; start at it after a reset or a time without a hit.
        start = self._waist_new[:, None]
        self.waist_target = torch.where(playing[:, None], torch.where(start, wanted, self.waist_target + self._waist_gain * (wanted - self.waist_target)),
                                        self.waist_target)
        self._waist_new = ~playing
        to_drum, forward = (self.waist_target - waist_pos)[:, :2], waist_forward[:, :2]
        lengths = to_drum.norm(dim=-1) * forward.norm(dim=-1)
        facing = playing & (lengths > 1e-6)  # a point on the waist axis has no direction
        waist_angle = torch.acos(((to_drum * forward).sum(dim=-1) / lengths.clamp(min=1e-6)).clamp(-1.0, 1.0)) * facing
        excess = ((waist_angle - cfg.waist_angle_allow) / cfg.waist_angle_scale).clamp(0.0, 1.0)
        terms["waist"] = cfg.waist * self.policy_dt * facing * excess.square()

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
        stats["waist_steps"] = facing.float()
        stats["waist_angle"] = waist_angle
        stats["waist_inside"] = (facing & (waist_angle <= cfg.waist_angle_allow)).float()
        for name, value in (("stroke_q", q_stroke), ("stroke_ratio", q_ratio), ("stroke_wrist_speed", wrist_speed),
                            ("stroke_other_speed", other_speed), ("stroke_angle", m.hit_angle)):
            stats[name] = (value * hit).sum(dim=(1, 2))
        drums = score.drum_ids.clamp(min=0).view(num_envs, -1)  # (N, T); empty slots are never hit or missed
        stats["drum_correct"] = torch.zeros_like(stats["drum_correct"]).scatter_add_(1, drums, hit.view(num_envs, -1).float())
        stats["drum_targets"] = torch.zeros_like(stats["drum_targets"]).scatter_add_(
            1, drums, (hit | m.missed_now).view(num_envs, -1).float())
        return self.total
