"""Reward of one policy step, from what the hit matcher found and where the sticks are.

Call `compute` once per policy step, after the physics steps and before any reset: it reads
the score and the state of the matcher, which a reset replaces.

`terms` holds the parts of the reward, already weighted, and `stats` what is counted for
the evaluation; both per environment and for the last policy step only.

    hit          correct hits, each worth more the closer it is in time and speed
    wrong        hits that answered no target
    missed       targets that went by
    proximity    a tip near the drum of the next pending target
    resting      a stick lying on the drums
    action_rate  change of the action
"""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score import Score

TERMS = ["hit", "wrong", "missed", "proximity", "resting", "action_rate"]
# Counted per policy step, (N,): numbers of events, and sums over the correct hits.
STATS = ["correct_hits", "wrong_hits", "missed_targets", "full_success", "timing_abs", "speed_abs", "speed_signed",
         "timing_quality", "speed_quality", "left_hits", "right_hits", "resting_time"]
# Per drum, (N, M): targets that were answered or missed, and those answered.
DRUM_STATS = ["drum_targets", "drum_correct"]


class Reward:
    def __init__(self, cfg: RewardCfg, score: Score, matcher: HitMatcher, drum_pos: torch.Tensor,
                 drum_normal: torch.Tensor, physics_dt: float, policy_dt: float):
        """drum_pos: (N, M, 3) centre of every playing surface in the world frame.
        drum_normal: (M, 3)."""
        self.cfg, self.score, self.matcher = cfg, score, matcher
        self.drum_pos, self.drum_normal = drum_pos, drum_normal
        self.physics_dt, self.policy_dt = physics_dt, policy_dt
        self.success_ticks = round(cfg.success_timing_s / physics_dt)
        num_envs, num_drums, device = drum_pos.shape[0], drum_pos.shape[1], drum_pos.device
        self._rows = torch.arange(num_envs, device=device)
        self.total = torch.zeros(num_envs, device=device)
        self.terms = {name: torch.zeros(num_envs, device=device) for name in TERMS}
        self.stats = {name: torch.zeros(num_envs, device=device) for name in STATS}
        self.stats.update({name: torch.zeros(num_envs, num_drums, device=device) for name in DRUM_STATS})

    def compute(self, tip_pos: torch.Tensor, resting: torch.Tensor, actions: torch.Tensor,
                last_actions: torch.Tensor) -> torch.Tensor:
        """Reward of the policy step that just ended, (N,).

        tip_pos: (N, 2, 3) tip centres in the world frame, now. resting: (D, N, 2) bool,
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
        speed_error = m.hit_speed - (cfg.min_speed + (cfg.max_speed - cfg.min_speed) * score.intensity)
        q_time = torch.exp(-0.5 * (error_s / cfg.timing_sigma_s) ** 2)
        q_speed = 1.0 / (1.0 + (speed_error / cfg.speed_scale) ** 2)
        terms["hit"] = ((cfg.hit + cfg.timing * q_time + cfg.speed * q_speed) * hit).sum(dim=(1, 2))
        terms["wrong"] = cfg.wrong * m.wrong_count
        terms["missed"] = cfg.missed * m.missed_count

        # Proximity to the next hit time that still has a pending target. The matcher
        # decides what is pending, not the window of the observation: a target answered
        # early no longer pulls, one whose time has passed does until it is missed.
        pending = (score.drum_ids >= 0) & ~m.target_matched & ~m.target_missed  # (N, S, 2)
        index = pending.any(dim=-1).to(torch.uint8).argmax(dim=1)  # first such hit time; 0 if none
        slot_pending = pending[self._rows, index]  # (N, 2); all False if none
        drum = score.drum_ids[self._rows, index].clamp(min=0)  # (N, 2)
        normal = self.drum_normal[drum][:, None]  # (N, 1, slot, 3)
        offset = tip_pos[:, :, None, :] - self.drum_pos[self._rows[:, None], drum][:, None]  # (N, stick, slot, 3)
        height = (offset * normal).sum(dim=-1)
        d2 = (offset - height[..., None] * normal).square().sum(dim=-1) + cfg.proximity_normal_weight * height.square()
        near = 1.0 / (1.0 + d2 / cfg.proximity_scale**2)  # (N, stick, slot), 1 on the centre
        # One target: the nearer stick. Two at once: each stick to one drum, the way round
        # with the smaller distances, and the mean of the two.
        single = (near.amax(dim=1) * slot_pending).sum(dim=1)
        straight = d2[:, 0, 0] + d2[:, 1, 1] <= d2[:, 0, 1] + d2[:, 1, 0]
        pair = torch.where(straight, near[:, 0, 0] + near[:, 1, 1], near[:, 0, 1] + near[:, 1, 0]) / 2
        terms["proximity"] = cfg.proximity * self.policy_dt * torch.where(slot_pending.all(dim=1), pair, single)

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
        stats["speed_abs"] = (speed_error.abs() * hit).sum(dim=(1, 2))  # [m/s]
        stats["speed_signed"] = (speed_error * hit).sum(dim=(1, 2))  # positive: too fast
        # The two parts of the hit reward by themselves, each 0 to 1 per correct hit.
        stats["timing_quality"] = (q_time * hit).sum(dim=(1, 2))
        stats["speed_quality"] = (q_speed * hit).sum(dim=(1, 2))
        stats["left_hits"] = (hit & (m.stick == 0)).sum(dim=(1, 2)).float()
        stats["right_hits"] = (hit & (m.stick == 1)).sum(dim=(1, 2)).float()
        stats["resting_time"] = resting_time
        drums = score.drum_ids.clamp(min=0).view(num_envs, -1)  # (N, T); empty slots are never hit or missed
        stats["drum_correct"] = torch.zeros_like(stats["drum_correct"]).scatter_add_(1, drums, hit.view(num_envs, -1).float())
        stats["drum_targets"] = torch.zeros_like(stats["drum_targets"]).scatter_add_(
            1, drums, (hit | m.missed_now).view(num_envs, -1).float())
        return self.total
