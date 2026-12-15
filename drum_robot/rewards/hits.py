"""hit, wrong, missed: what the hit matcher found in the policy step.

    hit      per correct hit: hit + timing * Qt + speed * Qv (RewardCfg)
    wrong    per hit that answered no target
    missed   per target that went by
"""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score.score import Score

TERMS = ["hit", "wrong", "missed"]
STATS = {
    # Numbers of events, and sums over the correct hits: full successes, the error in time
    # [s] (positive: late) and in speed [m/s] (positive: too fast), the two parts of the hit
    # reward by themselves (each 0 to 1 per hit), the hits of each stick.
    "correct_hits": "env", "wrong_hits": "env", "missed_targets": "env", "full_success": "env",
    "timing_abs": "env", "timing_signed": "env", "speed_abs": "env", "speed_signed": "env",
    "timing_quality": "env", "speed_quality": "env", "left_hits": "env", "right_hits": "env",
    # Per drum: targets that were answered or missed, and those answered.
    "drum_targets": "drum", "drum_correct": "drum",
}


def compute(cfg: RewardCfg, score: Score, m: HitMatcher, physics_dt: float, terms: dict, stats: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns what the other terms need of the correct hits, each (N, S, 2) per target:
    whether it was hit in this policy step, the speed asked for [m/s], and Qv."""
    num_envs = score.drum_ids.shape[0]
    hit = m.matched_now
    error_ticks = m.timing_error()  # after the target: positive
    error_s = error_ticks * physics_dt
    target_speed = cfg.min_speed + (cfg.max_speed - cfg.min_speed) * score.intensity
    speed_error = m.hit_speed - target_speed
    q_time = torch.exp(-0.5 * (error_s / cfg.timing_sigma_s) ** 2)
    q_speed = 1.0 / (1.0 + (speed_error / cfg.speed_scale) ** 2)
    terms["hit"] = ((cfg.hit + cfg.timing * q_time + cfg.speed * q_speed) * hit).sum(dim=(1, 2))
    terms["wrong"] = cfg.wrong * m.wrong_count
    terms["missed"] = cfg.missed * m.missed_count

    stats["correct_hits"], stats["wrong_hits"] = m.correct_count.float(), m.wrong_count.float()
    stats["missed_targets"] = m.missed_count.float()
    full = hit & (error_ticks.abs() <= round(cfg.success_timing_s / physics_dt)) & (speed_error.abs() <= cfg.success_speed)
    stats["full_success"] = full.sum(dim=(1, 2)).float()
    stats["timing_abs"] = (error_s.abs() * hit).sum(dim=(1, 2))
    stats["timing_signed"] = (error_s * hit).sum(dim=(1, 2))
    stats["speed_abs"] = (speed_error.abs() * hit).sum(dim=(1, 2))
    stats["speed_signed"] = (speed_error * hit).sum(dim=(1, 2))
    stats["timing_quality"] = (q_time * hit).sum(dim=(1, 2))
    stats["speed_quality"] = (q_speed * hit).sum(dim=(1, 2))
    stats["left_hits"] = (hit & (m.stick == 0)).sum(dim=(1, 2)).float()
    stats["right_hits"] = (hit & (m.stick == 1)).sum(dim=(1, 2)).float()
    drums = score.drum_ids.clamp(min=0).view(num_envs, -1)  # (N, T); empty slots are never hit or missed
    stats["drum_correct"] = torch.zeros_like(stats["drum_correct"]).scatter_add_(1, drums, hit.view(num_envs, -1).float())
    stats["drum_targets"] = torch.zeros_like(stats["drum_targets"]).scatter_add_(
        1, drums, (hit | m.missed_now).view(num_envs, -1).float())
    return hit, target_speed, q_speed
