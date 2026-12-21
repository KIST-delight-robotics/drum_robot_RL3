"""hit, wrong, missed: 히트 매처가 정책 스텝에서 찾은 것.

    hit      올바른 히트마다: hit + timing * Qt + speed * Qv (RewardCfg)
    wrong    어떤 타깃에도 응하지 않은 히트마다
    missed   지나간 타깃마다
"""

import torch

from drum_robot.rewards.common import target_speed
from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score import Score

TERMS = ["hit", "wrong", "missed"]
STATS = {
    # 이벤트 수, 그리고 올바른 히트에 대한 합: 완전 성공, 시간 오차 [s] (양수: 늦음)와
    # 속도 오차 [m/s] (양수: 너무 빠름), 히트 보상의 두 부분 각각 (히트당 0~1),
    # 스틱별 히트 수.
    "correct_hits": "env", "wrong_hits": "env", "missed_targets": "env", "full_success": "env",
    "timing_abs": "env", "timing_signed": "env", "speed_abs": "env", "speed_signed": "env",
    "timing_quality": "env", "speed_quality": "env", "left_hits": "env", "right_hits": "env",
    # 드럼별: 응답했거나 놓친 타깃, 그리고 응답한 타깃.
    "drum_targets": "drum", "drum_correct": "drum",
    # 손과 드럼별, 왼손 드럼들 다음 오른손 드럼들 (손 * M + 드럼): 같은 두 가지.
    "hand_drum_targets": "hand_drum", "hand_drum_correct": "hand_drum",
}


def compute(cfg: RewardCfg, score: Score, m: HitMatcher, physics_dt: float, terms: dict, stats: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """다른 항들이 올바른 히트에서 필요로 하는 것을 반환한다. 각각 타깃별 (N, S, 2):
    이 정책 스텝에서 히트됐는지, 요구 속도 [m/s], 그리고 Qv."""
    num_envs = score.drum_ids.shape[0]
    hit = m.matched_now
    error_ticks = m.timing_error()  # 타깃 이후: 양수
    error_s = error_ticks * physics_dt
    speed = target_speed(cfg, score.intensity)
    speed_error = m.hit_speed - speed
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
    drums = score.drum_ids.clamp(min=0).view(num_envs, -1)  # (N, T); 빈 슬롯은 히트되거나 놓쳐지지 않음
    stats["drum_correct"] = torch.zeros_like(stats["drum_correct"]).scatter_add_(1, drums, hit.view(num_envs, -1).float())
    stats["drum_targets"] = torch.zeros_like(stats["drum_targets"]).scatter_add_(
        1, drums, (hit | m.missed_now).view(num_envs, -1).float())
    num_drums = stats["drum_targets"].shape[1]
    hands = score.drum_ids.clamp(min=0) + num_drums * torch.arange(2, device=hit.device)  # (N, S, 2)
    stats["hand_drum_correct"] = torch.zeros_like(stats["hand_drum_correct"]).scatter_add_(
        1, hands.view(num_envs, -1), hit.view(num_envs, -1).float())
    stats["hand_drum_targets"] = torch.zeros_like(stats["hand_drum_targets"]).scatter_add_(
        1, hands.view(num_envs, -1), (hit | m.missed_now).view(num_envs, -1).float())
    return hit, speed, q_speed
