"""stroke_quality: 손목과 팔꿈치가 함께 만든 올바른 히트 (RewardCfg), `hit`에 더해짐."""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher

TERMS = ["stroke_quality"]
# 올바른 히트에 대한 합: Q, 손목과 팔꿈치의 몫, 손목·팔꿈치·나머지 몸이 만든
# 표면 방향 속도 [m/s], 표면에 대한 스틱의 각도 [rad].
STATS = {"stroke_q": "env", "stroke_ratio": "env", "stroke_elbow_ratio": "env", "stroke_wrist_speed": "env",
         "stroke_elbow_speed": "env", "stroke_other_speed": "env", "stroke_angle": "env"}


def compute(cfg: RewardCfg, m: HitMatcher, hit: torch.Tensor, target_speed: torch.Tensor, q_speed: torch.Tensor, terms: dict, stats: dict):
    """hit, target_speed, q_speed: 타깃별 (N, S, 2), `hits.compute`에서 옴."""
    # 각 히트의 속도가 어떻게 만들어졌나: 손목 관절, 팔꿈치 관절, 나머지.
    wrist_speed, elbow_speed = m.hit_swing_speed, m.hit_elbow_speed
    other_speed = m.hit_speed - wrist_speed - elbow_speed
    total = wrist_speed.abs() + elbow_speed.abs() + other_speed.abs() + 1e-6
    wrist_share, elbow_share = wrist_speed.clamp(min=0.0) / total, elbow_speed.clamp(min=0.0) / total
    q_wrist = (wrist_share / cfg.stroke_wrist_share).clamp(max=1.0)
    q_elbow = (elbow_share / cfg.stroke_elbow_share).clamp(max=1.0)
    q_stroke = 0.5 * (q_wrist + q_elbow) * q_speed
    terms["stroke_quality"] = cfg.stroke_quality * (q_stroke * hit).sum(dim=(1, 2))
    for name, value in (("stroke_q", q_stroke), ("stroke_ratio", wrist_share), ("stroke_elbow_ratio", elbow_share),
                        ("stroke_wrist_speed", wrist_speed), ("stroke_elbow_speed", elbow_speed),
                        ("stroke_other_speed", other_speed), ("stroke_angle", m.hit_angle)):
        stats[name] = (value * hit).sum(dim=(1, 2))
