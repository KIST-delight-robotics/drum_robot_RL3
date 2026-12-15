"""stroke_quality: correct hits that the wrist took part in (RewardCfg), on top of `hit`."""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher

TERMS = ["stroke_quality"]
# Sums over the correct hits: (Qratio + Qwrist) / 2 * Qv, the share of the wrist, the speed towards the
# surface that the wrist made and the rest of it [m/s], the angle of the stick to it [rad].
STATS = {"stroke_q": "env", "stroke_ratio": "env", "stroke_wrist_speed": "env", "stroke_other_speed": "env", "stroke_angle": "env"}


def compute(cfg: RewardCfg, m: HitMatcher, hit: torch.Tensor, target_speed: torch.Tensor, q_speed: torch.Tensor, terms: dict, stats: dict):
    """hit, target_speed, q_speed: (N, S, 2) per target, from `hits.compute`."""
    # How the speed of each hit was made: by the wrist joint, by the rest of the arm.
    wrist_speed = m.hit_swing_speed
    other_speed = m.hit_speed - wrist_speed
    by_wrist = wrist_speed.clamp(min=0.0)
    share = by_wrist / (wrist_speed.abs() + other_speed.abs() + 1e-6)
    q_ratio = (share / cfg.stroke_wrist_share).clamp(max=1.0)
    q_stroke = 0.5 * (q_ratio + (by_wrist / (cfg.stroke_wrist_share * target_speed)).clamp(max=1.0)) * q_speed
    terms["stroke_quality"] = cfg.stroke_quality * (q_stroke * hit).sum(dim=(1, 2))
    for name, value in (("stroke_q", q_stroke), ("stroke_ratio", share), ("stroke_wrist_speed", wrist_speed),
                        ("stroke_other_speed", other_speed), ("stroke_angle", m.hit_angle)):
        stats[name] = (value * hit).sum(dim=(1, 2))
