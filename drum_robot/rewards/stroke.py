"""stroke_quality: correct hits that the wrist and the elbow took part in (RewardCfg), on top of `hit`."""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher

TERMS = ["stroke_quality"]
# Sums over the correct hits: Q, the shares of the wrist and of the elbow, the speed towards
# the surface that the wrist, the elbow and the rest of the body made [m/s], the angle of the
# stick to it [rad].
STATS = {"stroke_q": "env", "stroke_ratio": "env", "stroke_elbow_ratio": "env", "stroke_wrist_speed": "env",
         "stroke_elbow_speed": "env", "stroke_other_speed": "env", "stroke_angle": "env"}


def compute(cfg: RewardCfg, m: HitMatcher, hit: torch.Tensor, target_speed: torch.Tensor, q_speed: torch.Tensor, terms: dict, stats: dict):
    """hit, target_speed, q_speed: (N, S, 2) per target, from `hits.compute`."""
    # How the speed of each hit was made: by the wrist joint, the elbow joint, the rest.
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
