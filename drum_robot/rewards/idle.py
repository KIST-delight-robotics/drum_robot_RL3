"""idle_pose: a hand with nothing in its window waits over its half of the snare (RewardCfg):
before the score shows its hits (ScoreCfg.reveal_s) and once the hand has nothing left to play.

The snare is split by the line from the waist to its centre: the left hand waits over the
left half, the right hand over the right one. With each tip on its own side the sticks
cannot cross, and the two zones are apart by more than the sticks are thick.
"""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.score.score import Score

TERMS = ["idle_pose"]
# Per hand: policy steps in which it waits, those inside its idle zone, and
# the sum of Q over them.
STATS = {"idle_steps_left": "env", "idle_steps_right": "env", "idle_inside_left": "env", "idle_inside_right": "env",
         "idle_q_left": "env", "idle_q_right": "env"}


def idle_centres(cfg: RewardCfg, snare_pos: torch.Tensor, snare_radius: float, waist_pos: torch.Tensor) -> torch.Tensor:
    """Centre of each hand's idle zone on the snare head, (N, 2, 3) in the world frame.
    snare_pos, waist_pos: (N, 3) centre of the snare head and the waist joint."""
    ahead = snare_pos - waist_pos
    ahead[:, 2] = 0.0
    ahead = ahead / ahead.norm(dim=-1, keepdim=True)
    right = torch.stack([ahead[:, 1], -ahead[:, 0], torch.zeros_like(ahead[:, 0])], dim=-1)  # the robot's right
    offset = cfg.idle_offset_ratio * snare_radius * right
    return torch.stack([snare_pos - offset, snare_pos + offset], dim=1)


def compute(cfg: RewardCfg, score: Score, tip_pos: torch.Tensor, centres: torch.Tensor, normal: torch.Tensor,
            snare_radius: float, policy_dt: float, terms: dict, stats: dict):
    """tip_pos: (N, 2, 3) tip centres. centres: (N, 2, 3) `idle_centres`. normal: (3,) of the snare head."""
    idle = (score.next_drum[:, 0] < 0).float()  # (N, 2) nothing in the hand's window
    offset = tip_pos - centres
    height = offset @ normal  # along the normal, from the head
    radial = (offset - height[..., None] * normal).norm(dim=-1)
    error_h = (cfg.idle_height_min - height).clamp(min=0.0) + (height - cfg.idle_height_max).clamp(min=0.0)
    error_r = (radial - cfg.idle_radius_ratio * snare_radius).clamp(min=0.0)
    q = 1.0 / (1.0 + (error_h / cfg.idle_sigma_height).square() + (error_r / cfg.idle_sigma_radius).square())
    terms["idle_pose"] = 0.5 * cfg.idle_pose * policy_dt * (q * idle).sum(dim=1)
    inside = idle * ((error_h == 0) & (error_r == 0))
    for hand, side in enumerate(("left", "right")):
        stats[f"idle_steps_{side}"] = idle[:, hand]
        stats[f"idle_inside_{side}"] = inside[:, hand]
        stats[f"idle_q_{side}"] = q[:, hand] * idle[:, hand]
