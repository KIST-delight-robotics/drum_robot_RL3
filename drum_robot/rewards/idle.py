"""idle_pose: a hand with nothing in its window waits over its half of the snare (RewardCfg):
before the score shows its hits (ScoreCfg.reveal_s) and once the hand has nothing left to play.
The right hand waits over the floor tom instead, on its far side, while the left one's next hit
is on a drum it crosses over to (OUTER_DRUMS: the mid and floor toms), out of its way.

The snare is split by the line from the waist to its centre: the left hand waits over the
left half, the right hand over the right one. With each tip on its own side the sticks
cannot cross, and the two zones are apart by more than the sticks are thick.
"""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.score.score import Score

TERMS = ["idle_pose"]
# The left hand's next drums for which the right hand waits over the floor tom (RewardCfg).
OUTER_DRUMS = ("mid", "floor")
# Per hand: policy steps in which it waits, those inside its idle zone, and
# the sum of Q over them.
STATS = {"idle_steps_left": "env", "idle_steps_right": "env", "idle_inside_left": "env", "idle_inside_right": "env",
         "idle_q_left": "env", "idle_q_right": "env", "idle_outer_right": "env"}


def idle_centres(cfg: RewardCfg, snare_pos: torch.Tensor, snare_radius: float, waist_pos: torch.Tensor) -> torch.Tensor:
    """Centre of each hand's idle zone on the snare head, (N, 2, 3) in the world frame.
    snare_pos, waist_pos: (N, 3) centre of the snare head and the waist joint."""
    ahead = snare_pos - waist_pos
    ahead[:, 2] = 0.0
    ahead = ahead / ahead.norm(dim=-1, keepdim=True)
    right = torch.stack([ahead[:, 1], -ahead[:, 0], torch.zeros_like(ahead[:, 0])], dim=-1)  # the robot's right
    offset = cfg.idle_offset_ratio * snare_radius * right
    return torch.stack([snare_pos - offset, snare_pos + offset], dim=1)


def outer_centre(cfg: RewardCfg, floor_pos: torch.Tensor, floor_radius: float, snare_pos: torch.Tensor) -> torch.Tensor:
    """Centre of the right hand's outer idle zone on the floor tom head, (N, 3) in the world
    frame: idle_outer_offset_ratio of its radius from its centre, away from the snare."""
    away = floor_pos - snare_pos
    away[:, 2] = 0.0
    return floor_pos + cfg.idle_outer_offset_ratio * floor_radius * away / away.norm(dim=-1, keepdim=True)


def compute(cfg: RewardCfg, score: Score, tip_pos: torch.Tensor, centres: torch.Tensor, normal: torch.Tensor,
            snare_radius: float, policy_dt: float, terms: dict, stats: dict, outer: tuple | None = None):
    """tip_pos: (N, 2, 3) tip centres. centres: (N, 2, 3) `idle_centres`. normal: (3,) of the snare head.
    outer: the right hand's outer zone, (centre (N, 3) `outer_centre`, normal (3,) and radius of
    the floor tom head, (M + 1,) bool: the left hand's next drum (index M: none) moves it there)."""
    idle = (score.next_drum[:, 0] < 0).float()  # (N, 2) nothing in the hand's window
    radius = torch.full_like(idle, snare_radius)
    normal = normal.expand_as(tip_pos)
    moved = torch.zeros_like(idle, dtype=torch.bool)
    if outer is not None:
        centre, outer_normal, outer_radius, when = outer
        moved[:, 1] = when[score.next_drum[:, 0, 0]]  # -1 (none) reads the last entry
        centres = centres.clone()
        centres[:, 1] = torch.where(moved[:, 1, None], centre, centres[:, 1])
        normal = torch.where(moved[..., None], outer_normal, normal)
        radius = torch.where(moved, outer_radius, radius)
    offset = tip_pos - centres
    height = (offset * normal).sum(dim=-1)  # along the normal, from the head
    radial = (offset - height[..., None] * normal).norm(dim=-1)
    error_h = (cfg.idle_height_min - height).clamp(min=0.0) + (height - cfg.idle_height_max).clamp(min=0.0)
    error_r = (radial - cfg.idle_radius_ratio * radius).clamp(min=0.0)
    q = 1.0 / (1.0 + (error_h / cfg.idle_sigma_height).square() + (error_r / cfg.idle_sigma_radius).square())
    terms["idle_pose"] = 0.5 * cfg.idle_pose * policy_dt * (q * idle).sum(dim=1)
    inside = idle * ((error_h == 0) & (error_r == 0))
    for hand, side in enumerate(("left", "right")):
        stats[f"idle_steps_{side}"] = idle[:, hand]
        stats[f"idle_inside_{side}"] = inside[:, hand]
        stats[f"idle_q_{side}"] = q[:, hand] * idle[:, hand]
    stats["idle_outer_right"] = idle[:, 1] * moved[:, 1]  # steps the right hand waits in its outer zone
