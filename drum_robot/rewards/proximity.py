"""proximity: each hand ready over the drum of its next open hit, then over its centre; at a
cymbal, ready beside its near edge, then at it (RewardCfg)."""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.score.score import Score

TERMS = ["proximity"]
# Per hand: policy steps in which it is to be ready (a next hit at least ready_time_full
# ahead: later it is to leave the cylinder and strike), those of them inside the ready
# cylinder, and the sum of wr * Qs + ws * Qc over all steps. Both hands together, over the steps in
# which they are to be ready: how far outside the cylinder [m].
STATS = {"ready_steps_left": "env", "ready_steps_right": "env", "ready_left": "env", "ready_right": "env",
         "proximity_left": "env", "proximity_right": "env", "ready_height_error": "env", "ready_radius_error": "env"}


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def compute(cfg: RewardCfg, score: Score, tip_pos: torch.Tensor, drum_pos: torch.Tensor, drum_normal: torch.Tensor,
            drum_radius: torch.Tensor, policy_dt: float, terms: dict, stats: dict, cymbal_side: torch.Tensor | None = None):
    """tip_pos: (N, 2, 3) tip centres in the world frame. drum_pos: (N, M, 3), drum_normal:
    (M, 3), drum_radius: (M,). The next hit of each hand is the one `Score.future` chose
    for the observation. All (N, 2) per hand. cymbal_side: (M, 3) unit vector to the edge a
    cymbal is struck at, 0 for a pad (None: all pads)."""
    drum = score.next_drum[:, 0]
    has_hit = drum >= 0
    drum = drum.clamp(min=0)
    normal = drum_normal[drum]  # (N, 2, 3)
    offset = tip_pos - drum_pos.gather(1, drum[..., None].expand(-1, -1, 3))
    height = (offset * normal).sum(dim=-1)
    radial = (offset - height[..., None] * normal).norm(dim=-1)
    error_h = (cfg.ready_height_min - height).clamp(min=0.0) + (height - cfg.ready_height_max).clamp(min=0.0)
    error_r = (radial - cfg.ready_radius_ratio * drum_radius[drum]).clamp(min=0.0)
    q_space = 1.0 / (1.0 + (error_h / cfg.ready_sigma_height).square() + (error_r / cfg.ready_sigma_radius).square())
    error_c = (radial - cfg.strike_radius_ratio * drum_radius[drum]).clamp(min=0.0)
    q_centre = 1.0 / (1.0 + (error_c / cfg.strike_sigma_radius).square())
    if cymbal_side is not None:
        # A cymbal: ready around a point cymbal_ready_out beyond its near edge, then at the edge.
        side = cymbal_side[drum]  # (N, 2, 3)
        cymbal = side.norm(dim=-1) > 0.5
        edge = side * drum_radius[drum][..., None] - offset  # from the tip to the edge
        error_s = ((edge + side * cfg.cymbal_ready_out).norm(dim=-1) - cfg.cymbal_ready_radius).clamp(min=0.0)
        q_side = 1.0 / (1.0 + (error_s / cfg.ready_sigma_radius).square())
        error_e = (edge.norm(dim=-1) - cfg.cymbal_strike_radius).clamp(min=0.0)
        q_edge = 1.0 / (1.0 + (error_e / cfg.strike_sigma_radius).square())
        q_space, q_centre = torch.where(cymbal, q_side, q_space), torch.where(cymbal, q_edge, q_centre)
        error_h, error_r = torch.where(cymbal, 0.0, error_h), torch.where(cymbal, error_s, error_r)
    time = score.time_to_hit[:, 0]
    w_ready = _smoothstep((time - cfg.ready_time_free) / (cfg.ready_time_full - cfg.ready_time_free))
    w_strike = (_smoothstep((cfg.strike_time_start - time) / (cfg.strike_time_start - cfg.strike_time_full))
                * _smoothstep((time - cfg.strike_time_free) / (cfg.strike_time_end - cfg.strike_time_free)))
    q_ready = has_hit * (w_ready * q_space + w_strike * q_centre)
    # Halved whether or not the other hand has a hit: a hand's reward does not depend on the other.
    terms["proximity"] = 0.5 * cfg.proximity * policy_dt * q_ready.sum(dim=1)

    to_be_ready = has_hit & (score.time_to_hit[:, 0] >= cfg.ready_time_full)
    inside = to_be_ready & (error_h == 0) & (error_r == 0)
    for hand, side in enumerate(("left", "right")):
        stats[f"ready_steps_{side}"] = to_be_ready[:, hand].float()
        stats[f"ready_{side}"] = inside[:, hand].float()
        stats[f"proximity_{side}"] = q_ready[:, hand]
    stats["ready_height_error"] = (error_h * to_be_ready).sum(dim=1)
    stats["ready_radius_error"] = (error_r * to_be_ready).sum(dim=1)
