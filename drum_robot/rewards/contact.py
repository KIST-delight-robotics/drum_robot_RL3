"""stick_collision, bad_contact: contacts that are not a stroke (RewardCfg).

    stick_collision  the two sticks within stick_distance of each other
    bad_contact      a stick's body on a drum, or its tip on a zone that is not played
"""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg

TERMS = ["stick_collision", "bad_contact"]
# Time the sticks were within stick_distance of each other, and time they touched [s].
# Bad contacts that began.
STATS = {"stick_close_time": "env", "stick_touch_time": "env", "bad_contacts": "env"}


def compute(cfg: RewardCfg, stick_near: torch.Tensor, bad_contact: torch.Tensor, physics_dt: float, terms: dict, stats: dict):
    """stick_near: (N, 3) sums over the physics steps of the policy step: the squared
    closeness clip((stick_distance - gap) / stick_distance, 0, 1)^2, steps with the gap
    below stick_distance, steps with the sticks touching (DrumEnv._detect). bad_contact:
    (D, N, 2) bad contacts of each stick that began at each physics step."""
    terms["stick_collision"] = cfg.stick_collision * physics_dt * stick_near[:, 0]
    count = bad_contact.sum(dim=(0, 2))
    terms["bad_contact"] = cfg.bad_contact * count
    stats["stick_close_time"] = stick_near[:, 1] * physics_dt
    stats["stick_touch_time"] = stick_near[:, 2] * physics_dt
    stats["bad_contacts"] = count
