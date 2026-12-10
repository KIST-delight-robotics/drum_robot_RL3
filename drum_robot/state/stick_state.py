"""State of the sticks, read from the scene: tip position and velocity, contact forces.

All functions work on every environment at once.
"""

import torch

from isaaclab.assets import Articulation
from isaaclab.scene import InteractiveScene

from drum_robot.sensors.contact_cfg import STICK_PARTS, ZONE_OF_FILTER, ZONES

# Tip links of the robot, left then right. Their origin is the centre of the rounded end
# of the stick, so the link state is the tip state.
TIP_BODY_NAMES = ["left_stick_tip", "right_stick_tip"]
TIP_RADIUS = 0.0075  # radius of the rounded end [m]: the tip touches a surface this far from its centre


def tip_body_ids(robot: Articulation) -> list[int]:
    """Indices of the tip links, for `tip_position` and `tip_velocity`. Look them up once."""
    return robot.find_bodies(TIP_BODY_NAMES, preserve_order=True)[0]


def tip_position(robot: Articulation, body_ids: list[int]) -> torch.Tensor:
    """Centre of the stick tips in the world frame, (num_envs, 2, 3): left, right."""
    return robot.data.body_link_pos_w[:, body_ids]


def tip_velocity(robot: Articulation, body_ids: list[int]) -> torch.Tensor:
    """Linear velocity of the stick tips in the world frame, (num_envs, 2, 3): left, right."""
    return robot.data.body_link_lin_vel_w[:, body_ids]


def contact_forces(scene: InteractiveScene) -> torch.Tensor:
    """Force each stick part receives from each drum zone at the latest physics step.

    Returns (num_envs, len(STICK_PARTS), len(ZONES), 3) in the world frame [N]. A part that
    touches something else (the robot, the ground) shows no force here.
    """
    per_filter = torch.stack([scene[f"{part}_contact"].data.force_matrix_w[:, 0] for part in STICK_PARTS], dim=1)
    zone_of_filter = torch.tensor(ZONE_OF_FILTER, device=per_filter.device)
    per_zone = torch.zeros(*per_filter.shape[:2], len(ZONES), 3, device=per_filter.device)
    return per_zone.index_add_(2, zone_of_filter, per_filter)
