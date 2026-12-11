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
# Wrist links, left then right: the stick is part of them, and their origin is on the
# axis of the wrist joint. Elbow links: what the wrist joint turns them against.
WRIST_BODY_NAMES = ["left_wrist", "right_wrist"]
ELBOW_BODY_NAMES = ["left_elbow", "right_elbow"]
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


def wrist_body_ids(robot: Articulation) -> tuple[list[int], list[int]]:
    """Indices of the wrist links and of the elbow links, for `wrist_swing`. Look them up once."""
    return robot.find_bodies(WRIST_BODY_NAMES, preserve_order=True)[0], robot.find_bodies(ELBOW_BODY_NAMES, preserve_order=True)[0]


def wrist_swing(robot: Articulation, tip_ids: list[int], wrist_ids: list[int], elbow_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """What the wrist joint adds to the tip velocity, and where the stick points.

    The wrist joint turns the wrist link against the elbow link: the difference of their
    angular velocities is the joint axis times the joint velocity, whatever the rest of the
    arm does. Its part of the tip velocity is that difference x (tip - a point on the axis).
    The rest of the tip velocity is what the arm does with the wrist held.

    Returns that part and the unit vector from the wrist joint to the tip, both
    (num_envs, 2, 3) in the world frame: left, right. Link frames, not centres of mass.
    """
    data = robot.data
    arm = data.body_link_pos_w[:, tip_ids] - data.body_link_pos_w[:, wrist_ids]
    turning = data.body_link_ang_vel_w[:, wrist_ids] - data.body_link_ang_vel_w[:, elbow_ids]
    return torch.cross(turning, arm, dim=-1), arm / arm.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def contact_forces(scene: InteractiveScene) -> torch.Tensor:
    """Force each stick part receives from each drum zone at the latest physics step.

    Returns (num_envs, len(STICK_PARTS), len(ZONES), 3) in the world frame [N]. A part that
    touches something else (the robot, the ground) shows no force here.
    """
    per_filter = torch.stack([scene[name].data.force_matrix_w[:, 0] for name in _SENSOR_NAMES], dim=1)
    device = per_filter.device
    if device not in _zone_of_filter:  # built once per device, not at every call
        _zone_of_filter[device] = torch.tensor(ZONE_OF_FILTER, device=device)
    per_zone = torch.zeros(*per_filter.shape[:2], len(ZONES), 3, device=device)
    return per_zone.index_add_(2, _zone_of_filter[device], per_filter)


_SENSOR_NAMES = [f"{part}_contact" for part in STICK_PARTS]
_zone_of_filter = {}
