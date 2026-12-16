"""State of the sticks, read from the scene: tip position and velocity, contact forces.

All functions work on every environment at once.
"""

import torch

import isaaclab.utils.math as math_utils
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
# Upper arm links, left then right: what the elbow joint turns the elbow links against. The
# origin of an elbow link is on the axis of the elbow joint.
UPPER_ARM_BODY_NAMES = ["left_shoulder_2", "right_shoulder_2"]
TIP_RADIUS = 0.0075  # radius of the rounded end [m]: the tip touches a surface this far from its centre
# The stick as it collides: a capsule of TIP_RADIUS around the line from the centre of the
# tip this far back towards the wrist joint [m] (stick_collider and tip_collider of the robot file).
STICK_LENGTH = 0.300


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


def upper_arm_body_ids(robot: Articulation) -> list[int]:
    """Indices of the upper arm links, for `elbow_swing`. Look them up once."""
    return robot.find_bodies(UPPER_ARM_BODY_NAMES, preserve_order=True)[0]


def elbow_swing(robot: Articulation, tip_ids: list[int], elbow_ids: list[int], upper_ids: list[int]) -> torch.Tensor:
    """What the elbow joint adds to the tip velocity, (num_envs, 2, 3): as `wrist_swing`, one
    joint up. The elbow link turning against the upper arm, x (tip - elbow joint)."""
    data = robot.data
    arm = data.body_link_pos_w[:, tip_ids] - data.body_link_pos_w[:, elbow_ids]
    turning = data.body_link_ang_vel_w[:, elbow_ids] - data.body_link_ang_vel_w[:, upper_ids]
    return torch.cross(turning, arm, dim=-1)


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


class StickReader:
    """The same values as the functions above, for an environment that steps.

    `read` copies what the simulator gives into tensors that stay where they are, and the
    methods compute from those only: they can be recorded as a CUDA graph. Nothing here
    waits for the GPU. The contact forces come straight from the PhysX views of the sensors
    (Isaac Lab's update of a contact sensor reads back from the GPU for every sensor), and
    the centres of mass of the tip links, which do not change, are read once (Isaac Lab
    copies them from the CPU at every step).
    """

    def __init__(self, robot: Articulation, scene: InteractiveScene, tip_ids: torch.Tensor, wrist_ids: torch.Tensor,
                 elbow_ids: torch.Tensor, physics_dt: float, upper_ids: torch.Tensor | None = None):
        """tip_ids, wrist_ids, elbow_ids: (2,) long, `tip_body_ids` and `wrist_body_ids`.
        upper_ids: (2,) long, `upper_arm_body_ids`, for `elbow_swing`; None: the elbow links again
        (the elbow then adds nothing)."""
        self.robot, self.physics_dt = robot, physics_dt
        self.views = [scene[name].contact_physx_view for name in _SENSOR_NAMES]
        device, num_envs = tip_ids.device, scene.num_envs
        upper_ids = elbow_ids if upper_ids is None else upper_ids
        self.links = torch.cat([tip_ids, wrist_ids, elbow_ids, upper_ids])  # rows below: tips, wrists, elbows, upper arms
        self.tip_ids = tip_ids
        self.zone_of_filter = torch.tensor(ZONE_OF_FILTER, device=device)
        self.neg_tip_com = -robot.data.body_com_pos_b[:, tip_ids]  # (N, 2, 3) in the link frame
        self.num_zones = len(ZONES)
        # What `read` fills.
        self.forces = torch.zeros(num_envs, len(self.views), len(ZONE_OF_FILTER), 3, device=device)  # per sensor collider
        self.link_pos = torch.zeros(num_envs, 8, 3, device=device)
        self.com_vel = torch.zeros(num_envs, 8, 6, device=device)  # of the centres of mass: linear, angular
        self.tip_quat = torch.zeros(num_envs, 2, 4, device=device)

    def read(self):
        """Take the state of the latest physics step from the simulator. After `scene.update`."""
        for k, view in enumerate(self.views):
            self.forces[:, k] = view.get_contact_force_matrix(dt=self.physics_dt).view(self.forces.shape[0], -1, 3)
        data = self.robot.data
        torch.index_select(data.body_link_pos_w, 1, self.links, out=self.link_pos)
        torch.index_select(data.body_com_vel_w, 1, self.links, out=self.com_vel)
        torch.index_select(data.body_link_quat_w, 1, self.tip_ids, out=self.tip_quat)

    def contact_forces(self) -> torch.Tensor:
        """As `contact_forces`: (num_envs, len(STICK_PARTS), len(ZONES), 3)."""
        per_zone = torch.zeros(*self.forces.shape[:2], self.num_zones, 3, device=self.forces.device)
        return per_zone.index_add_(2, self.zone_of_filter, self.forces)

    def tip_position(self) -> torch.Tensor:
        """As `tip_position`: (num_envs, 2, 3)."""
        return self.link_pos[:, :2]

    def tip_velocity(self) -> torch.Tensor:
        """As `tip_velocity`: (num_envs, 2, 3). Isaac Lab's formula for the velocity of a link
        frame from that of the centre of mass, for the tip links only."""
        velocity = self.com_vel[:, :2]
        return velocity[..., :3] + torch.linalg.cross(velocity[..., 3:], math_utils.quat_apply(self.tip_quat, self.neg_tip_com), dim=-1)

    def stick_gap(self) -> torch.Tensor:
        """Distance between the surfaces of the two sticks, (num_envs,) [m]; below 0 when
        they overlap. Each a capsule of TIP_RADIUS around STICK_LENGTH of the line from the
        tip towards the wrist joint."""
        tip, wrist = self.link_pos[:, :2], self.link_pos[:, 2:4]
        back = wrist - tip
        back = back / back.norm(dim=-1, keepdim=True).clamp(min=1e-6) * STICK_LENGTH  # tip -> other end
        # Closest points of the two lines, each kept on its stick (s, t from 0 at the tip to 1).
        d1, d2, r = back[:, 0], back[:, 1], tip[:, 0] - tip[:, 1]
        b, c, f = (d1 * d2).sum(dim=-1), (d1 * r).sum(dim=-1), (d2 * r).sum(dim=-1)
        a = e = STICK_LENGTH**2
        s = ((b * f - c * e) / (a * e - b * b).clamp(min=1e-9)).clamp(0.0, 1.0)  # parallel sticks: any s does
        t = ((b * s + f) / e).clamp(0.0, 1.0)
        s = ((b * t - c) / a).clamp(0.0, 1.0)
        return (r + d1 * s[:, None] - d2 * t[:, None]).norm(dim=-1) - 2.0 * TIP_RADIUS

    def elbow_swing(self) -> torch.Tensor:
        """As `elbow_swing`."""
        arm = self.link_pos[:, :2] - self.link_pos[:, 4:6]
        return torch.cross(self.com_vel[:, 4:6, 3:] - self.com_vel[:, 6:8, 3:], arm, dim=-1)

    def wrist_swing(self) -> tuple[torch.Tensor, torch.Tensor]:
        """As `wrist_swing`."""
        arm = self.link_pos[:, :2] - self.link_pos[:, 2:4]
        turning = self.com_vel[:, 2:4, 3:] - self.com_vel[:, 4:6, 3:]  # a link turns as its centre of mass does
        return torch.cross(turning, arm, dim=-1), arm / arm.norm(dim=-1, keepdim=True).clamp(min=1e-6)
