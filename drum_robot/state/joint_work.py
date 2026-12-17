"""Mechanical work of the joints of the action, added up over the physics steps of a policy step.

    work = sum over the physics steps of |torque * joint velocity| * physics step   [J]

The torque is Isaac Lab's `applied_torque`. For the arm and wrist (explicit DC motor
models) it is the torque given to PhysX, cut at the torque-speed curve (and the wrist's
power limit). For the waist
(PhysX solves the position control itself) it is an estimate, stiffness * position error
+ damping * velocity error cut at the effort limit, and not what PhysX applied. It is made in
`write_data_to_sim` from the joint state before the physics step, so `read` is called
right after it and takes the velocity of that same moment. Holding still against a load
costs nothing here: this is the work of moving, not the power the motors draw.
"""

import torch

from isaaclab.assets import Articulation

# At or above this share of the effort limit (the peak torque) the torque counts as limited.
# Below it, a DC motor model's torque-speed curve and power limit are not counted.
LIMITED = 0.999


class JointWork:
    def __init__(self, robot: Articulation, joint_ids: torch.Tensor, physics_dt: float):
        """joint_ids: (A,) the joints of the action."""
        self.robot, self.joint_ids, self.dt = robot, joint_ids, physics_dt
        self.limit = LIMITED * robot.data.joint_effort_limits[:, joint_ids]  # (N, A) [N m]
        self.torque = torch.zeros_like(self.limit)  # of the physics step about to run
        self.velocity = torch.zeros_like(self.limit)
        self.work = torch.zeros_like(self.limit)  # (N, A) [J] of the policy step so far
        self.limited = torch.zeros_like(self.limit)  # (N, A) physics steps of it at the effort limit

    def begin(self):
        """Start of a policy step."""
        self.work.zero_()
        self.limited.zero_()

    def read(self):
        """After `write_data_to_sim`, before the physics step. No operation reads back from the GPU."""
        torch.index_select(self.robot.data.applied_torque, 1, self.joint_ids, out=self.torque)
        torch.index_select(self.robot.data.joint_vel, 1, self.joint_ids, out=self.velocity)

    def add(self):
        """Add what `read` took. Recorded in the CUDA graph of the step: in place only."""
        self.work += (self.torque * self.velocity).abs() * self.dt
        self.limited += self.torque.abs() >= self.limit
