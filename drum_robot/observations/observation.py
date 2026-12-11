"""Observation of the policy: 394 numbers per environment with the default settings.

    joint_pos     10 x 9   joint angle, -1 .. 1 over the joint's range
    joint_vel     10 x 9   joint velocity / joint_vel_scale
    action        10 x 9   action, as the policy gave it
    drum_pos       8 x 3   centre of each playing surface in the robot frame [m]
    drum_normal    8 x 3   normal of each playing surface in the robot frame
    goal_drum  4 x 2 x 8   for each of the next hit times and each hand: one-hot of the
                           drum that hand is to hit, all zeros if it has no hit then
    time_to_hit        4   time to each of the next hit times [s], the same for both hands
    intensity      4 x 2   how hard that hand is to hit, 0 if it has no hit then

A slot of goal_drum and of intensity is a hand: slot 0 the left hand, slot 1 the right.
One hit by the right hand fills slot 1 only; two drums at once fill the slot of the hand
each drum is given to, whatever their drum indices. The next hit times are those of the
whole score, not of each hand: at a hit time one of the two slots can be empty. There is no
separate hand index or mask.

The last three are given by the caller, which knows the score and gives each hit to a hand;
this file does neither. A hit time that does not exist (the score has ended) is all zeros
in the three of them.

The three histories hold the last 10 policy steps, oldest first. A frame is the joint state
at the end of a policy step with the action of that step, which is the previous action when
the policy decides next. The robot frame has its origin at the waist joint (x right,
y forward, z up) and does not turn with the waist.

Joint angles and velocities are read from the simulation as they are. The real robot's
encoder resolution and its wrists without velocity feedback are not imitated yet. The
stick tips are not observed.
"""

import torch

from drum_robot.observations.history import History
from drum_robot.observations.observation_cfg import ObservationCfg


class Observation:
    def __init__(self, cfg: ObservationCfg, robot, joint_ids: torch.Tensor, num_envs: int,
                 drum_pos: torch.Tensor, drum_normal: torch.Tensor):
        """robot: the articulation. joint_ids: (A,) controlled joints. drum_pos, drum_normal:
        (M, 3) in the robot frame."""
        self.cfg, self.robot, self.joint_ids = cfg, robot, joint_ids
        device = drum_pos.device
        joints, drums = len(joint_ids), drum_pos.shape[0]
        length, hits = cfg.history_length, cfg.future_hits

        limits = robot.data.joint_pos_limits[0, joint_ids]  # (A, 2)
        self.joint_center = 0.5 * (limits[:, 0] + limits[:, 1])
        self.joint_half_range = 0.5 * (limits[:, 1] - limits[:, 0])

        self.joint_pos = History(num_envs, length, joints, device)
        self.joint_vel = History(num_envs, length, joints, device)
        self.action = History(num_envs, length, joints, device)

        # Term -> its columns of the observation, in this order.
        sizes = {
            "joint_pos": length * joints, "joint_vel": length * joints, "action": length * joints,
            "drum_pos": drums * 3, "drum_normal": drums * 3,
            "goal_drum": hits * 2 * drums, "time_to_hit": hits, "intensity": hits * 2,
        }
        self.slices, start = {}, 0
        for name, size in sizes.items():
            self.slices[name] = slice(start, start + size)
            start += size
        self.size = start

        self.obs = torch.zeros(num_envs, self.size, device=device)
        # The drums do not move: written once.
        self.obs[:, self.slices["drum_pos"]] = drum_pos.reshape(-1)
        self.obs[:, self.slices["drum_normal"]] = drum_normal.reshape(-1)

    def _joint_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        position = (self.robot.data.joint_pos[:, self.joint_ids] - self.joint_center) / self.joint_half_range
        velocity = self.robot.data.joint_vel[:, self.joint_ids] / self.cfg.joint_vel_scale
        return position, velocity

    def reset(self, env_ids: torch.Tensor):
        """Start the history of the given environments from the joint state they are in now,
        with no action."""
        position, velocity = self._joint_state()
        self.joint_pos.fill(env_ids, position[env_ids])
        self.joint_vel.fill(env_ids, velocity[env_ids])
        self.action.buffer[env_ids] = 0.0

    def update(self, actions: torch.Tensor):
        """Add the frame of the policy step that just ended. actions: (N, A) of that step."""
        position, velocity = self._joint_state()
        self.joint_pos.push(position)
        self.joint_vel.push(velocity)
        self.action.push(actions)

    def get(self, goal_drum: torch.Tensor, time_to_hit: torch.Tensor, intensity: torch.Tensor) -> torch.Tensor:
        """Observation (N, size). goal_drum: (N, hits, 2, M), per hit time and hand (0 left,
        1 right) the one-hot of the hand's drum, zeros if the hand has no hit. time_to_hit:
        (N, hits) [s]. intensity: (N, hits, 2), per hit time and hand, 0 if the hand has no
        hit. They are written as given: the hands are assigned by the caller. The returned
        tensor is reused: the next call overwrites it."""
        obs, s = self.obs, self.slices
        obs[:, s["joint_pos"]] = self.joint_pos.flat()
        obs[:, s["joint_vel"]] = self.joint_vel.flat()
        obs[:, s["action"]] = self.action.flat()
        obs[:, s["goal_drum"]] = goal_drum.reshape(obs.shape[0], -1)
        obs[:, s["time_to_hit"]] = time_to_hit
        obs[:, s["intensity"]] = intensity.reshape(obs.shape[0], -1)
        return obs
