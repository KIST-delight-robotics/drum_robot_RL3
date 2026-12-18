"""Observation of the policy: 478 numbers per environment with the default settings.

    joint_pos     10 x 9   joint angle, -1 .. 1 over the joint's range
    joint_vel     10 x 9   joint velocity / joint_vel_scale
    action        10 x 9   action, as the policy gave it
    drum_pos       8 x 3   centre of each playing surface in the robot frame [m]
    drum_normal    8 x 3   normal of each playing surface in the robot frame
    goal_drum      8 x 2 x 8   for each of the next 8 events of each hand: one-hot of the drum
    time_to_event      8 x 2   time to that event, cut at max_time and / time_scale (20 s, 4 s)
    goal_intensity     8 x 2   how hard that note is to be, 0 for no note

The last three hold, for each hand by itself, its next 8 events in time: entry k of the left
hand (slot 0) and entry k of the right (slot 1) are in general at different times. Two
drums at once are in both, at the same time. There is no separate hand index or mask.

They are given by the caller, which knows the score and which hand plays each note; this
file does neither. An event is a note, with its drum and intensity; an entry whose goal_drum
is all zero has no note (a rest, or nothing left), and its intensity is 0. goal_drum tells a
note from no note, as the time to a note can be 0. A note stays until it is answered or
missed, so the time to it is negative while it is late but can still be answered.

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
                 drum_pos: torch.Tensor, drum_normal: torch.Tensor, joint_limits: torch.Tensor | None = None):
        """robot: the articulation. joint_ids: (A,) controlled joints. drum_pos, drum_normal:
        (M, 3) in the robot frame. joint_limits: (A, 2) the ranges the joint angles are
        scaled by; default: the robot's."""
        self.cfg, self.robot, self.joint_ids = cfg, robot, joint_ids
        device = drum_pos.device
        joints, drums = len(joint_ids), drum_pos.shape[0]
        length, events = cfg.history_length, cfg.future_events

        limits = robot.data.joint_pos_limits[0, joint_ids] if joint_limits is None else joint_limits  # (A, 2)
        self.joint_center = 0.5 * (limits[:, 0] + limits[:, 1])
        self.joint_half_range = 0.5 * (limits[:, 1] - limits[:, 0])

        self.joint_pos = History(num_envs, length, joints, device)
        self.joint_vel = History(num_envs, length, joints, device)
        self.action = History(num_envs, length, joints, device)

        # Term -> its columns of the observation, in this order.
        sizes = {
            "joint_pos": length * joints, "joint_vel": length * joints, "action": length * joints,
            "drum_pos": drums * 3, "drum_normal": drums * 3,
            "goal_drum": events * 2 * drums, "time_to_event": events * 2, "goal_intensity": events * 2,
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

    def get(self, goal_drum: torch.Tensor, time_to_event: torch.Tensor, goal_intensity: torch.Tensor) -> torch.Tensor:
        """Observation (N, size). Per hand (last axis but for the drum: 0 left, 1 right) its
        next events: goal_drum (N, events, 2, M) the one-hot of the drum, time_to_event
        (N, events, 2) [s], goal_intensity (N, events, 2); zeros where the hand has no such
        event. The drum and intensity are written as given, the time cut and scaled
        (ObservationCfg.max_time, time_scale). The returned tensor is reused: the next call
        overwrites it."""
        obs, s = self.obs, self.slices
        obs[:, s["joint_pos"]] = self.joint_pos.flat()
        obs[:, s["joint_vel"]] = self.joint_vel.flat()
        obs[:, s["action"]] = self.action.flat()
        obs[:, s["goal_drum"]] = goal_drum.reshape(obs.shape[0], -1)
        time = time_to_event.reshape(obs.shape[0], -1).clamp(max=self.cfg.max_time) / self.cfg.time_scale
        obs[:, s["time_to_event"]] = time
        obs[:, s["goal_intensity"]] = goal_intensity.reshape(obs.shape[0], -1)
        return obs
