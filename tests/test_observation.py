"""Tests of the observation and its history. They do not need the simulator.

    pytest tests/test_observation.py
"""

from types import SimpleNamespace

import torch

from drum_robot.observations.history import History
from drum_robot.observations.observation import Observation
from drum_robot.observations.observation_cfg import ObservationCfg

N, JOINTS, DRUMS = 3, 11, 8
JOINT_IDS = torch.tensor([0, 2, 3, 5, 6, 7, 8, 9, 10])  # 9 controlled joints of 11


def make():
    limits = torch.stack([-torch.arange(1.0, JOINTS + 1), 2 * torch.arange(1.0, JOINTS + 1)], dim=-1)  # joint j: -(j+1) .. 2(j+1)
    data = SimpleNamespace(joint_pos=torch.zeros(N, JOINTS), joint_vel=torch.zeros(N, JOINTS), joint_pos_limits=limits[None].repeat(N, 1, 1))
    robot = SimpleNamespace(data=data)
    drum_pos = torch.arange(DRUMS * 3.0).reshape(DRUMS, 3)
    drum_normal = -torch.arange(DRUMS * 3.0).reshape(DRUMS, 3)
    observation = Observation(ObservationCfg(), robot, JOINT_IDS, N, drum_pos, drum_normal)
    return observation, robot


def no_goal():
    return torch.zeros(N, 4, 2, DRUMS), torch.zeros(N, 4), torch.zeros(N, 4, 2)


def test_history_keeps_the_newest_last():
    history = History(2, 3, 1, "cpu")
    for value in (1.0, 2.0, 3.0, 4.0):
        history.push(torch.full((2, 1), value))
    assert history.flat().tolist() == [[2.0, 3.0, 4.0]] * 2
    history.fill(torch.tensor([1]), torch.tensor([[9.0]]))
    assert history.flat().tolist() == [[2.0, 3.0, 4.0], [9.0, 9.0, 9.0]]


def test_size_and_layout():
    observation, _ = make()
    assert observation.size == 394
    sizes = {name: s.stop - s.start for name, s in observation.slices.items()}
    assert sizes == {"joint_pos": 90, "joint_vel": 90, "action": 90, "drum_pos": 24, "drum_normal": 24,
                     "goal_drum": 64, "time_to_hit": 4, "intensity": 8}
    obs = observation.get(*no_goal())
    assert obs.shape == (N, 394)
    assert obs[0, observation.slices["drum_pos"]].tolist() == list(range(24))
    assert obs[0, observation.slices["drum_normal"]].tolist() == [-float(i) for i in range(24)]


def test_joint_state_is_normalized_and_ordered():
    observation, robot = make()
    s = observation.slices
    robot.data.joint_pos[:] = robot.data.joint_pos_limits[..., 1]  # every joint at its upper limit
    robot.data.joint_vel[:] = 10.0
    observation.reset(torch.arange(N))
    obs = observation.get(*no_goal())
    assert torch.allclose(obs[:, s["joint_pos"]], torch.ones(N, 90))
    assert torch.allclose(obs[:, s["joint_vel"]], torch.full((N, 90), 10.0 / 5.0))
    assert not obs[:, s["action"]].any()
    # One step later: the newest frame is the last 9 numbers of each history.
    robot.data.joint_pos[:] = robot.data.joint_pos_limits[..., 0]
    robot.data.joint_vel[:] = 0.0
    action = torch.arange(9.0).repeat(N, 1)
    observation.update(action)
    obs = observation.get(*no_goal())
    assert torch.allclose(obs[:, s["joint_pos"]][:, -9:], -torch.ones(N, 9)) and torch.allclose(obs[:, s["joint_pos"]][:, :-9], torch.ones(N, 81))
    assert not obs[:, s["joint_vel"]][:, -9:].any()
    assert torch.equal(obs[:, s["action"]][:, -9:], action) and not obs[:, s["action"]][:, :-9].any()


def test_reset_of_one_environment():
    observation, robot = make()
    s = observation.slices
    observation.reset(torch.arange(N))
    for _ in range(3):
        observation.update(torch.ones(N, 9))
    robot.data.joint_pos[1] = robot.data.joint_pos_limits[1, :, 1]
    observation.reset(torch.tensor([1]))
    obs = observation.get(*no_goal())
    assert torch.allclose(obs[1, s["joint_pos"]], torch.ones(90)) and not obs[1, s["action"]].any()
    assert obs[0, s["action"]].sum() == 27 and obs[2, s["action"]].sum() == 27  # 3 frames of 9 ones


def test_goal_is_passed_through():
    observation, _ = make()
    s = observation.slices
    goal, time, intensity = no_goal()
    goal[0, 0, 0, 0] = goal[0, 1, 0, 5] = goal[0, 1, 1, 7] = 1.0  # hit time, hand, drum
    time[0] = torch.tensor([0.1, 0.5, 2.9, 0.0])
    intensity[0] = torch.tensor([[0.4, 0.0], [0.6, 0.8], [1.0, 1.0], [0.0, 0.0]])
    obs = observation.get(goal, time, intensity)
    assert torch.equal(obs[0, s["goal_drum"]].reshape(4, 2, DRUMS), goal[0])
    assert torch.equal(obs[0, s["time_to_hit"]], time[0])  # seconds, not cut
    assert torch.equal(obs[0, s["intensity"]], intensity[0].reshape(-1))
    assert not obs[1, s["goal_drum"]].any() and not obs[1, s["time_to_hit"]].any() and not obs[1, s["intensity"]].any()
