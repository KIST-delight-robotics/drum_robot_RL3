"""drum_robot/deploy/policy_graph.py against the training's own code, without the simulator."""
from types import SimpleNamespace

import pytest
import torch

from drum_robot.deploy.conventions import JOINT_USD_DIR, MOTOR_ID
from drum_robot.deploy.policy_graph import INPUTS, OUTPUTS, PolicyGraph, actor_from
from drum_robot.observations.observation import Observation
from drum_robot.observations.observation_cfg import ObservationCfg

A, M, H, W = 9, 8, 10, 8


def setup(seed=0, joint_dir=None):
    g = torch.Generator().manual_seed(seed)
    limits = torch.stack([-1.0 - torch.rand(A, generator=g), 1.0 + torch.rand(A, generator=g)], dim=1)
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(1, A), joint_vel=torch.zeros(1, A),
                                                 joint_pos_limits=limits[None]))
    drum_pos, drum_normal = torch.randn(M, 3, generator=g), torch.randn(M, 3, generator=g)
    cfg = ObservationCfg()
    obs = Observation(cfg, robot, torch.arange(A), 1, drum_pos, drum_normal)
    state = {}  # RSL-RL's layout: actor.0, actor.2, actor.4 linear, ELU between
    for slot, (n, o) in zip((0, 2, 4), [(obs.size, 64), (64, 32), (32, A)]):
        state[f"actor.{slot}.weight"] = torch.randn(o, n, generator=g) * 0.1
        state[f"actor.{slot}.bias"] = torch.randn(o, generator=g) * 0.1
    constants = dict(joint_center=obs.joint_center, joint_half_range=obs.joint_half_range, joint_vel_scale=cfg.joint_vel_scale,
                     drum_pos=drum_pos, drum_normal=drum_normal, max_time=cfg.max_time, time_scale=cfg.time_scale,
                     obs_limit=50.0, start_pos=0.1 * torch.randn(A, generator=g), action_scale=1.0,
                     target_lead=0.5 + torch.rand(A, generator=g), joint_low=limits[:, 0] + 0.1, joint_high=limits[:, 1] - 0.1,
                     joint_dir=torch.ones(A) if joint_dir is None else joint_dir)
    return g, robot, obs, PolicyGraph(actor_from(state), constants), state


def frames(g, robot, obs, steps=13):
    """Push random frames into the training's Observation; returns the raw histories."""
    robot.data.joint_pos[:] = torch.randn(1, A, generator=g)
    robot.data.joint_vel[:] = torch.randn(1, A, generator=g) * 3
    obs.reset(torch.tensor([0]))
    q, qd, act = [robot.data.joint_pos[0].clone()] * H, [robot.data.joint_vel[0].clone()] * H, [torch.zeros(A)] * H
    for _ in range(steps):
        a = torch.randn(1, A, generator=g)
        robot.data.joint_pos[:] = torch.randn(1, A, generator=g)
        robot.data.joint_vel[:] = torch.randn(1, A, generator=g) * 3
        obs.update(a)
        q, qd, act = q[1:] + [robot.data.joint_pos[0].clone()], qd[1:] + [robot.data.joint_vel[0].clone()], act[1:] + [a[0]]
    return torch.stack(q)[None], torch.stack(qd)[None], torch.stack(act)[None]


def window(g):
    drum = torch.zeros(1, W, 2, M)
    idx = torch.randint(-1, M, (W, 2), generator=g)
    for k in range(W):
        for h in range(2):
            if idx[k, h] >= 0:
                drum[0, k, h, idx[k, h]] = 1.0
    time = torch.where(drum.sum(-1) > 0, torch.rand(1, W, 2, generator=g) * 30 - 0.04, torch.zeros(1, W, 2))
    return drum, time, torch.where(drum.sum(-1) > 0, torch.rand(1, W, 2, generator=g), torch.zeros(1, W, 2))


def test_policy_graph_builds_the_training_observation_and_target():
    g, robot, obs, graph, state = setup()
    q, qd, act = frames(g, robot, obs)
    drum, time, intensity = window(g)
    expected = obs.get(drum, time, intensity).clamp(-50.0, 50.0)
    built = graph.observation(q, qd, act, drum, time, intensity)
    assert built.shape == expected.shape and torch.allclose(built, expected, atol=1e-6)
    assert (time > 20).any()  # the cut at max_time is used

    chosen, target = graph(q, qd, act, drum, time, intensity)
    assert torch.allclose(chosen, actor_from(state)(expected), atol=1e-6)
    asked = graph.start_pos + chosen[0]
    now = q[0, -1]
    want = torch.clamp(torch.clamp(asked, now - graph.target_lead, now + graph.target_lead), graph.joint_low, graph.joint_high)
    assert torch.allclose(target[0], want, atol=1e-6)


def test_policy_graph_takes_and_gives_robot_angles():
    sign = torch.tensor([JOINT_USD_DIR[n] for n in MOTOR_ID], dtype=torch.float32)  # any mix of +1 and -1
    assert set(sign.tolist()) == {-1.0, 1.0}
    g, robot, obs, plain, _ = setup(2)
    _, _, _, robot_frame, _ = setup(2, joint_dir=sign)
    q, qd, act = frames(g, robot, obs)
    drum, time, intensity = window(g)
    want_action, want_target = plain(q, qd, act, drum, time, intensity)
    action, target = robot_frame(q * sign, qd * sign, act * sign, drum, time, intensity)
    assert torch.allclose(action, want_action * sign, atol=1e-6) and torch.allclose(target, want_target * sign, atol=1e-6)


def test_policy_graph_exports_to_onnx_with_the_same_outputs(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    sign = torch.tensor([JOINT_USD_DIR[n] for n in MOTOR_ID], dtype=torch.float32)
    g, robot, obs, graph, _ = setup(1, joint_dir=sign)
    q, qd, act = frames(g, robot, obs)
    drum, time, intensity = window(g)
    inputs = (q, qd, act, drum, time, intensity)
    path = tmp_path / "policy.onnx"
    torch.onnx.export(graph, inputs, str(path), input_names=list(INPUTS), output_names=list(OUTPUTS), opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(list(OUTPUTS), {name: x.numpy() for name, x in zip(INPUTS, inputs)})
    with torch.no_grad():
        want = graph(*inputs)
    for a, b in zip(got, want):
        assert abs(torch.from_numpy(a) - b).max() < 1e-5
