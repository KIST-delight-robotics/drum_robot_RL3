"""Tests of the drum environment. Isaac Sim allows one simulation per process, so all
tests share one environment.

    pytest tests/test_env.py
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import math

import pytest
import torch

from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import REPEAT_SCORE_CFG, DrumEnvCfg
from drum_robot.sensors.contact_cfg import ZONES
from drum_robot.state import stick_state

NUM_ENVS = 4
EPISODE_STEPS = 80

# Left stick over the centre of the snare (shoulder_1, shoulder_2, elbow, wrist [rad]); the
# wrist 0.3 rad further down than the pose with the tip 5 cm above the drum.
SNARE_STRIKE = {"left_shoulder_1": -1.212, "left_shoulder_2": -0.642, "left_elbow": 1.637, "left_wrist": -0.227 + 0.3}
STRIKE_STEPS = 60  # policy steps: the arm first has to travel there from the start pose


@pytest.fixture(scope="module")
def env():
    # One repeated drum: every environment has the same hit times, which the tests count on.
    cfg = DrumEnvCfg(num_envs=NUM_ENVS, score=REPEAT_SCORE_CFG)
    cfg.episode_length_s = EPISODE_STEPS * cfg.decimation * cfg.sim.dt
    environment = DrumEnv(cfg)
    yield environment
    environment.close()


def zero(env):
    return torch.zeros(env.num_envs, env.num_actions, device=env.device)


def test_sizes(env):
    assert env.num_envs == NUM_ENVS and env.num_actions == 9
    assert env.policy_dt == pytest.approx(0.010) and env.max_episode_steps == EPISODE_STEPS
    assert env.events["hit"].shape == (env.cfg.decimation, NUM_ENVS, 2, len(ZONES))
    assert env.events["physics_step"].shape == (env.cfg.decimation, NUM_ENVS)
    assert env.hits_per_drum().shape == (env.cfg.decimation, NUM_ENVS, 2, 8)


def test_target_lead_from_the_motors(env):
    for i, name in enumerate(env.joint_names):
        actuator = next(a for a in env.robot.actuators.values() if name in a.joint_names)
        assert env.max_lead[i].item() == pytest.approx(actuator.cfg.effort_limit_sim / actuator.cfg.stiffness)


def test_start_pose_is_inside_the_joint_limits(env):
    pose = env.default_joint_pos[:, env.joint_ids]
    assert (pose > env.joint_low).all() and (pose < env.joint_high).all()
    assert (env.joint_high - env.joint_low < 3.5).all()  # the real limits, not the +-180 deg of the original file


def test_reset_gives_the_default_pose(env):
    env.reset()
    assert torch.allclose(env.robot.data.joint_pos, env.default_joint_pos, atol=1e-6)
    assert not env.robot.data.joint_vel.any()
    assert not env.episode_step.any() and not env.actions.any()


def test_zero_action_holds_the_default_pose_without_contact(env):
    env.reset()
    for _ in range(20):
        env.step(zero(env))
        assert not env.events["tip_onset"].any() and not env.events["body_touch"].any()
    error = (env.robot.data.joint_pos - env.default_joint_pos)[:, env.joint_ids].abs().max().item()
    assert error < 0.02


def test_action_sets_the_joint_target(env):
    env.reset()
    # A small action goes through unchanged.
    action = 0.05 * torch.randn(env.num_envs, env.num_actions, device=env.device)
    env.step(action)
    expected = env.default_joint_pos[:, env.joint_ids] + env.action_scale * action
    assert torch.allclose(env.joint_target[:, env.joint_ids], expected)
    # A large one is held within the lead of the measured angle, and within the limits.
    env.reset()
    measured = env.robot.data.joint_pos[:, env.joint_ids].clone()
    env.step(torch.full_like(action, 3.0))
    target = env.joint_target[:, env.joint_ids]
    assert torch.allclose(target, torch.minimum(measured + env.max_lead, env.joint_high))
    untouched = [j for j in range(env.robot.num_joints) if j not in env.joint_ids.tolist()]
    assert torch.equal(env.joint_target[:, untouched], env.default_joint_pos[:, untouched])


def test_strike_is_recorded_once_per_physics_step(env):
    env.reset()
    action = zero(env)
    for name, angle in SNARE_STRIKE.items():
        i = env.joint_names.index(name)
        action[:, i] = (angle - env.default_joint_pos[0, env.joint_ids[i]]) / env.action_scale
    snare = ZONES.index(("snare", "center"))
    counted, buffered, steps = env.detector.hit_count.clone(), 0, []
    for _ in range(STRIKE_STEPS):
        env.step(action)
        buffered += int(env.events["hit"].sum())
        steps.append(env.events["physics_step"][:, 0].clone())
        assert int(env.events["hit"].sum()) == int(env.hits_per_drum().sum())
        assert not env.events["hit"][:, :, 1].any()  # the right stick did not move
        hit = env.events["hit"][:, :, 0, snare]
        assert torch.equal(env.events["hit_speed"][:, :, 0, snare] > 0, hit | env.events["off_center"][:, :, 0, snare])
    assert buffered == int((env.detector.hit_count - counted).sum()) > 0
    assert int(env.detector.hit_count[:, 0, snare].min()) > 0  # every environment hit the snare
    assert torch.equal(torch.cat(steps), torch.arange(1, STRIKE_STEPS * env.cfg.decimation + 1, device=env.device))


def test_force_history_matches_the_sensors(env):
    history = env.contact_force_history()
    assert history.shape[:3] == (env.cfg.decimation, env.num_envs, 4)
    now = stick_state.contact_forces(env.scene)
    zones = torch.zeros_like(now).index_add_(2, stick_state._zone_of_filter[now.device], history[-1])  # colliders -> zones
    assert torch.equal(zones, now)


def test_reset_of_one_environment_leaves_the_others(env):
    env.reset()
    start_tip = stick_state.tip_position(env.robot, env.tip_ids).clone()
    torch.manual_seed(0)
    for _ in range(8):
        env.step(0.5 * torch.randn(env.num_envs, env.num_actions, device=env.device))
    before, steps, counts = env.robot.data.joint_pos.clone(), env.episode_step.clone(), env.detector.hit_count.clone()
    env.reset(torch.tensor([1], device=env.device))
    assert torch.allclose(env.robot.data.joint_pos[1], env.default_joint_pos[1], atol=1e-6)
    assert torch.allclose(stick_state.tip_position(env.robot, env.tip_ids)[1], start_tip[1], atol=1e-4)
    assert env.episode_step[1] == 0 and not env.detector.hit_count[1].any()
    keep = [0, 2, 3]
    assert torch.equal(env.robot.data.joint_pos[keep], before[keep])
    assert torch.equal(env.episode_step[keep], steps[keep]) and torch.equal(env.detector.hit_count[keep], counts[keep])


def test_time_limit_truncates_and_resets(env):
    env.reset()
    env.step(zero(env))
    env.reset(torch.tensor([0], device=env.device))  # environment 0 is now one step behind
    for k in range(2, EPISODE_STEPS + 2):
        terminated, truncated = env.step(zero(env))
        assert not terminated.any()
        due = [k == EPISODE_STEPS + 1] + [k == EPISODE_STEPS] * (NUM_ENVS - 1)
        assert truncated.tolist() == due
        if truncated.any():
            assert not env.episode_step[truncated].any()
            assert torch.allclose(env.robot.data.joint_pos[truncated], env.default_joint_pos[truncated], atol=1e-6)


def test_observation_follows_the_robot(env):
    env.reset()
    s = env.observation.slices
    assert env.obs.shape == (NUM_ENVS, 394) and env.num_obs == 394
    pose = (env.default_joint_pos[:, env.joint_ids] - env.observation.joint_center) / env.observation.joint_half_range
    assert torch.allclose(env.obs[:, s["joint_pos"]], pose.repeat(1, 10), atol=1e-5)  # the start pose in every frame
    assert not env.obs[:, s["joint_vel"]].any() and not env.obs[:, s["action"]].any()
    snare = env.obs[0, s["drum_pos"]][:3]
    assert torch.allclose(snare, torch.tensor([-0.125, 0.361, -0.480], device=env.device), atol=0.05)  # robot frame, not world
    action = 0.1 * torch.ones(env.num_envs, env.num_actions, device=env.device)
    env.step(action)
    assert torch.equal(env.obs[:, s["action"]][:, -9:], action) and not env.obs[:, s["action"]][:, :-9].any()
    assert not torch.allclose(env.obs[:, s["joint_pos"]][:, -9:], pose, atol=1e-5)  # the newest frame moved
    assert torch.allclose(env.obs[:, s["joint_pos"]][:, :9], pose, atol=1e-5)  # the oldest did not


def test_observation_shows_the_score(env):
    env.reset()
    s = env.observation.slices
    assert int(env.score.score_length.min()) == env.cfg.score.num_hits
    first = env.score.drum_ids[:, 0]  # (N, 2) the drum of each hand at the first hit time, -1 = none
    goal = env.obs[:, s["goal_drum"]].reshape(NUM_ENVS, 4, 2, 8)
    assert torch.equal(goal[:, 0].sum(dim=-1), (first >= 0).float())
    assert torch.equal(goal[:, 0].argmax(dim=-1)[first >= 0], first[first >= 0]) and (goal.sum(dim=(2, 3)) >= 1).all()
    # The score was given the tips of the start pose, for its hand rules.
    tips = stick_state.tip_position(env.robot, env.tip_ids)[0] - env.scene.env_origins[0]
    assert torch.allclose(env.score.hand_pos, tips, atol=1e-3) and tips[0, 0] < tips[1, 0]  # the left tip at the lower x
    # The drums in the same frame as the tips: the distances of the hand rules are the real ones.
    drums = env.detector.drum_pos[0] - env.scene.env_origins[0]
    assert torch.allclose(env.score.hands["start_distance"], torch.cdist(tips, drums), atol=1e-3)
    assert torch.allclose(env.score.hands["distance"], torch.cdist(drums, drums), atol=1e-6)
    assert torch.equal(env.score.hands["x"], drums[:, 0])
    assert torch.allclose(env.obs[:, s["time_to_hit"]][:, 0], torch.full((NUM_ENVS,), 0.5, device=env.device))
    env.step(zero(env))
    assert torch.allclose(env.obs[:, s["time_to_hit"]][:, 0], torch.full((NUM_ENVS,), 0.49, device=env.device))
    # A new score for environment 2 only. With hit times at fixed intervals every score has
    # the same times, so the old scores are marked to tell them from a new one.
    env.score.hit_ticks[:, 0] = 7
    env.reset(torch.tensor([2], device=env.device))
    assert env.score.hit_ticks[:, 0].tolist() == [7, 7, env.score.lead_ticks, 7]


def test_default_episode_does_not_cut_the_score():
    cfg = DrumEnvCfg()
    assert cfg.episode_length_s is None or cfg.episode_length_s >= cfg.score.max_duration_s()


def test_end_of_the_score_terminates_that_environment(env):
    env.reset()
    env.score.end_tick[1] = 3 * env.cfg.decimation  # environment 1: the score is over after 3 policy steps
    env.score.hit_ticks[:, 0] = 7  # marks the old scores (see test_observation_shows_the_score)
    for k in range(1, 4):
        terminated, truncated = env.step(zero(env))
        assert terminated.tolist() == [False, k == 3, False, False] and not truncated.any()
    assert env.episode_step.tolist() == [3, 0, 3, 3]
    assert env.score.hit_ticks[:, 0].tolist() == [7, env.score.lead_ticks, 7, 7]  # a new score for environment 1 only
    assert int(env.score.end_tick[1]) >= 5500  # of full length again


def test_score_end_at_the_time_limit_is_terminated_only(env):
    env.reset()
    env.score.end_tick[0] = EPISODE_STEPS * env.cfg.decimation  # environment 0: the score ends at the time limit
    for _ in range(EPISODE_STEPS):
        terminated, truncated = env.step(zero(env))
    assert terminated.tolist() == [True, False, False, False]
    assert truncated.tolist() == [False, True, True, True]


def test_strike_is_matched_with_the_score(env):
    env.reset()
    snare = 0  # index of the snare in DRUMS
    ids = env.all_envs
    # The left stick reaches the snare about 0.2 s after the start (check_env.py): ask for it then.
    env.score.set(ids, torch.full((NUM_ENVS, 1), 200, device=env.device), torch.tensor([[[snare, -1]]], device=env.device).repeat(NUM_ENVS, 1, 1),
                  torch.tensor([[[0.5, 0.0]]], device=env.device).repeat(NUM_ENVS, 1, 1))
    action = zero(env)
    for name, angle in SNARE_STRIKE.items():
        i = env.joint_names.index(name)
        action[:, i] = (angle - env.default_joint_pos[0, env.joint_ids[i]]) / env.action_scale
    correct, wrong, missed = 0, 0, 0
    for _ in range(STRIKE_STEPS):
        terminated, _ = env.step(action)
        assert not terminated.any()
        correct, wrong, missed = correct + env.matcher.correct_count, wrong + env.matcher.wrong_count, missed + env.matcher.missed_count
    assert correct.tolist() == [1] * NUM_ENVS and not missed.any()
    assert (wrong >= 1).all()  # the stick is held down and bounces: every further hit is a wrong one
    m = env.matcher
    assert m.target_matched[:, 0, 0].all() and (m.stick[:, 0, 0] == 0).all() and (m.hit_speed[:, 0, 0] > 1.0).all()
    assert (m.timing_error()[:, 0, 0].abs() <= 50).all()


def test_reward_and_metrics(env):
    env.reset()
    env.metrics()  # clears what earlier tests left
    total = torch.zeros(NUM_ENVS, device=env.device)
    for step in range(EPISODE_STEPS):
        env.step(0.1 * torch.ones(NUM_ENVS, env.num_actions, device=env.device) * ((step + 1) % 2))
        assert env.rew.shape == (NUM_ENVS,) and torch.allclose(env.rew, sum(env.reward.terms.values()))
        total += env.rew
        if step == 0:
            assert torch.allclose(env.reward.terms["action_rate"], torch.full((NUM_ENVS,), -0.01 * 9 * 0.01, device=env.device))
            assert (env.reward.terms["proximity"] > 0).all()  # a target is pending from the start
    # The time limit ended every episode at the last step: they are in the metrics now.
    assert (env.episode_step == 0).all() and all((value == 0).all() for value in env.episode_sums.values())
    metrics = env.metrics()
    assert metrics["episodes"] == NUM_ENVS and metrics["reward/total"] == pytest.approx(total.mean().item(), rel=1e-4)
    assert metrics["reward/total"] == pytest.approx(sum(metrics[f"reward/{name}"] for name in env.reward.terms), rel=1e-4)
    assert metrics["recall"] == 0.0 and math.isnan(metrics["timing_mae_ms"])  # the first target was missed, none hit
    assert 0.0 <= metrics["saturation"] <= 1.0 and metrics["resting"] == 0.0
    assert env.metrics()["episodes"] == 0  # cleared


def test_score_settings(env):
    # The first training plays every kind of score with the same share, at 100 BPM.
    first = DrumEnvCfg().score
    assert set(first.kind_weights) == {"repeat", "rudiment", "groove", "groove_fill", "syncopation", "random"}
    assert set(first.kind_weights.values()) == {1.0} and first.bpm_range == (100, 100) and first.quarter_note_probability == 0.5
    assert first.intensity_range == (0.5, 0.5) and first.interval_s == (0.3, 0.6) and (first.max_hits, first.num_hits) == (32, 16)
    assert first.max_duration_s() == pytest.approx(0.5 + 31 * 0.3 + 0.5)
    # The tests use one repeated drum.
    env.reset()
    score = env.score
    assert env.cfg.score.kind_weights == {"repeat": 1.0}
    expected = 500 + 600 * torch.arange(16, device=env.device)  # 16 hits 0.6 s apart from 0.5 s on
    assert (score.hit_ticks[:, :16] == expected).all() and (score.score_length == 16).all() and (score.end_tick == 10000).all()
    drums = score.drum_ids[:, :16]  # (N, 16, 2) per hand
    drum = drums.amax(dim=-1)
    assert ((drums >= 0).sum(dim=-1) == 1).all() and (drum == drum[:, :1]).all()  # one drum per score, one hand per hit
    assert ((score.intensity[:, :16] == 0.5) == (drums >= 0)).all()

