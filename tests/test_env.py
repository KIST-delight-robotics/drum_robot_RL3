"""Tests of the drum environment. Isaac Sim allows one simulation per process, so all
tests share one environment.

    pytest tests/test_env.py
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import math

import pytest
import torch

from isaaclab.actuators import DCMotor, ImplicitActuator
from isaaclab.utils.types import ArticulationActions

from drum_robot.actuators import dc_motor
from drum_robot.actuators.motor_cfg import MAXON_GPX22HP
from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import REPEAT_SCORE_CFG, DrumEnvCfg
from drum_robot.instruments.drum_cfg import DRUMS
from drum_robot.sensors.contact_cfg import ZONES
from drum_robot.tasks.hit_detector import HitDetector
from drum_robot.state import stick_state

NUM_ENVS = 4
EPISODE_STEPS = 80

# Left stick over the centre of the snare (shoulder_1, shoulder_2, elbow, wrist [rad]); the
# elbow 0.15 rad further open than the pose with the tip 5 cm above the drum. Not the wrist:
# it may not bend the stick down (robot_cfg.JOINT_LIMITS_DEG), and -0.227 is 13 deg up.
SNARE_STRIKE = {"left_shoulder_1": -1.212, "left_shoulder_2": -0.642, "left_elbow": 1.637 - 0.15, "left_wrist": -0.227}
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
        group, actuator = next((g, a) for g, a in env.robot.actuators.items() if name in a.joint_names)
        if group in env.cfg.target_lead_full_range:
            expected = dc_motor.full_range_lead(actuator.cfg)
        else:
            expected = env.cfg.target_lead_scale.get(group, 1.0) * actuator.cfg.effort_limit_sim / actuator.cfg.stiffness
        assert env.max_lead[i].item() == pytest.approx(expected, rel=1e-6)
    assert env.max_lead[env.joint_names.index("left_wrist")].item() == pytest.approx(0.966, abs=0.005)
    assert env.max_lead[env.joint_names.index("left_elbow")].item() == pytest.approx(3 * 24.8 / 80)


def test_full_range_lead_meets_the_wrist_limit_and_stays_above_it():
    cfg = MAXON_GPX22HP
    lead = dc_motor.full_range_lead(cfg)
    speed = torch.linspace(0.0, cfg.velocity_limit_sim, 3001, dtype=torch.float64)
    margin = cfg.stiffness * lead - cfg.damping * speed - dc_motor.torque_limit(cfg, speed)
    assert margin.min().item() == pytest.approx(0.0, abs=1e-6)


def test_motor_models(env):
    assert type(env.robot.actuators["arm"]) is DCMotor
    assert isinstance(env.robot.actuators["wrist"], dc_motor.PowerLimitedDCMotor)
    assert isinstance(env.robot.actuators["waist"], ImplicitActuator)
    wrist = env.robot.actuators["wrist"].cfg
    assert (wrist.effort_limit, wrist.effort_limit_sim, wrist.power_limit) == (2.4, 2.4, 40.0)
    assert env.cfg.target_lead_scale == {"arm": 3.0} and env.cfg.target_lead_full_range == ["wrist"]


def wrist_torque(speeds, targets, model=None):
    """Torque of a wrist motor of its own, one joint per (speed, target), from angle 0."""
    cfg = MAXON_GPX22HP.replace(joint_names_expr=[".*"])
    model = model or dc_motor.PowerLimitedDCMotor
    n = len(speeds)
    motor = model(cfg, joint_names=[f"j{i}" for i in range(n)], joint_ids=slice(None), num_envs=1, device="cpu",
                  stiffness=cfg.stiffness, damping=cfg.damping, armature=cfg.armature,
                  effort_limit=cfg.effort_limit, velocity_limit=cfg.velocity_limit)
    zeros = torch.zeros(1, n)
    action = ArticulationActions(joint_positions=torch.tensor([targets], dtype=torch.float32), joint_velocities=zeros.clone(),
                                 joint_efforts=zeros.clone())
    motor.compute(action, zeros.clone(), torch.tensor([speeds], dtype=torch.float32))
    return motor.applied_effort[0]


# speed [rad/s], target [rad] (+-5 asks for far more than the motor gives), torque [N m]
WRIST_CASES = [
    (0.0, 5.0, 2.4), (0.0, -5.0, -2.4),  # at rest: the intermittent torque, no division by zero
    (0.0, 0.1, 1.06),  # at rest, a small ask passes
    (5.0, 5.0, 2.4), (5.0, -5.0, -2.4),  # slow, driving and braking: the torque limit
    (20.0, 5.0, 2.0), (20.0, -5.0, -2.0),  # 40 W at 20 rad/s, driving and braking
    (-20.0, -5.0, -2.0), (-20.0, 5.0, 2.0),  # the other way round
    (27.0, 5.0, 0.816), (27.0, -5.0, -1.481),  # fast: driving on the curve, braking at 40 W
    (-27.0, -5.0, -0.816), (-27.0, 5.0, 1.481),
]


def test_wrist_torque_at_rest_slow_and_fast_both_ways():
    speeds, targets, expected = zip(*WRIST_CASES)
    torque = wrist_torque(list(speeds), list(targets))
    assert torque.tolist() == pytest.approx(list(expected), abs=2e-3)


def test_wrist_power_cut_keeps_the_dc_motor_limits():
    speeds = torch.linspace(-29.9, 29.9, 239).tolist()
    for target in (5.0, -5.0, 0.3, -0.3):
        powered = wrist_torque(speeds, [target] * len(speeds))
        plain = wrist_torque(speeds, [target] * len(speeds), model=DCMotor)
        speed = torch.tensor(speeds)
        assert ((powered * speed).abs() <= 40.0 + 1e-3).all()
        assert (powered.abs() <= 2.4 + 1e-6).all() and (powered.abs() <= plain.abs() + 1e-6).all()
        assert torch.equal(torch.sign(powered[powered != 0]), torch.sign(plain[powered != 0]))
        within = (plain * speed).abs() <= 40.0
        assert torch.allclose(powered[within], plain[within])


def test_wrists_do_not_bend_the_stick_down(env):
    for name, (low, high) in {"left_wrist": (-100.0, -10.0), "right_wrist": (10.0, 100.0)}.items():
        i = env.joint_names.index(name)
        assert env.joint_low[i].item() == pytest.approx(math.radians(low), abs=1e-4)
        assert env.joint_high[i].item() == pytest.approx(math.radians(high), abs=1e-4)
        joint = env.robot.find_joints(name)[0][0]
        assert torch.allclose(env.robot.data.joint_pos_limits[:, joint], torch.tensor([math.radians(low), math.radians(high)], device=env.device))
    # The observation still scales by the ranges of the USD file (-100..90, -90..100 deg).
    i = env.joint_names.index("left_wrist")
    assert env.observation.joint_half_range[i].item() == pytest.approx(math.radians(95.0), abs=1e-4)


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
    assert env.obs.shape == (NUM_ENVS, 478) and env.num_obs == 478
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
    goal = env.obs[:, s["goal_drum"]].reshape(NUM_ENVS, 8, 2, 8)
    # A hand that plays the first hit time has it as its first hit.
    assert torch.equal(goal[:, 0].argmax(dim=-1)[first >= 0], first[first >= 0]) and (goal[:, 0].sum(dim=-1)[first >= 0] == 1).all()
    # The score was given the tips of the start pose, for its hand rules.
    tips = stick_state.tip_position(env.robot, env.tip_ids)[0] - env.scene.env_origins[0]
    assert torch.allclose(env.score.hand_pos, tips, atol=1e-3) and tips[0, 0] < tips[1, 0]  # the left tip at the lower x
    # The drums in the same frame as the tips: the distances of the hand rules are the real ones.
    drums = env.detector.drum_pos[0] - env.scene.env_origins[0]
    assert torch.allclose(env.score.hands["start_distance"], torch.cdist(tips, drums), atol=1e-3)
    assert torch.allclose(env.score.hands["distance"], torch.cdist(drums, drums), atol=1e-6)
    assert torch.equal(env.score.hands["x"], drums[:, 0])
    # The first hit of the score is the first hit of one hand at least, 0.5 s ahead.
    time = env.obs[:, s["time_to_event"]].reshape(NUM_ENVS, 8, 2) * 4  # back to seconds
    assert torch.allclose(time[:, 0][first >= 0], torch.tensor(0.5, device=env.device))
    env.step(zero(env))
    time = env.obs[:, s["time_to_event"]].reshape(NUM_ENVS, 8, 2) * 4
    assert torch.allclose(time[:, 0][first >= 0], torch.tensor(0.49, device=env.device))
    # A new score for environment 2 only. With hit times at fixed intervals every score has
    # the same times, so the old scores are marked to tell them from a new one.
    env.score.hit_ticks[:, 0] = 7
    env.reset(torch.tensor([2], device=env.device))
    assert env.score.hit_ticks[:, 0].tolist() == [7, 7, env.score.parts[0].lead_ticks, 7]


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
    assert env.score.hit_ticks[:, 0].tolist() == [7, env.score.parts[0].lead_ticks, 7, 7]  # a new score for environment 1 only
    assert int(env.score.end_tick[1]) >= 5500  # of full length again


def test_score_end_at_the_time_limit_is_terminated_only(env):
    env.reset()
    env.score.end_tick[0] = EPISODE_STEPS * env.cfg.decimation  # environment 0: the score ends at the time limit
    for _ in range(EPISODE_STEPS):
        terminated, truncated = env.step(zero(env))
    assert terminated.tolist() == [True, False, False, False]
    assert truncated.tolist() == [False, True, True, True]


def first_snare_tick(env, action, snare):
    """Physics step at which the left stick first hits the snare under `action`, from a reset."""
    env.reset()
    zones = [z for z, (name, _) in enumerate(ZONES) if name == "snare"]
    for step in range(STRIKE_STEPS):
        env.step(action)
        hit = env.events["hit"][:, :, 0][..., zones].any(dim=-1).any(dim=1)  # (D,) any environment
        if hit.any():
            return step * env.cfg.decimation + int(hit.nonzero()[0])
    raise AssertionError("the left stick did not reach the snare")


def test_strike_is_matched_with_the_score(env):
    snare = 0  # index of the snare in DRUMS
    ids = env.all_envs
    action = zero(env)
    for name, angle in SNARE_STRIKE.items():
        i = env.joint_names.index(name)
        action[:, i] = (angle - env.default_joint_pos[0, env.joint_ids[i]]) / env.action_scale
    # Ask for the snare when the stick gets there (it depends on the motors), from the start again.
    # A second hit long after keeps the score from ending during the strike.
    tick = first_snare_tick(env, action, snare)
    env.reset()
    env.score.set(ids, torch.tensor([[tick, 5000]], device=env.device).repeat(NUM_ENVS, 1),
                  torch.tensor([[[snare, -1], [snare, -1]]], device=env.device).repeat(NUM_ENVS, 1, 1),
                  torch.tensor([[[0.5, 0.0], [0.5, 0.0]]], device=env.device).repeat(NUM_ENVS, 1, 1))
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
            # Each joint at -0.002 to -0.01 by its hand's w_idle (the waist by the less idle hand); every action changed by 0.1.
            w_idle, hands = env.reward.phase.segments["idle"], env.reward.hand_joints.float()
            idle = w_idle @ hands + w_idle.amin(dim=1, keepdim=True) * (hands.sum(dim=0) == 0)
            expected = ((-0.002 - 0.008 * idle) * 0.01).sum(dim=1)
            assert torch.allclose(env.reward.terms["action_rate"], expected) and (expected < -0.002 * 9 * 0.01 + 1e-9).all()
            assert (env.score.next_drum[:, 0] >= 0).any(dim=-1).all()  # a target is pending from the start
    # The time limit ended every episode at the last step: they are in the metrics now.
    assert (env.episode_step == 0).all() and all((value == 0).all() for value in env.episode_sums.values())
    metrics = env.metrics()
    assert metrics["episodes"] == NUM_ENVS and metrics["reward/total"] == pytest.approx(total.mean().item(), rel=1e-4)
    assert metrics["reward/total"] == pytest.approx(sum(metrics[f"reward/{name}"] for name in env.reward.terms), rel=1e-4)
    assert metrics["shaping_scale"] == 1.0 and metrics["reward/total"] == pytest.approx(metrics["reward/task"] + metrics["reward/shaping"], rel=1e-4)
    assert metrics["reward/shaping"] == pytest.approx(sum(metrics[f"reward/{name}"] for name in ("r_phase", "waist", "stroke_quality")), rel=1e-4)
    assert metrics["recall"] == 0.0 and math.isnan(metrics["timing_mae_ms"])  # the first target was missed, none hit
    assert 0.0 <= metrics["saturation"] <= 1.0 and metrics["resting"] == 0.0
    work = -sum(metrics[f"power/{joint}"] for joint in env.joint_names) * EPISODE_STEPS * env.policy_dt * 0.015
    assert metrics["reward/energy"] == pytest.approx(work, rel=1e-3) and metrics["power/total"] > 1.0
    assert 0.0 <= metrics["torque_limit"] <= 1.0 and any(metrics[f"arm_power/{phase}"] > 0 for phase in ("idle", "approach", "stroke")) and math.isnan(metrics["work_per_hit"])
    assert env.metrics()["episodes"] == 0  # cleared


def test_joint_work_adds_up_over_the_physics_steps(env):
    env.reset()
    work, ids = env.joint_work, env.joint_ids
    data, read, taken = env.robot.data, env.joint_work.read, []

    def spy():  # what `read` took at every physics step, and the joint state of that moment
        read()
        taken.append((work.torque.clone(), work.velocity.clone(), data.joint_pos[:, ids].clone(), data.joint_pos_target[:, ids].clone()))

    work.read = spy
    try:
        for step in range(4):  # the CUDA graph is recorded in the second step and replayed from then on
            taken.clear()
            env.step(0.5 * torch.ones(NUM_ENVS, env.num_actions, device=env.device) * (-1) ** step)
            assert len(taken) == env.cfg.decimation
            expected = sum((torque * velocity).abs() for torque, velocity, _, _ in taken) * env.physics_dt
            assert torch.allclose(work.work, expected, rtol=1e-5, atol=1e-9) and (work.work.sum(dim=1) > 0).all()  # this step only
            assert torch.allclose(env.reward.terms["energy"], -0.015 * expected.sum(dim=1), rtol=1e-5)
            limit = data.joint_effort_limits[:, ids]
            at_limit = sum((torque.abs() >= 0.999 * limit).float() for torque, _, _, _ in taken)
            assert torch.equal(work.limited, at_limit) and at_limit.max() <= env.cfg.decimation
            # The torque is the one of the position control for the velocity taken with it, cut at
            # the effort limit, and for the DC motor models also at their torque-speed curve and power.
            for torque, velocity, position, target in taken:
                assert torch.allclose(torque, motor_torque(env, target, position, velocity), rtol=1e-4, atol=1e-4)
    finally:
        work.read = read
    env.reset()
    env.step(zero(env))
    assert work.work.max() < 1e-3  # [J] at rest after a reset, settling under gravity: nothing left of the steps before


def test_stick_gap_and_bad_contact(env):
    env.reset()
    env.step(zero(env))
    # At the start pose the sticks point up side by side: the gap is the distance of the tips less the two radii.
    tips = env.sticks.tip_position()
    gap = env.sticks.stick_gap()
    assert torch.allclose(gap, (tips[:, 0] - tips[:, 1]).norm(dim=-1) - 2 * stick_state.TIP_RADIUS, atol=2e-3) and (gap > 0.3).all()
    arm = (tips - env.sticks.link_pos[:, 2:4]).norm(dim=-1)
    assert (arm > 0.25).all() and (arm < 0.40).all()  # the wrist joint lies about where the capsule of the stick ends
    assert env.stick_near.abs().sum() == 0 and env.reward.terms["stick_collision"].abs().sum() == 0
    assert env.events["bad_contact"].sum() == 0 and env.reward.terms["bad_contact"].abs().sum() == 0
    # Crossed sticks: the left tip moved onto the middle of the right stick, by hand.
    reader = env.sticks
    middle = 0.5 * (reader.link_pos[:, 1] + reader.link_pos[:, 3])
    kept = reader.link_pos.clone()
    reader.link_pos[:, 2] += middle - reader.link_pos[:, 0] + torch.tensor([0.1, 0.0, 0.0], device=env.device)  # the left wrist 0.1 m aside of it
    reader.link_pos[:, 0] = middle
    assert torch.allclose(reader.stick_gap(), torch.full((NUM_ENVS,), -2 * stick_state.TIP_RADIUS, device=env.device), atol=1e-5)
    reader.link_pos[:, 0, 0] += 0.02  # 2 cm between the lines: 5 mm between the surfaces
    reader.link_pos[:, 2, 0] += 0.02
    assert torch.allclose(reader.stick_gap(), torch.full((NUM_ENVS,), 0.005, device=env.device), atol=1e-4)
    reader.link_pos.copy_(kept)
    # The strike of the snare with the stick held down: the stroke is no bad contact, the shaft on the rim is one, once.
    env.reset()
    action = zero(env)
    for joint, angle in SNARE_STRIKE.items():
        index = env.joint_names.index(joint)
        action[:, index] = (angle - env.default_joint_pos[0, env.joint_ids[index]]) / env.action_scale
    bad = torch.zeros(NUM_ENVS, device=env.device)
    for _ in range(STRIKE_STEPS):
        env.step(action)
        bad += env.events["bad_contact"].sum(dim=(0, 2))
        assert torch.allclose(env.reward.terms["bad_contact"], -0.5 * env.events["bad_contact"].sum(dim=(0, 2)))
    body = env.episode_sums["body_touch"]
    print("bad contacts", bad.tolist(), "body touches", body.tolist())
    assert (bad <= 1).all() and (bad <= body).all()


def test_idle_zones_lie_on_the_snare(env):
    reward, snare = env.reward, list(DRUMS).index("snare")
    centres = reward.phase.idle.centres - env.scene.env_origins[:, None, :]  # (N, 2, 3) in each environment
    middle = env.detector.drum_pos[:, snare] - env.scene.env_origins
    assert torch.allclose(centres, centres[:1].expand_as(centres), atol=1e-5)  # the same in every environment
    offset = centres[0] - middle[0]
    radius = env.detector.drum_radius[snare].item()
    ahead = middle[0, :2] / middle[0, :2].norm()  # from the waist joint, which is above the origin
    right = torch.stack([ahead[1], -ahead[0]])
    # 0.4 of the radius to each side of the line from the waist to the snare, 0.2 back along it.
    assert torch.allclose(offset[:, :2] @ right, torch.tensor([-0.4 * radius, 0.4 * radius], device=env.device), atol=1e-5)
    assert torch.allclose(offset[:, :2] @ ahead, torch.full((2,), -0.2 * radius, device=env.device), atol=1e-5)
    assert offset[:, 2].abs().max() < 1e-6
    # A score with one hit, for the left hand: the right one has nothing to play and is paid
    # for where its stick is, the left one is not.
    env.reset()
    ids = env.all_envs
    drums = torch.full((NUM_ENVS, 1, 2), -1, dtype=torch.long, device=env.device)
    drums[:, 0, 0] = snare
    intensity = torch.zeros(NUM_ENVS, 1, 2, device=env.device)
    intensity[:, 0, 0] = 0.5
    env.score.set(ids, torch.full((NUM_ENVS, 1), 600, dtype=torch.long, device=env.device), drums, intensity)
    env.step(zero(env))
    assert (env.score.next_drum[:, 0, 0] == snare).all() and (env.score.next_drum[:, 0, 1] < 0).all()
    stats = env.reward.stats
    assert (stats["idle_steps_right"] == 1).all() and (stats["idle_steps_left"] == 0).all() and (stats["idle_excess_left"] == 0).all()
    tip = env.sticks.tip_position()[:, 1]  # where the right tip is, at the start pose: far above and aside of its zone
    assert (stats["idle_excess_right"] > 0.1).all() and (tip[:, 2] > middle[0, 2] + 0.2).all()
    # The left one approaches (0.59 s ahead) and has no progress in its first step: r_phase is the right's idle part.
    assert torch.allclose(env.reward.terms["r_phase"], -0.5 * 3.0 * env.policy_dt * stats["idle_excess_right"])
    env.reset()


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



def moving(env, joint, action):
    """Reset, drive one joint (the others at their start) for 5 policy steps; the left stick's state then."""
    env.reset()
    actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    index = env.joint_ids.tolist().index(env.robot.find_joints(joint)[0][0])
    actions[:, index] = action
    for _ in range(5):
        env.step(actions)
    swing, direction = stick_state.wrist_swing(env.robot, env.tip_ids, env.wrist_ids, env.elbow_ids)
    return swing[:, 0], stick_state.tip_velocity(env.robot, env.tip_ids)[:, 0], direction[:, 0]


def motor_torque(env, target, position, velocity):
    """Torque of the joints of the action by their motor models, (N, A), written out on its own."""
    ids = env.joint_ids.tolist()
    torque = torch.zeros_like(target)
    for actuator in env.robot.actuators.values():
        cols = [ids.index(j) for j in actuator.joint_indices.tolist() if j in ids] if isinstance(actuator.joint_indices, torch.Tensor) else []
        if not cols:
            continue
        c = actuator.cfg
        ask = c.stiffness * (target[:, cols] - position[:, cols]) - c.damping * velocity[:, cols]
        limit = env.robot.data.joint_effort_limits[:, env.joint_ids[cols]]
        if isinstance(actuator, DCMotor):
            v = velocity[:, cols]
            top = (c.saturation_effort * (1 - v / c.velocity_limit)).clamp(max=c.effort_limit)
            bottom = (c.saturation_effort * (-1 - v / c.velocity_limit)).clamp(min=-c.effort_limit)
            ask = torch.minimum(torch.maximum(ask, bottom), top)
            if isinstance(actuator, dc_motor.PowerLimitedDCMotor):
                cap = c.power_limit / v.abs().clamp(min=1e-6)
                ask = torch.minimum(torch.maximum(ask, -cap), cap)
            torque[:, cols] = ask
        else:
            torque[:, cols] = ask.clamp(-limit, limit)
    return torque


def test_elbow_swing_is_what_the_elbow_joint_does(env):
    upper = env.upper_arm_ids.tolist()

    def elbow_part():
        return stick_state.elbow_swing(env.robot, env.tip_ids, env.elbow_ids, upper)[:, 0]

    # The elbow alone: nearly all of the tip velocity is its part, and the reader the
    # environment steps with gives the same. A small step: a large one swings the elbow so
    # fast that the wrist motor (10 Hz) lets the stick lag behind.
    _, tip_vel, _ = moving(env, "left_elbow", 0.3)
    elbow = elbow_part()
    print("elbow alone: tip speed", tip_vel.norm(dim=-1)[0].item(), "elbow part", elbow.norm(dim=-1)[0].item())
    assert tip_vel.norm(dim=-1).min() > 0.3 and ((elbow - tip_vel).norm(dim=-1) < 0.15 * tip_vel.norm(dim=-1)).all()
    env.sticks.read()
    assert torch.allclose(env.sticks.elbow_swing()[:, 0], elbow, atol=0.02 * elbow.norm(dim=-1).max().item())
    # The wrist alone: the elbow's part is next to nothing.
    _, tip_vel, _ = moving(env, "left_wrist", -0.8)
    assert (elbow_part().norm(dim=-1) < 0.1 * tip_vel.norm(dim=-1)).all()
    # The shoulder alone: neither the elbow's part nor the wrist's is the tip velocity.
    swing, tip_vel, _ = moving(env, "left_shoulder_2", 0.8)
    rest = tip_vel - swing - elbow_part()
    assert tip_vel.norm(dim=-1).min() > 0.3 and (rest.norm(dim=-1) > 0.8 * tip_vel.norm(dim=-1)).all()


def test_wrist_swing_is_what_the_wrist_joint_does(env):
    data = env.robot.data
    wrist_joint = env.robot.find_joints("left_wrist")[0][0]
    # The wrist alone: nearly all of the tip velocity is its part.
    swing, tip_vel, _ = moving(env, "left_wrist", -0.8)
    print("wrist alone: tip speed", tip_vel.norm(dim=-1)[0].item(), "wrist part", swing.norm(dim=-1)[0].item())
    assert tip_vel.norm(dim=-1).min() > 0.3 and ((swing - tip_vel).norm(dim=-1) < 0.15 * tip_vel.norm(dim=-1)).all()
    # Its size is the joint velocity times the distance of the tip from the joint axis, and
    # the wrist link turns against the elbow link by the joint velocity.
    arm = data.body_link_pos_w[:, env.tip_ids[0]] - data.body_link_pos_w[:, env.wrist_ids[0]]
    turning = data.body_link_ang_vel_w[:, env.wrist_ids[0]] - data.body_link_ang_vel_w[:, env.elbow_ids[0]]
    speed = data.joint_vel[:, wrist_joint].abs()
    assert torch.allclose(turning.norm(dim=-1), speed, rtol=1e-3, atol=1e-3)
    assert (swing.norm(dim=-1) <= speed * arm.norm(dim=-1) + 1e-3).all() and (swing.norm(dim=-1) > 0.9 * speed * arm.norm(dim=-1)).all()
    # The other way round, the tip goes the other way.
    back, _, _ = moving(env, "left_wrist", 0.8)
    assert ((swing * back).sum(dim=-1) < 0).all()
    # The elbow alone, the wrist held by its motor: the wrist's part is small. The wrist gives
    # way by about 12 % of the tip speed (the PD of the DC motor model, 10 Hz), whatever the step.
    swing, tip_vel, _ = moving(env, "left_elbow", 0.3)
    print("elbow alone: tip speed", tip_vel.norm(dim=-1)[0].item(), "wrist part", swing.norm(dim=-1)[0].item())
    assert tip_vel.norm(dim=-1).min() > 0.3 and (swing.norm(dim=-1) < 0.15 * tip_vel.norm(dim=-1)).all()
    # Always: the wrist's part and the rest (the wrist link carried by the arm) add up to the tip velocity.
    torch.manual_seed(0)
    env.reset()
    for _ in range(12):
        env.step(0.5 * torch.randn(env.num_envs, env.num_actions, device=env.device))
    swing, direction = stick_state.wrist_swing(env.robot, env.tip_ids, env.wrist_ids, env.elbow_ids)
    arm = data.body_link_pos_w[:, env.tip_ids] - data.body_link_pos_w[:, env.wrist_ids]
    carried = data.body_link_lin_vel_w[:, env.wrist_ids] + torch.linalg.cross(data.body_link_ang_vel_w[:, env.elbow_ids], arm)
    # To 0.01 m/s plus 0.3 % of the tip speed (0.012 m/s seen at 5.5 m/s): the simulator's
    # link velocities do not agree exactly.
    tip_now = stick_state.tip_velocity(env.robot, env.tip_ids)
    assert ((tip_now - carried - swing).norm(dim=-1) <= 0.01 + 0.003 * tip_now.norm(dim=-1)).all()
    # The stick points from the wrist joint to the tip.
    assert torch.allclose(direction * arm.norm(dim=-1, keepdim=True), arm, atol=1e-5)
    env.reset()


def test_stick_angle_at_the_start_pose(env):
    """The start pose holds the sticks upright: about 90 degrees to a drum that lies flat."""
    env.reset()
    _, direction = stick_state.wrist_swing(env.robot, env.tip_ids, env.wrist_ids, env.elbow_ids)
    snare = env.detector.drum_normal[list(DRUMS).index("snare")]
    angle = torch.rad2deg(torch.asin((direction * snare).sum(dim=-1).abs().clamp(max=1.0)))
    print("stick angle to the snare at the start pose [deg]:", angle[0].tolist())
    assert (angle > 75).all()


def test_waist_joint_turns_the_trunk_to_the_left(env):
    """A positive angle of the waist joint is a turn to the left (about +z): the reward's waist modes rely on it."""
    env.reset()
    waist_body = env.robot.find_bodies("waist")[0][0]

    def yaw():
        w, x, y, z = env.robot.data.body_link_quat_w[:, waist_body].unbind(dim=-1)
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    start = yaw()
    action = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    action[:, env.waist_action] = 0.6
    for _ in range(40):
        env.step(action)
    turned = env.robot.data.joint_pos[:, env.waist_joint]
    assert (turned > 0.2).all()
    assert torch.allclose(yaw() - start, turned, atol=1e-3)
    assert torch.isfinite(env.reward.terms["waist"]).all() and (env.reward.terms["waist"] <= 0).all()
    env.reset()


def test_detector_keeps_how_the_stick_moved_before_the_contact(env):
    detector = HitDetector(env.scene.env_origins, env.physics_dt)  # one of its own: made-up contacts
    drum, zone = list(DRUMS).index("snare"), ZONES.index(("snare", "center"))
    normal = detector.drum_normal[drum]
    along = torch.linalg.cross(normal, torch.tensor([1.0, 0.0, 0.0], device=env.device))
    along = along / along.norm()
    shape = (env.num_envs, 2, 3)
    forces = torch.zeros(env.num_envs, 4, len(ZONES), 3, device=env.device)
    tip_pos = detector.drum_pos[:, drum, None, :].expand(shape).clone()
    # The step before the contact: 2 m/s towards the surface, 1.5 of it from the stick turning, the stick at 30 degrees.
    falling, turning = (-2.0 * normal).expand(shape), (-1.5 * normal).expand(shape)
    stick = (math.cos(math.radians(30)) * along + math.sin(math.radians(30)) * normal).expand(shape)
    elbow = (-0.3 * normal).expand(shape)  # 0.3 of it from the elbow
    detector.step(forces, tip_pos, falling, turning, stick, elbow_vel=elbow)
    # The step of the contact: the stick has already been turned back.
    forces[0, detector.tip_parts[0], zone, 2] = 10.0
    hits = detector.step(forces, tip_pos, -0.6 * falling, -0.6 * turning, normal.expand(shape), elbow_vel=-0.6 * elbow)
    assert hits.elbow_speed[0, 0, zone].item() == pytest.approx(0.3) and hits.elbow_speed.sum().item() == pytest.approx(0.3)
    assert hits.hit[0, 0, zone] and hits.hit.sum() == 1
    assert hits.speed[0, 0, zone].item() == pytest.approx(2.0) and hits.swing_speed[0, 0, zone].item() == pytest.approx(1.5)
    assert math.degrees(hits.angle[0, 0, zone].item()) == pytest.approx(30.0, abs=1e-3)
    assert hits.swing_speed.sum().item() == pytest.approx(1.5) and hits.angle.count_nonzero() == 1  # nothing where no tip arrived


def test_bad_contacts_by_zone(env):
    detector = HitDetector(env.scene.env_origins, env.physics_dt)  # one of its own: made-up contacts
    shape = (env.num_envs, 2, 3)
    still, up = torch.zeros(shape, device=env.device), torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(shape)
    tip_pos = detector.drum_pos[:, 0, None, :].expand(shape).clone() + 1.0  # away from every drum
    left_body, left_tip = detector.body_parts[0], detector.tip_parts[0]

    def touch(*contacts):  # (part, drum, zone) of the left stick, environment 0; the bad contacts that begin
        forces = torch.zeros(env.num_envs, 4, len(ZONES), 3, device=env.device)
        for part, drum, zone in contacts:
            forces[0, part, ZONES.index((drum, zone)), 2] = 10.0
        return detector.step(forces, tip_pos, still, still, up).bad_contact[0, 0].item()

    # The shoulder of the stick on a cymbal's edge or the ride's bell, or the body on a pad's head: none.
    for drum, zone in (("crash_l", "edge"), ("hihat", "edge"), ("ride", "edge"), ("ride", "bell"), ("snare", "center")):
        assert touch((left_body, drum, zone)) == 0 and touch() == 0
    # A pad's rim or shell, a cymbal's bow: one, for as long as the body stays on such zones.
    for drum, zone in (("snare", "rim"), ("floor", "shell"), ("crash_r", "bow"), ("ride", "bow")):
        assert touch((left_body, drum, zone)) == 1 and touch((left_body, drum, zone)) == 0 and touch() == 0
    assert touch((left_body, "ride", "bow")) == 1 and touch((left_body, "ride", "edge")) == 0  # slid onto the edge
    assert touch((left_body, "ride", "bow")) == 1  # and back: a new one
    assert touch((left_body, "ride", "bow"), (left_body, "ride", "bell")) == 0 and touch() == 0
    # The tip: on a pad's rim, once while it stays on the drums; with the body on a rim too, two.
    assert touch((left_tip, "high", "rim")) == 1 and touch((left_tip, "high", "center")) == 0 and touch() == 0
    assert touch((left_tip, "mid", "rim"), (left_body, "mid", "shell")) == 2 and touch() == 0
    # A cymbal's edge with the tip is played: a hit, no bad contact.
    assert touch((left_tip, "crash_l", "edge")) == 0 and touch() == 0


def test_waist_follows_its_mode_by_a_rule(env):
    """With cfg.waist_follow the waist goes to the angle of the reward's mode, whatever the action asks."""
    env.cfg.waist_follow = True
    try:
        env.reset()
        action = torch.zeros(env.num_envs, env.num_actions, device=env.device)
        action[:, env.waist_action] = -1.0  # not used
        for _ in range(45):  # 0.45 s: before the first hit at 0.5 s, so no episode ends
            env.step(action)
        turned = env.robot.data.joint_pos[:, env.waist_joint]
        assert torch.allclose(env.waist_command, env.reward.waist.goal, atol=1e-4)
        assert torch.allclose(turned, env.waist_command, atol=0.1)
        assert set(env.reward.waist.goal.tolist()) <= set(env.reward.waist.angles.tolist())
        # The angles of the modes, from the drums of the scene [deg]: snare, towards the floor tom, towards the right crash.
        assert [math.degrees(a) for a in env.reward.waist.angles.tolist()] == pytest.approx([19.10, -8.25, -17.44], abs=0.02)
    finally:
        env.cfg.waist_follow = False
        env.reset()
