"""Tests of the connection to RSL-RL. They start Isaac Sim, which allows one simulation per
process, so this file runs on its own.

    pytest tests/test_rsl_rl_env.py

The environment is stepped inside torch.inference_mode(), as RSL-RL does while it collects.
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import math

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import REPEAT_SCORE_CFG, DrumEnvCfg
from drum_robot.rl.rsl_rl_env import RslRlEnv

NUM_ENVS = 4
EPISODE_STEPS = 30  # time limit [policy steps]
LOG_INTERVAL = 8
ROLLOUT = 40  # longer than an episode, so the storage holds a reset


@pytest.fixture(scope="module")
def vec_env():
    cfg = DrumEnvCfg(num_envs=NUM_ENVS, score=REPEAT_SCORE_CFG)
    cfg.episode_length_s = EPISODE_STEPS * cfg.decimation * cfg.sim.dt
    env = RslRlEnv(DrumEnv(cfg), log_interval=LOG_INTERVAL)
    yield env
    env.close()


def restart(vec_env):
    """All environments at the start of an episode, nothing counted."""
    with torch.inference_mode():
        vec_env.env.reset()
        vec_env.env.metrics()
        vec_env.steps = 0
        return vec_env.get_observations()


def runner_cfg():
    """Small networks: the tests are about what is stored, not about learning."""
    return {
        "num_steps_per_env": ROLLOUT,
        "save_interval": 1000,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "policy": {"class_name": "ActorCritic", "init_noise_std": 0.1, "actor_hidden_dims": [32], "critic_hidden_dims": [32],
                   "activation": "elu", "actor_obs_normalization": False, "critic_obs_normalization": False},
        "algorithm": {"class_name": "PPO", "num_learning_epochs": 1, "num_mini_batches": 2, "gamma": 0.99, "lam": 0.95,
                      "learning_rate": 1.0e-3, "schedule": "adaptive", "desired_kl": 0.01, "entropy_coef": 0.0,
                      "value_loss_coef": 1.0, "clip_param": 0.2, "max_grad_norm": 1.0, "use_clipped_value_loss": True,
                      "rnd_cfg": None, "symmetry_cfg": None},
    }


def test_what_rsl_rl_reads(vec_env):
    env = vec_env.env
    obs = restart(vec_env)
    assert isinstance(obs, TensorDict) and list(obs.keys()) == ["policy"]
    assert obs["policy"].shape == (NUM_ENVS, 478) and obs["policy"].dtype == torch.float32
    assert vec_env.num_envs == NUM_ENVS and vec_env.num_actions == env.num_actions == 9
    assert vec_env.max_episode_length == EPISODE_STEPS  # the time limit, shorter than the 10 s score
    assert vec_env.episode_length_buf is env.episode_step
    with pytest.raises(AttributeError):  # init_at_random_ep_len would shift the hit times
        vec_env.episode_length_buf = torch.zeros(NUM_ENVS)
    with torch.inference_mode():
        obs, rewards, dones, extras = vec_env.step(torch.zeros(NUM_ENVS, 9, device=vec_env.device))
    assert obs["policy"].shape == (NUM_ENVS, 478)
    assert rewards.shape == (NUM_ENVS,) and rewards.dtype == torch.float32 and torch.isfinite(rewards).all()
    assert dones.shape == (NUM_ENVS,) and dones.dtype == torch.long and not dones.any()
    assert extras["time_outs"].shape == (NUM_ENVS,) and extras["time_outs"].dtype == torch.bool


def test_observation_and_reward_are_copies(vec_env):
    env = vec_env.env
    first = restart(vec_env)
    kept = first["policy"].clone()
    assert torch.equal(first["policy"], env.obs) and first["policy"].data_ptr() != env.obs.data_ptr()
    with torch.inference_mode():
        actions = torch.full((NUM_ENVS, 9), 0.05, device=vec_env.device)
        second, rewards, _, _ = vec_env.step(actions)
        kept_second, kept_rewards = second["policy"].clone(), rewards.clone()
        third, _, _, _ = vec_env.step(-actions)
    # What was handed out earlier is not touched by the steps after it.
    assert torch.equal(first["policy"], kept) and torch.equal(second["policy"], kept_second)
    assert torch.equal(rewards, kept_rewards) and rewards.data_ptr() != env.rew.data_ptr()
    # And the environment did move on: the copies are of different steps.
    assert not torch.equal(second["policy"], kept) and not torch.equal(third["policy"], kept_second)
    assert torch.equal(third["policy"], env.obs)


def test_actions_are_not_changed(vec_env):
    env = vec_env.env
    restart(vec_env)
    # Far beyond the joint limits and the lead the motors allow: the environment cuts the
    # target, not the action.
    actions = torch.linspace(-5.0, 5.0, NUM_ENVS * 9, device=vec_env.device).reshape(NUM_ENVS, 9)
    kept = actions.clone()
    with torch.inference_mode():
        vec_env.step(actions)
    assert torch.equal(actions, kept)
    assert torch.equal(env.actions, kept) and env.actions.data_ptr() != actions.data_ptr()
    # The action as it was sampled is what the observation shows as the last action.
    last = env.obs[:, env.observation.slices["action"]].reshape(NUM_ENVS, -1, 9)
    assert any(torch.equal(last[:, frame], kept) for frame in (0, -1))


def test_storage_holds_the_observation_the_action_came_from(vec_env):
    obs = restart(vec_env)
    alg = OnPolicyRunner(vec_env, runner_cfg(), log_dir=None, device=str(vec_env.device)).alg
    seen, taken, got, ended = [], [], [], []
    with torch.inference_mode():
        for _ in range(ROLLOUT):  # the loop of OnPolicyRunner.learn
            seen.append(obs["policy"].clone())
            actions = alg.act(obs)
            taken.append(actions.clone())
            obs, rewards, dones, extras = vec_env.step(actions)
            assert torch.equal(actions, taken[-1])  # the step left the sampled action alone
            got.append(rewards.clone())
            ended.append(dones.clone())
            alg.process_env_step(obs, rewards, dones, extras)
    storage = alg.storage
    assert storage.step == ROLLOUT
    assert torch.equal(storage.observations["policy"], torch.stack(seen))
    assert torch.equal(storage.actions, torch.stack(taken))
    assert torch.equal(storage.dones.squeeze(-1), torch.stack(ended).byte())
    assert torch.stack(ended)[EPISODE_STEPS - 1].all() and torch.stack(ended).sum() == NUM_ENVS  # one reset inside
    # Each stored observation differs from the next: none was overwritten by a later step.
    assert all(not torch.equal(storage.observations["policy"][t], storage.observations["policy"][t + 1]) for t in range(ROLLOUT - 1))
    # Rewards as returned, except at the time limit, where RSL-RL adds gamma x the value.
    cut = torch.stack(ended).bool()
    assert torch.equal(storage.rewards.squeeze(-1)[~cut], torch.stack(got)[~cut])
    expected = torch.stack(got)[cut] + 0.99 * storage.values.squeeze(-1)[cut]
    assert torch.allclose(storage.rewards.squeeze(-1)[cut], expected, atol=1e-5)


def test_end_of_an_episode(vec_env):
    env = vec_env.env
    restart(vec_env)
    actions = torch.full((NUM_ENVS, 9), 0.05, device=vec_env.device)
    history = env.observation.slices["action"]
    with torch.inference_mode():
        # Environment 1: its score ends after 5 policy steps (terminated, not a time-out).
        env.score.end_tick[1] = 5 * env.cfg.decimation
        for step in range(1, EPISODE_STEPS + 1):
            obs, rewards, dones, extras = vec_env.step(actions)
            if step == 5:
                assert dones.tolist() == [0, 1, 0, 0] and not extras["time_outs"].any()
                # The observation is the first one of the new episode ...
                assert env.episode_step.tolist() == [5, 0, 5, 5]
                assert not obs["policy"][1, history].any() and obs["policy"][0, history].any()
                # ... and the reward is the one of the step that ended the old episode.
                assert torch.equal(rewards, env.reward.total) and torch.isfinite(rewards).all()
                assert torch.allclose(rewards, sum(env.reward.terms.values()), atol=1e-5)
            elif step < EPISODE_STEPS:
                assert not dones.any() and not extras["time_outs"].any()
        # The time limit: the other three are cut, and marked for RSL-RL to add the value back.
        assert dones.tolist() == [1, 0, 1, 1] and extras["time_outs"].tolist() == [True, False, True, True]
        assert env.episode_step.tolist() == [0, EPISODE_STEPS - 5, 0, 0]
        assert not obs["policy"][[0, 2, 3]][:, history].any() and obs["policy"][1, history].any()


def test_metrics_only_at_the_interval_and_only_with_finished_episodes(vec_env):
    env = vec_env.env
    restart(vec_env)
    actions = torch.zeros(NUM_ENVS, 9, device=vec_env.device)
    logs = {}
    with torch.inference_mode():
        for step in range(1, 2 * EPISODE_STEPS + 1):
            _, _, _, extras = vec_env.step(actions)
            if "log" in extras:
                logs[step] = extras["log"]
    # Episodes end at steps 30 and 60. The intervals ending at 8, 16 and 24 have none and
    # report nothing; 32 reports the four of step 30; 40, 48 and 56 again nothing.
    assert sorted(logs) == [32]
    log = logs[32]
    assert log["episodes"] == NUM_ENVS and env.finished_episodes == NUM_ENVS  # those of step 60 wait for step 64
    assert all(isinstance(value, float) and not math.isnan(value) for value in log.values())
    # Cut at 0.3 s, before the first hit time: no target was due, so nothing to give a ratio of.
    assert "reward/total" in log and "recall" not in log and "timing_mae_ms" not in log
    with torch.inference_mode():
        for step in range(4):
            _, _, _, extras = vec_env.step(actions)
    assert extras["log"]["episodes"] == NUM_ENVS and env.finished_episodes == 0


def test_shaping_scale_follows_the_iteration(vec_env):
    env, reward = vec_env.env, vec_env.env.reward
    restart(vec_env)
    actions = torch.zeros(NUM_ENVS, 9, device=vec_env.device)
    with pytest.raises(ValueError):
        vec_env.set_shaping_decay(5, 3, 0)
    try:
        # As a run continued at iteration 10: all of the shaping up to 11, none from 13 on.
        vec_env.set_shaping_decay(11, 13, 10)
        seen = []
        for iteration in range(10, 15):
            for _ in range(LOG_INTERVAL):
                _, rewards, _, _ = vec_env.step(actions)
                assert torch.allclose(rewards, reward.task + reward.shaping_scale * reward.shaping, atol=1e-6)
                assert (reward.shaping.abs() > 1e-3).all()  # the waist is away from its angle: something to scale
            seen.append(reward.shaping_scale)
        assert seen == [1.0, 1.0, 0.5, 0.0, 0.0]
        assert torch.allclose(rewards, reward.task, atol=1e-6) and env.metrics(clear=False)["shaping_scale"] == 0.0
        # The same iteration gives the same scale, wherever the run was started.
        vec_env.set_shaping_decay(11, 13, 12)
        vec_env.step(actions)
        assert reward.shaping_scale == 0.5
    finally:
        vec_env.shaping_decay, reward.shaping_scale = None, 1.0
    env.metrics()


def test_training_runs(vec_env, tmp_path):
    # With a log folder, as in training (RSL-RL's learn needs one): the metrics of the
    # episodes that end on the way go through its logging.
    restart(vec_env)
    runner = OnPolicyRunner(vec_env, runner_cfg(), log_dir=str(tmp_path), device=str(vec_env.device))
    before = [parameter.clone() for parameter in runner.alg.policy.parameters()]
    runner.learn(2)
    assert runner.alg.storage.step == 0  # the storage was used and cleared
    after = list(runner.alg.policy.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(before, after)) and all(torch.isfinite(p).all() for p in after)
    assert (tmp_path / "model_1.pt").exists() and any(tmp_path.glob("events.out.tfevents.*"))
