"""The drum environment as RSL-RL (3.1.2) expects one.

RSL-RL keeps a reference to the observation it chose an action from and copies it into its
storage only after the step. The environment refreshes its observation and reward in place,
so what is handed out here is a copy: without it the storage would hold the observation of
the step after.
"""

import math

import torch

from drum_robot.tasks.score.score import max_duration_s
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from drum_robot.env.drum_env import DrumEnv


class RslRlEnv(VecEnv):
    def __init__(self, env: DrumEnv, log_interval: int):
        """log_interval: policy steps between two reports of `env.metrics()`; the steps
        RSL-RL collects per iteration, so that every iteration reports the episodes that
        ended in it."""
        if log_interval < 1:
            raise ValueError(f"log_interval is {log_interval}; it has to be at least 1")
        self.env = env
        self.cfg = env.cfg
        self.device = env.device
        self.num_envs = env.num_envs
        self.num_actions = env.num_actions
        self.log_interval = log_interval
        self.steps = 0
        self.shaping_decay = None  # (first iteration with less than all of the shaping, first with none, iteration of step 0)
        # The longest an episode can last: its score, or the time limit if that is shorter.
        self.max_episode_length = math.ceil(max_duration_s(env.cfg.score) / env.policy_dt - 1e-9)
        if env.max_episode_steps is not None:
            self.max_episode_length = min(self.max_episode_length, env.max_episode_steps)

    @property
    def episode_length_buf(self) -> torch.Tensor:
        # Read only. RSL-RL writes it for `init_at_random_ep_len`, which must stay off: the
        # hit times of a score count from the start of the episode.
        return self.env.episode_step

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.env.obs.clone()}, batch_size=[self.num_envs], device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Returns the observation for the next action (of the new episode where one ended),
        the reward of this step (of the episode that ended), dones (N,) and extras.

        time_outs marks the episodes cut by the time limit, whose value RSL-RL adds back; the
        end of a score is the regular end of the task and is not marked. `actions` is not
        changed: the environment copies it.
        """
        if self.shaping_decay is not None:
            start, end, first = self.shaping_decay
            iteration = first + self.steps // self.log_interval
            self.env.reward.shaping_scale = 1.0 if iteration <= start else 0.0 if iteration >= end else (end - iteration) / (end - start)
        terminated, truncated = self.env.step(actions)
        extras = {"time_outs": truncated}
        self.steps += 1
        # Reading the metrics reads from the GPU, so not every step. An interval in which no
        # episode ended reports nothing; values nothing was counted for are left out.
        if self.steps % self.log_interval == 0 and self.env.finished_episodes > 0:
            extras["log"] = {name: value for name, value in self.env.metrics().items() if not math.isnan(value)}
        return self.get_observations(), self.env.rew.clone(), (terminated | truncated).long(), extras

    def set_shaping_decay(self, start: int, end: int, first_iteration: int):
        """Scale of the shaping reward (reward.py) by the training iteration: 1 up to
        `start`, then down in a line, 0 from `end` on. first_iteration: the one the next
        step belongs to, the iteration of the checkpoint when a run is continued. The scale
        follows from the iteration alone, so a continued run and every process of a run
        have the same without anything being saved."""
        if not 0 <= start <= end:
            raise ValueError(f"shaping decay from {start} to {end}: expected 0 <= start <= end")
        self.shaping_decay = (start, end, first_iteration - self.steps // self.log_interval)

    def close(self):
        self.env.close()
