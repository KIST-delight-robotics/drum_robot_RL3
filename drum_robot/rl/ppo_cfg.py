"""Settings of PPO for RSL-RL 3.1.2.

The values are those of the RSL-RL examples of Isaac Lab (locomotion), except where a
comment says otherwise. They are a starting point: none has been tuned on this task.
"""

NUM_ENVS = 1024  # the number the speed of the environment was measured with


def ppo_cfg() -> dict:
    """A new dictionary on every call: the runner of RSL-RL takes entries out of it."""
    return {
        # Policy steps collected per environment and iteration. 64 steps are 0.64 s at
        # 100 Hz, more than the 0.3 to 0.6 s between two hit times (the examples: 24).
        "num_steps_per_env": 64,
        "save_interval": 50,  # [iterations]
        # Actor and critic read the same observation.
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "policy": {
            "class_name": "ActorCritic",
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "activation": "elu",
            # [rad] with the action scale of 1 rad; the examples use 1.0, which would shake
            # every joint target by a radian. To be judged by the first training: whether
            # hits are found at all, and where the std goes.
            "init_noise_std": 0.1,
            # The noise is learned as its log: as the std itself, one large update made it
            # negative and stopped the run (stages_1to4_v2 at 7612, 2026-12-16). Runner.load
            # reads checkpoints saved with the std.
            "noise_std_type": "log",
            # Off: the observation is already scaled to about -1..1, and much of it is
            # one-hot or constant.
            "actor_obs_normalization": False,
            "critic_obs_normalization": False,
        },
        "algorithm": {
            "class_name": "PPO",
            # At 100 Hz a reward 0.6 s away still counts 74 % (0.99: 55 %).
            "gamma": 0.995,
            "lam": 0.95,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "desired_kl": 0.01,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "max_grad_norm": 1.0,
        },
    }
