"""Train the drum robot with PPO (RSL-RL).

    python scripts/train.py --headless
    python scripts/train.py --headless --num_envs 4096 --max_iterations 2000 --name more_envs
    python scripts/train.py --headless --resume logs/<run>/model_500.pt
    python scripts/train.py --headless --device cuda:1 --reward action_rate=-0.001 --name small_action_rate

A run writes to logs/<date>_<time>[_<name>]: the settings (settings.json), the policy every
50 iterations (model_<iteration>.pt) and the curves, to look at with

    tensorboard --logdir logs
"""

import argparse
import dataclasses
import json
import os
import time

from isaaclab.app import AppLauncher

from drum_robot.rl.ppo_cfg import NUM_ENVS, ppo_cfg

parser = argparse.ArgumentParser(description="Train the drum robot.")
parser.add_argument("--num_envs", type=int, default=NUM_ENVS)
parser.add_argument("--max_iterations", type=int, default=1000, help="Iterations of this run.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--name", type=str, default=None, help="Added to the name of the log folder.")
parser.add_argument("--resume", type=str, default=None, help="A model_<iteration>.pt to continue from.")
parser.add_argument("--reward", type=str, nargs="+", default=[], metavar="NAME=VALUE",
                    help="Settings of RewardCfg to change for this run, e.g. action_rate=-0.001.")
parser.add_argument("--learning_rate", type=float, default=None, help="Learning rate at the start; default: as in ppo_cfg.py.")
parser.add_argument("--entropy_coef", type=float, default=None, help="Weight of the entropy bonus; default: as in ppo_cfg.py.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch
from rsl_rl.runners import OnPolicyRunner

from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg
from drum_robot.rl.rsl_rl_env import RslRlEnv

torch.manual_seed(args.seed)
env_cfg = DrumEnvCfg(num_envs=args.num_envs)
env_cfg.sim.device = args.device  # --device of the app launcher, e.g. cuda:1 for the second GPU
env_cfg.score = dataclasses.replace(env_cfg.score, seed=args.seed)
env_cfg.reward = dataclasses.replace(env_cfg.reward, **{name: float(value) for name, value in (item.split("=") for item in args.reward)})
train_cfg = ppo_cfg()
if args.learning_rate is not None:
    train_cfg["algorithm"]["learning_rate"] = args.learning_rate
if args.entropy_coef is not None:
    train_cfg["algorithm"]["entropy_coef"] = args.entropy_coef

log_dir = os.path.join("logs", time.strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.name}" if args.name else ""))
os.makedirs(log_dir)
with open(os.path.join(log_dir, "settings.json"), "w") as file:
    settings = {"device": args.device, "num_envs": args.num_envs, "max_iterations": args.max_iterations, "seed": args.seed, "resume": args.resume,
                "ppo": train_cfg, "score": dataclasses.asdict(env_cfg.score), "reward": dataclasses.asdict(env_cfg.reward)}
    json.dump(settings, file, indent=2)

env = RslRlEnv(DrumEnv(env_cfg), log_interval=train_cfg["num_steps_per_env"])
runner = OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=str(env.device))
if args.resume:
    runner.load(args.resume)
print(f"logs: {log_dir}", flush=True)
runner.learn(args.max_iterations)

env.close()
simulation_app.close()
