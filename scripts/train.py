"""Train the drum robot with PPO (RSL-RL).

    python scripts/train.py --headless
    python scripts/train.py --headless --num_envs 4096 --max_iterations 2000 --name more_envs
    python scripts/train.py --headless --resume logs/<run>/model_500.pt
    python scripts/train.py --headless --device cuda:1 --reward action_rate=-0.001 --name small_action_rate
    python scripts/train.py --headless --gpus 0 1 --processes 2 --num_envs 2048    # 4 processes, one policy

With --processes above 1 or several --gpus this script starts copies of itself that train
together (drum_robot/rl/launcher.py); --num_envs is then the number of each.

A run writes to logs/<date>_<time>[_<name>]: the settings (settings.json), the policy every
50 iterations (model_<iteration>.pt) and the curves, to look at with

    tensorboard --logdir logs
"""

import argparse
import dataclasses
import json
import os
import sys
import time
import traceback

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
parser.add_argument("--kinds", type=str, nargs="+", default=None,
                    help="Kinds of score to play, with the same share each; default: as in env_cfg.py.")
parser.add_argument("--drums", type=str, nargs="+", default=None, help="Play these drums only; default: all.")
parser.add_argument("--quarter_notes", type=float, default=None,
                    help="Share of the repeat and rudiment scores in quarter notes (0.6 s) and not eighths; default: as in env_cfg.py.")
parser.add_argument("--learning_rate", type=float, default=None, help="Learning rate at the start; default: as in ppo_cfg.py.")
parser.add_argument("--entropy_coef", type=float, default=None, help="Weight of the entropy bonus; default: as in ppo_cfg.py.")
parser.add_argument("--gpus", type=int, nargs="+", default=None, help="GPUs to train on, as nvidia-smi numbers them; default: the one of --device.")
parser.add_argument("--processes", type=int, default=1, help="Processes on each GPU that train together.")
parser.add_argument("--log_dir", type=str, default=None, help="Folder of the run; default: logs/<date>_<time>[_<name>].")
parser.add_argument("--waist_follow", action="store_true", help="The waist follows the drums by a rule and is not the policy's (DrumEnvCfg.waist_follow).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if "RANK" not in os.environ and args.gpus:
    if "--device" in sys.argv:
        parser.error("give --gpus or --device, not both")
    args.device = f"cuda:{args.gpus[0]}"
if "RANK" not in os.environ and (args.processes > 1 or len(args.gpus or []) > 1):
    # Several processes: start them, each this script again, and wait.
    from drum_robot.rl.launcher import launch

    passed, skip = [], False
    for word in sys.argv[1:]:  # what the copies get: everything but --gpus and --processes
        if word in ("--gpus", "--processes"):
            skip = True
        elif word.startswith("--"):
            skip = False
        if not skip:
            passed.append(word)
    run_dir = os.path.join("logs", time.strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.name}" if args.name else ""))
    sys.exit(launch(os.path.abspath(__file__), passed, args.gpus or [int(args.device.split(":")[1])], args.processes, run_dir))
simulation_app = AppLauncher(args).app

import torch

from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg
from drum_robot.rl.rsl_rl_env import RslRlEnv
from drum_robot.rl.runner import Runner

# One of several processes that train together (launcher.py): RSL-RL averages their
# gradients. Each plays its own scores and draws its own actions; the first one writes the run.
rank = int(os.getenv("RANK", "0"))
seed = args.seed + rank
torch.manual_seed(seed)
env_cfg = DrumEnvCfg(num_envs=args.num_envs)
env_cfg.sim.device = args.device  # --device of the app launcher, e.g. cuda:1 for the second GPU
env_cfg.waist_follow = args.waist_follow
score = {"seed": seed}
if args.kinds:
    score["kind_weights"] = {kind: 1.0 for kind in args.kinds}
if args.drums:
    score["drums"] = args.drums
if args.quarter_notes is not None:
    score["quarter_note_probability"] = args.quarter_notes
env_cfg.score = dataclasses.replace(env_cfg.score, **score)
env_cfg.reward = dataclasses.replace(env_cfg.reward, **{name: float(value) for name, value in (item.split("=") for item in args.reward)})
train_cfg = ppo_cfg()
if args.learning_rate is not None:
    train_cfg["algorithm"]["learning_rate"] = args.learning_rate
if args.entropy_coef is not None:
    train_cfg["algorithm"]["entropy_coef"] = args.entropy_coef

log_dir = args.log_dir or os.path.join("logs", time.strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.name}" if args.name else ""))
if rank == 0:
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "settings.json"), "w") as file:
        settings = {"device": args.device, "num_envs": args.num_envs, "processes": int(os.getenv("WORLD_SIZE", "1")),
                    "max_iterations": args.max_iterations, "seed": args.seed, "resume": args.resume, "waist_follow": args.waist_follow,
                    "ppo": train_cfg, "score": dataclasses.asdict(env_cfg.score), "reward": dataclasses.asdict(env_cfg.reward)}
        json.dump(settings, file, indent=2)

env = RslRlEnv(DrumEnv(env_cfg), log_interval=train_cfg["num_steps_per_env"])
runner = Runner(env, train_cfg, log_dir=log_dir if rank == 0 else None, device=str(env.device))
if args.resume:
    runner.load(args.resume)
if rank == 0:
    print(f"logs: {log_dir}", flush=True)
try:
    runner.learn(args.max_iterations)
except Exception:
    # The app would end with code 0 all the same; the launcher has to see the failure.
    traceback.print_exc()
    os._exit(1)

env.close()
simulation_app.close()
