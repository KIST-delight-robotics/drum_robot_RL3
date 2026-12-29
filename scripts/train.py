"""Train the drum robot with PPO (RSL-RL).

    python scripts/train.py --headless
    python scripts/train.py --headless --num_envs 4096 --max_iterations 2000 --name more_envs
    python scripts/train.py --headless --resume logs/<run>/model_500.pt
    python scripts/train.py --headless --device cuda:1 --reward background.action_rate.weight=-0.001 --name small_action_rate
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
                    help="Settings of RewardCfg to change for this run, e.g. background.energy.weight=-0.005.")
parser.add_argument("--shaping_decay", type=int, nargs=2, default=None, metavar=("START", "END"),
                    help="Iterations between which the shaping reward goes from all to none; default: all of it throughout.")
parser.add_argument("--stage", type=int, nargs="+", default=None,
                    help="Play the scores of these stages (tasks/stages), mixed; default: stage 1. --lead_in, --reveal, --tail change them all.")
parser.add_argument("--stage_weights", type=float, nargs="+", default=None, help="Share of each stage of --stage; default: the same.")
parser.add_argument("--lead_in", type=float, default=None, help="Time before the first hit of a score [s]; default: as in StageCfg.")
parser.add_argument("--reveal", type=float, default=None, help="Show the hits from this long before the first one [s]; default: as in StageCfg.")
parser.add_argument("--tail", type=float, default=None, help="Time after the last hit of a score [s]; default: as in StageCfg.")
parser.add_argument("--physics_hz", type=int, default=None, help="Physics rate; default: as the --resume run, else 1000.")
parser.add_argument("--policy_hz", type=int, default=None, help="Policy rate; default: as the --resume run, else 100.")
parser.add_argument("--window_by_time", type=lambda text: text if text == "off" else float(text), default=None, metavar="S",
                    help="A note leaves the policy's window S seconds after its time, hit or not, as on a robot without "
                         "hit sensing (0 = at its time); off: when answered or missed. Default: as the --resume run, else off. "
                         "The reward still follows the hits.")
parser.add_argument("--no_rests", action="store_true", help="Show the policy the notes only, not the rests (models before 12-22 16:37).")
parser.add_argument("--learning_rate", type=float, default=None, help="Learning rate at the start; default: as in ppo_cfg.py.")
parser.add_argument("--entropy_coef", type=float, default=None, help="Weight of the entropy bonus; default: as in ppo_cfg.py.")
parser.add_argument("--gpus", type=int, nargs="+", default=None, help="GPUs to train on, as nvidia-smi numbers them; default: the one of --device.")
parser.add_argument("--processes", type=int, default=1, help="Processes on each GPU that train together.")
parser.add_argument("--log_dir", type=str, default=None, help="Folder of the run; default: logs/<date>_<time>[_<name>].")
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
from drum_robot.env.env_cfg import PHYSICS_HZ, POLICY_HZ, DrumEnvCfg, rates_of_run, set_rates, window_of_run
from drum_robot.tasks import stages


def score_settings(cfg):
    """The score settings for settings.json: the stages with their weights, and the rest."""
    return {**dataclasses.asdict(cfg), "stages": [{"weight": weight, **dataclasses.asdict(stage)} for weight, stage in cfg.stages]}

from drum_robot.rl.rsl_rl_env import RslRlEnv
from drum_robot.rl.runner import Runner


# One of several processes that train together (launcher.py): RSL-RL averages their
# gradients. Each plays its own scores and draws its own actions; the first one writes the run.
rank = int(os.getenv("RANK", "0"))
seed = args.seed + rank
torch.manual_seed(seed)
env_cfg = DrumEnvCfg(num_envs=args.num_envs)
env_cfg.sim.device = args.device  # --device of the app launcher, e.g. cuda:1 for the second GPU
physics_hz, policy_hz = rates_of_run(args.resume) if args.resume else (PHYSICS_HZ, POLICY_HZ)
physics_hz, policy_hz = args.physics_hz or physics_hz, args.policy_hz or policy_hz
set_rates(env_cfg, physics_hz, policy_hz)
score = {}
if args.lead_in is not None:
    score["lead_in_s"] = args.lead_in
if args.reveal is not None:
    score["reveal_s"] = args.reveal
if args.tail is not None:
    score["tail_s"] = args.tail
window = window_of_run(args.resume) if args.resume else None
if args.window_by_time is not None:
    window = None if args.window_by_time == "off" else args.window_by_time
mix = stages.mix(args.stage, args.stage_weights) if args.stage else env_cfg.score.stages
env_cfg.score = dataclasses.replace(env_cfg.score, stages=stages.replace_all(mix, **score), seed=seed,
                                    show_rests=not args.no_rests, window_by_time_s=window)
def override(cfg, values: dict):
    """cfg with each name in values set; "waist.face" sets a field of a field. The fields of one
    settings object are set together, so its checks see all of them."""
    fields, nested = {}, {}
    for name, value in values.items():
        head, _, rest = name.partition(".")
        if rest:
            nested.setdefault(head, {})[rest] = value
        else:
            fields[head] = value
    fields.update({head: override(getattr(cfg, head), inner) for head, inner in nested.items()})
    return dataclasses.replace(cfg, **fields)


env_cfg.reward = override(env_cfg.reward, {name: float(value) for name, value in (item.split("=") for item in args.reward)})
train_cfg = ppo_cfg()
# ppo_cfg and the action_rate weight are set for a 100 Hz policy. At another rate keep the same
# horizon in seconds (gamma, lam) and the same action_rate cost per second for a smooth motion.
steps_ratio = POLICY_HZ / policy_hz  # policy step length relative to 100 Hz
train_cfg["algorithm"]["gamma"] = train_cfg["algorithm"]["gamma"] ** steps_ratio
train_cfg["algorithm"]["lam"] = train_cfg["algorithm"]["lam"] ** steps_ratio
background = env_cfg.reward.background
env_cfg.reward = dataclasses.replace(env_cfg.reward, background=dataclasses.replace(
    background, action_rate=dataclasses.replace(background.action_rate, weight=background.action_rate.weight / steps_ratio)))
if args.learning_rate is not None:
    train_cfg["algorithm"]["learning_rate"] = args.learning_rate
if args.entropy_coef is not None:
    train_cfg["algorithm"]["entropy_coef"] = args.entropy_coef

log_dir = args.log_dir or os.path.join("logs", time.strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.name}" if args.name else ""))
if rank == 0:
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "settings.json"), "w") as file:
        settings = {"device": args.device, "num_envs": args.num_envs, "processes": int(os.getenv("WORLD_SIZE", "1")),
                    "max_iterations": args.max_iterations, "rates": {"physics_hz": physics_hz, "policy_hz": policy_hz}, "seed": args.seed, "resume": args.resume, "shaping_decay": args.shaping_decay,
                    "ppo": train_cfg, "score": score_settings(env_cfg.score), "reward": dataclasses.asdict(env_cfg.reward)}
        json.dump(settings, file, indent=2)

env = RslRlEnv(DrumEnv(env_cfg), log_interval=train_cfg["num_steps_per_env"])
runner = Runner(env, train_cfg, log_dir=log_dir if rank == 0 else None, device=str(env.device))
if args.resume:
    runner.load(args.resume)
else:
    # 새 정책의 첫 행동을 0 근처로: 기본 초기화는 관절마다 최대 0.6 rad 치우친 행동을 내어
    # 스틱이 몸에 끼인 자세로 시작할 수 있음. 같은 seed라 모든 프로세스가 같은 값.
    last = [m for m in runner.alg.policy.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.mul_(0.01)
        last.bias.zero_()
if args.shaping_decay:
    env.set_shaping_decay(*args.shaping_decay, runner.current_learning_iteration)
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
