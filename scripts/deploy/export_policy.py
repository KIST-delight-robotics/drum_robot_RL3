"""Export a policy for the real robot, in the form drum_robot_RL2 exported it.

    python scripts/deploy/export_policy.py --checkpoint models/elbow_song_P3/model_16400.pt
    python scripts/deploy/export_policy.py --checkpoint logs/<run>/model_<it>.pt --out deploy/<name>

Writes to --out (default: deploy/ next to the checkpoint):
    policy.onnx          drum_robot/deploy/policy_graph.py: raw inputs > observation (normalisation,
                         clamp) > actor mean > action_mean and joint_target; constants baked in
    obs_constants.json   what the robot side needs: joint order and motor ids, joint signs, limits,
                         start pose, target lead, gains, rates, observation layout, score window rules

Then: dump_golden.py (the simulation driven by policy.onnx, golden.json) and verify_export.py
(policy.onnx against the trained actor on golden.json). Install on the robot only after both pass.

Angles are robot joint angles (USD angle x joint_usd_dir, drum_robot/deploy/conventions.py), as in
drum_robot_RL2; positions are in the waist frame (origin at the waist joint, x right, y forward,
z up). Starts Isaac Sim headless with one robot to read the constants the environment computes
(target lead, limits, start pose). The checkpoint's settings.json gives the rates, whether rests
are shown and when a note leaves the window. Checks the graph against onnxruntime on random inputs; exit 1 on a mismatch.
"""

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="A model_<iteration>.pt with its settings.json next to it.")
parser.add_argument("--out", default=None, help="Output folder; default: deploy/ next to the checkpoint.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
simulation_app = AppLauncher(args).app

import dataclasses
import sys

import numpy as np
import onnxruntime as ort
import torch

from drum_robot.deploy import from_env
from drum_robot.deploy.conventions import DRUM_ID, MOTOR_ID, SERVER_TICK_S
from drum_robot.deploy.policy_graph import INPUTS, OUTPUTS, actor_from
from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg, rates_of_run, set_rates
from drum_robot.instruments.drum_cfg import DRUMS
from drum_robot.tasks.stages import StageCfg

OPSET = 17
ORT_TOLERANCE = 1e-5  # graph in torch vs onnxruntime, float32 on the CPU
RANDOM_CASES = 64

checkpoint = os.path.abspath(args.checkpoint)
out = args.out or os.path.join(os.path.dirname(checkpoint), "deploy")
os.makedirs(out, exist_ok=True)
settings_path = os.path.join(os.path.dirname(checkpoint), "settings.json")
settings = json.load(open(settings_path)) if os.path.exists(settings_path) else {}
show_rests = settings.get("score", {}).get("show_rests", True)
window = settings.get("score", {}).get("window_by_time_s")

cfg = DrumEnvCfg(num_envs=1)
cfg.sim.device = args.device
physics_hz, policy_hz = rates_of_run(checkpoint)
set_rates(cfg, physics_hz, policy_hz)
cfg.reward = dataclasses.replace(cfg.reward, hits_only=True)
cfg.score = dataclasses.replace(cfg.score, show_rests=show_rests, window_by_time_s=window)
de = DrumEnv(cfg)

state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
graph = from_env.graph(de, actor_from(state))
c = graph.state_dict()
names = list(de.joint_names)
H, A = cfg.observation.history_length, de.num_actions
W, M = cfg.observation.future_events, c["drum_pos"].shape[0]
shapes = {"joint_pos": [1, H, A], "joint_vel": [1, H, A], "action_history": [1, H, A],
          "event_drum": [1, W, 2, M], "time_to_event": [1, W, 2], "event_intensity": [1, W, 2]}
if list(DRUMS) != list(DRUM_ID):
    raise RuntimeError(f"drum order {list(DRUMS)} is not RL2's {list(DRUM_ID)}")
if set(names) != set(MOTOR_ID):
    raise RuntimeError(f"joints {names} are not RL2's {sorted(MOTOR_ID)}")

# -- policy.onnx and the check against onnxruntime --------------------------------------------------
onnx_path = os.path.join(out, "policy.onnx")
dummy = tuple(torch.zeros(shapes[n]) for n in INPUTS)
torch.onnx.export(graph, dummy, onnx_path, input_names=list(INPUTS), output_names=list(OUTPUTS), opset_version=OPSET, dynamo=False)
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
gen = torch.Generator().manual_seed(0)
low_r = torch.where(c["joint_dir"] > 0, c["joint_low"], -c["joint_high"])
high_r = torch.where(c["joint_dir"] > 0, c["joint_high"], -c["joint_low"])
worst = 0.0
for _ in range(RANDOM_CASES):
    q = low_r + (high_r - low_r) * torch.rand(1, H, A, generator=gen)
    drum = torch.nn.functional.one_hot(torch.randint(0, M, (1, W, 2), generator=gen), M).float()
    drum *= (torch.rand(1, W, 2, 1, generator=gen) > 0.3)  # some rests or no event
    has = drum.sum(-1) > 0
    inputs = (q, torch.randn(1, H, A, generator=gen) * 5, torch.randn(1, H, A, generator=gen), drum,
              torch.where(has, torch.rand(1, W, 2, generator=gen) * 8 - 0.05, 0.0), torch.where(has, torch.rand(1, W, 2, generator=gen), 0.0))
    with torch.no_grad():
        want = graph(*inputs)
    got = session.run(list(OUTPUTS), {n: x.numpy() for n, x in zip(INPUTS, inputs)})
    worst = max(worst, max(float(np.abs(g - w.numpy()).max()) for g, w in zip(got, want)))

# -- obs_constants.json --------------------------------------------------------------------------
lst = lambda t: [round(float(x), 6) + 0.0 for x in torch.as_tensor(t).reshape(-1)]  # + 0.0: no -0.0
groups = {}
for group, actuator in de.robot.actuators.items():
    if set(actuator.joint_names) & set(names):
        groups[group] = {"joints": [n for n in actuator.joint_names if n in names], "model": type(actuator.cfg).__name__,
                         "stiffness": float(actuator.stiffness[0, 0]), "damping": float(actuator.damping[0, 0]),
                         "effort_limit_sim": float(actuator.effort_limit[0, 0]), "velocity_limit_sim": float(actuator.velocity_limit[0, 0]),
                         "saturation_effort": getattr(actuator.cfg, "saturation_effort", None)}
stage = StageCfg("one")
policy_dt = 1.0 / policy_hz
stride = policy_dt / SERVER_TICK_S
if abs(stride - round(stride)) > 1e-9:
    raise RuntimeError(f"policy_dt {policy_dt} s is not a whole number of server ticks of {SERVER_TICK_S} s")
constants = {
    "_comment": "Written by scripts/deploy/export_policy.py; export again rather than edit.",
    "checkpoint": checkpoint.split(os.sep + "logs" + os.sep)[-1] if os.sep + "logs" + os.sep in checkpoint else os.path.basename(checkpoint),
    "obs_dim": de.observation.size, "act_dim": A, "opset": OPSET,
    "graph_input_names": list(INPUTS), "graph_input_shapes": shapes, "graph_output_names": list(OUTPUTS),
    "graph_does_normalization": True,
    "angle_frame": "robot joint angle = USD angle x joint_usd_dir, as drum_robot_RL2 (inputs and outputs)",
    "position_frame": "waist_relative_meters",
    "obs_layout": {k: [v.start, v.stop - v.start] for k, v in de.observation.slices.items()},
    "joint_order": names,
    "joint_order_source": "Isaac articulation order (DrumEnv.joint_names), the order of every per-joint input and output",
    "motor_id_by_obs_index": [MOTOR_ID[n] for n in names],
    "joint_name_to_motor_id": {n: MOTOR_ID[n] for n in names},
    "joint_usd_dir": [int(x) for x in c["joint_dir"]],
    "joint_limit_low_rad": lst(low_r), "joint_limit_high_rad": lst(high_r),
    "joint_limit_note": "targets are kept within these (robot angles), as in the training",
    "action_scale": float(c["action_scale"]),
    "action_scale_by_obs_index": [float(c["action_scale"])] * A,
    "max_lead_by_obs_index": lst(c["target_lead"]),
    "action_note": "Not RL2's accumulated target. joint_target = clamp(clamp(start + action_scale * action_mean, "
                   "q_now - max_lead, q_now + max_lead), low, high), q_now = newest joint_pos frame; the graph outputs it. "
                   "Send joint_target to the drives and hold it for policy_dt; do not accumulate.",
    "history_note": "joint_pos, joint_vel, action_history: last history_length policy steps, oldest first. A frame = the "
                    "joints read at that step (the newest = now) and the action_mean chosen at that step. At the start "
                    "every frame = the joints read then, every action 0.",
    "history_length": H,
    "drum_names": list(DRUMS), "drum_ids": [DRUM_ID[n] for n in DRUMS],
    "train_drum_pos_waist_frame_m": [lst(p) for p in c["drum_pos"]],
    "train_drum_normal": [lst(n) for n in c["drum_normal"]],
    "policy_tick_stride": int(round(stride)), "server_tick_s": SERVER_TICK_S,
    "policy_dt": round(policy_dt, 12), "train_step_dt": round(policy_dt, 12),
    "sim_dt": round(1.0 / physics_hz, 12), "decimation": cfg.decimation,
    "actuator_gains": groups,
    "action_delay_steps_min": 0, "action_delay_steps_max": 0,
    "train_start_pose": {"joint_pos_rad_obs_order": lst(c["start_pos"] * c["joint_dir"]),
                         "note": "every episode starts at this pose, without noise"},
    "score_window": {
        "future_events": W, "time_scale_s": float(c["time_scale"]), "max_time_s": float(c["max_time"]),
        "show_rests": show_rests,
        "per_hand": "each hand (0 left, 1 right) its next future_events events, earliest first: its open notes and, "
                    "with show_rests, its rests not started yet (event_drum all 0, intensity 0); zeros where none",
        "time_to_event": "[s] from now; negative while a note is late but still open; 0 where no event",
        "window_by_time_s": window,
        "open_note": ("a note stays until answered (a hit on its drum by its hand within timing_tolerance_s of its time, "
                      "tip at least min_hit_speed) or missed (its time + timing_tolerance_s went by, or its drum hit by its "
                      "hand up to early_fail_s too early)") if window is None else
                     (f"a note stays until its time + window_by_time_s ({window} s), hit or not: no hit sensing needed"),
        "timing_tolerance_s": de.cfg.matcher.timing_tolerance_s, "early_fail_s": de.cfg.matcher.early_fail_s,
        "min_hit_speed_m_s": de.cfg.matcher.min_hit_speed,
        "reveal_s": stage.reveal_s, "lead_in_s": stage.lead_in_s, "tail_s": stage.tail_s,
        "reveal": "nothing is shown until reveal_s before the first note; the first note comes lead_in_s after the start",
    },
    "_normalization_in_graph": {
        "note": "The robot side does not normalise; reference and checks only. USD angles.",
        "joint_center": lst(c["joint_center"]), "joint_half_range": lst(c["joint_half_range"]),
        "joint_vel_scale": float(c["joint_vel_scale"]), "obs_clamp": float(c["obs_limit"]),
        "time": "min(time_to_event, max_time_s) / time_scale_s",
    },
    "check_torch_vs_ort": {"cases": RANDOM_CASES, "largest_difference": worst, "tolerance": ORT_TOLERANCE,
                           "passed": worst <= ORT_TOLERANCE},
}
with open(os.path.join(out, "obs_constants.json"), "w") as f:
    json.dump(constants, f, indent=1, ensure_ascii=False)
print(f"RESULT out {out}")
print(f"RESULT torch vs onnxruntime, {RANDOM_CASES} random inputs: largest difference {worst:.2e} (allowed {ORT_TOLERANCE:.0e})")
print(f"RESULT {'PASSED' if worst <= ORT_TOLERANCE else 'FAILED'}; next: dump_golden.py --onnx {onnx_path}")
sys.stdout.flush()
os._exit(0 if worst <= ORT_TOLERANCE else 1)
