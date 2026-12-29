"""Golden test dump, as drum_robot_RL2's: the simulation driven by the exported policy.onnx for one
episode, with every step's raw inputs, observation and outputs, for the robot side to compare its
own observation builder against.

    python scripts/deploy/dump_golden.py --onnx models/elbow_song_P3/deploy/policy.onnx
    python scripts/deploy/dump_golden.py --onnx <deploy>/policy.onnx --stage 10 --seed 5
    python scripts/deploy/dump_golden.py --onnx <deploy>/policy.onnx --song data/songs/<song>.tsv --max_steps 3000

Reads obs_constants.json next to policy.onnx (rates, joint signs, rests). One robot, headless, no
action noise. Each policy step: the raw inputs of the graph (robot angles), policy.onnx run on them,
its action_mean (in USD angles) given to the environment. Stops at the end of the episode (or after
--max_steps). Also compares, per step, the observation the graph builds from the raw inputs with
the environment's and prints the largest difference.

golden.json (default: next to policy.onnx), with the keys of the robot server's golden tools
(_comment, task, onnx, seed, step_dt, motor_id_by_obs_index, joint_order, num_steps, steps; per step
step, t_score, joint_pos_motor_order, joint_vel_motor_order, raw, act, obs) and more:
    header  task, onnx, seed, stage or song, step_dt, joint_order, motor_id_by_obs_index, drum_names,
            start pose (robot angles), the score of the episode: notes (index, hand, time_s, drum,
            intensity) and rests (hand, time_s), reveal_s
    steps   step, t_score [s since the start], joint_pos_motor_order, joint_vel_motor_order (the
            newest frame, robot angles, index = motor id), raw (the six graph inputs), obs (the
            environment's, 478), act (action_mean), joint_target (the graph's), state
            (sim_joint_target: the environment's after the step; resolved: the notes answered or
            missed in the step as [index, hand, "correct" or "missed", hit time_s or null])
"""

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--onnx", required=True, help="policy.onnx of export_policy.py, obs_constants.json next to it.")
parser.add_argument("--out", default=None, help="Default: golden.json next to policy.onnx.")
parser.add_argument("--stage", type=int, default=8, help="Stage of the score (tasks/stages); ignored with --song.")
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--song", default=None, help="A MIDI file or .tsv table instead of a stage.")
parser.add_argument("--kick", default=None, help="With a MIDI --song: play its kick on this drum.")
parser.add_argument("--max_steps", type=int, default=0, help="0 = until the episode ends.")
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
from drum_robot.deploy.policy_graph import INPUTS, OUTPUTS
from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg, set_rates
from drum_robot.instruments.drum_cfg import DRUMS
from drum_robot.rl.rsl_rl_env import RslRlEnv
from drum_robot.tasks import stages
from drum_robot.tasks.score import NO_TICK

HANDS = ("L", "R")

onnx_path = os.path.abspath(args.onnx)
oc = json.load(open(os.path.join(os.path.dirname(onnx_path), "obs_constants.json")))
out = args.out or os.path.join(os.path.dirname(onnx_path), "golden.json")

cfg = DrumEnvCfg(num_envs=1)
cfg.sim.device = args.device
set_rates(cfg, round(1.0 / oc["sim_dt"]), round(1.0 / oc["policy_dt"]))
cfg.reward = dataclasses.replace(cfg.reward, hits_only=True)
cfg.score = dataclasses.replace(cfg.score, seed=args.seed, show_rests=oc["score_window"]["show_rests"],
                                window_by_time_s=oc["score_window"].get("window_by_time_s"), stages=stages.mix([args.stage]))
if args.song is not None:
    from score.reader import read_song
    song = read_song(args.song, args.kick)
    hit_times = len({start for start, _, _ in song.sheet.notes()})
    cfg.score = dataclasses.replace(cfg.score, max_hits=max(cfg.score.max_hits, hit_times),
                                    stages=((1.0, stages.StageCfg("song", song=args.song, kick=args.kick)),))
env = RslRlEnv(DrumEnv(cfg), log_interval=10 ** 9)
de = env.env
if list(de.joint_names) != oc["joint_order"]:
    raise RuntimeError(f"joint order {list(de.joint_names)} is not that of obs_constants.json {oc['joint_order']}")
graph = from_env.graph(de)
dir_t = graph.joint_dir.clone()
sign = dir_t.numpy()
motor = oc["motor_id_by_obs_index"]
session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
ids, ob, sc, mt = de.joint_ids, de.observation, de.score, de.matcher
H = oc["history_length"]
dt, physics_dt = oc["policy_dt"], oc["sim_dt"]
f = lambda t: np.asarray(t, dtype=np.float32).tolist()


def joints():
    """Newest frame in robot angles: (joint_pos, joint_vel)."""
    return (de.robot.data.joint_pos[0, ids].float().cpu() * dir_t).clone(), (de.robot.data.joint_vel[0, ids].float().cpu() * dir_t).clone()


def score_events():
    """The score of env 0 as notes and rests, from the score buffers after the reset."""
    notes, rests = [], []
    for s in range(int(sc.score_length[0])):
        for h in range(2):
            d = int(sc.drum_ids[0, s, h])
            if d >= 0:
                notes.append({"index": s, "hand": HANDS[h], "time_s": round(int(sc.hit_ticks[0, s]) * physics_dt, 6),
                              "drum": list(DRUMS)[d], "intensity": round(float(sc.intensity[0, s, h]), 6)})
    for r in range(sc.rest_ticks.shape[1]):
        for h in range(2):
            t = int(sc.rest_ticks[0, r, h])
            if t != NO_TICK:
                rests.append({"hand": HANDS[h], "time_s": round(t * physics_dt, 6)})
    return notes, sorted(rests, key=lambda x: (x["time_s"], x["hand"]))


obs = env.get_observations()
notes, rests = score_events()
q, qd = joints()
start_q = f(q)
q_hist, qd_hist = [q] * H, [qd] * H
steps, worst_obs, worst_target = [], 0.0, 0.0
limit = args.max_steps if args.max_steps > 0 else 10 ** 9
with torch.inference_mode():
    for i in range(limit):
        raw = {"joint_pos": torch.stack(q_hist)[None], "joint_vel": torch.stack(qd_hist)[None],
               "action_history": (ob.action.buffer[:1].float().cpu() * dir_t).clone(),
               "event_drum": sc.event_drum[:1].float().cpu().clone(), "time_to_event": sc.time_to_event[:1].float().cpu().clone(),
               "event_intensity": sc.event_intensity[:1].float().cpu().clone()}
        env_obs = obs["policy"][0].float().cpu().clone()
        worst_obs = max(worst_obs, float((graph.observation(*(raw[n] for n in INPUTS))[0] - env_obs).abs().max()))
        act, target = session.run(list(OUTPUTS), {n: raw[n].numpy() for n in INPUTS})
        before = mt.resolved()[0].cpu().clone()
        obs, _, dones, _ = env.step(torch.as_tensor(act * sign, device=env.device))
        done = bool(dones[0])
        sim_target = (de.joint_target[0, ids].float().cpu() * dir_t).numpy()
        if not done:  # at the end the reset puts the target back to the start pose
            worst_target = max(worst_target, float(np.abs(target[0] - sim_target).max()))
        resolved = []
        for s, h in torch.nonzero(mt.matched_now[0] | mt.missed_now[0]).tolist():
            correct = bool(mt.matched_now[0, s, h])
            resolved.append([s, HANDS[h], "correct" if correct else "missed",
                             round(int(mt.actual_tick[0, s, h]) * physics_dt, 6) if correct else None])
        newest = raw["joint_pos"][0, -1].tolist(), raw["joint_vel"][0, -1].tolist()
        jp_motor, jv_motor = [0.0] * len(motor), [0.0] * len(motor)
        for k, m in enumerate(motor):
            jp_motor[m], jv_motor[m] = newest[0][k], newest[1][k]
        steps.append({"step": i, "t_score": round(i * dt, 6), "joint_pos_motor_order": jp_motor, "joint_vel_motor_order": jv_motor,
                      "raw": {n: f(raw[n][0]) for n in INPUTS}, "obs": f(env_obs), "act": f(act[0]), "joint_target": f(target[0]),
                      "state": {"sim_joint_target": f(sim_target), "resolved": resolved, "done": done}})
        if done:
            print(f"[dump_golden] episode ended at step {i}", flush=True)
            break
        q, qd = joints()
        q_hist, qd_hist = q_hist[1:] + [q], qd_hist[1:] + [qd]

payload = {
    "_comment": "Written by scripts/deploy/dump_golden.py. Robot angles (USD x joint_usd_dir); obs is the environment's.",
    "task": f"song {args.song}" if args.song else f"stage {args.stage}",
    "onnx": onnx_path, "seed": args.seed, "stage": None if args.song else args.stage, "song": args.song,
    "step_dt": dt, "physics_dt": physics_dt, "history_length": H,
    "joint_order": oc["joint_order"], "motor_id_by_obs_index": motor, "joint_usd_dir": oc["joint_usd_dir"],
    "drum_names": list(DRUMS), "start_joint_pos_obs_order": start_q,
    "reveal_s": round(int(sc.reveal_ticks[0]) * physics_dt, 6), "notes": notes, "rests": rests,
    "num_steps": len(steps), "steps": steps,
}
with open(out, "w") as fh:
    json.dump(payload, fh)
    fh.write("\n")
answered = sum(1 for s in steps for r in s["state"]["resolved"] if r[2] == "correct")
missed = sum(1 for s in steps for r in s["state"]["resolved"] if r[2] == "missed")
print(f"RESULT golden {out}: {len(steps)} steps, {os.path.getsize(out) / 2 ** 20:.1f} MB, {len(notes)} notes "
      f"({answered} answered, {missed} missed), {len(rests)} rests")
print(f"RESULT graph observation vs environment: largest difference {worst_obs:.2e}")
print(f"RESULT graph joint_target vs environment: largest difference {worst_target:.2e}")
print(f"RESULT next: verify_export.py --checkpoint <model>.pt --onnx {onnx_path} --golden {out}")
sys.stdout.flush()
os._exit(0)
