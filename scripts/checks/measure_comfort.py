"""Play a checkpoint without noise on stages 1-8 and report:
- recall, waist_lead, waist_play_rms; recall per hand and drum
- shoulder angles: share outside COMFORT_DEG and mean degrees outside, all steps and in approach
- energy (joint work) per joint, share and total per second
- per approach (a hand's target changes): when the waist and the arm start to bring the tip toward
  the target, each measured as 2 cm along the direction to the target:
    waist part = the start tip turned about the waist axis by the waist angle change
    arm part   = the tip minus the waist part
  waist first / together (within 20 ms) / arm first, by the distance to the target
"""
import argparse, dataclasses, time
T0 = time.time()
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--checkpoint"); p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--physics_hz", type=int, default=None); p.add_argument("--policy_hz", type=int, default=None)
p.add_argument("--rests", action="store_true", help="show rests in the window (models from 12-22 16:37 on)")
AppLauncher.add_app_launcher_args(p); args = p.parse_args()
app = AppLauncher(args).app
import math, torch
from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg
from drum_robot.rl.ppo_cfg import ppo_cfg
from drum_robot.rl.rsl_rl_env import RslRlEnv
from drum_robot.rl.runner import Runner
from drum_robot.tasks import stages
from drum_robot.state import stick_state
from drum_robot.rewards.background.arm_comfort import COMFORT_DEG
from score.base import DRUMS

cfg = DrumEnvCfg(num_envs=args.num_envs); cfg.sim.device = args.device
from drum_robot.env.env_cfg import rates_of_run, set_rates
_hz = rates_of_run(args.checkpoint); set_rates(cfg, args.physics_hz or _hz[0], args.policy_hz or _hz[1])
print("rates", args.physics_hz or _hz[0], args.policy_hz or _hz[1], flush=True)
cfg.score = dataclasses.replace(cfg.score, seed=7, stages=stages.mix([1, 2, 3, 4, 5, 6, 7, 8]), show_rests=args.rests)
env = RslRlEnv(DrumEnv(cfg), log_interval=10**9)
runner = Runner(env, ppo_cfg(), log_dir=None, device=str(env.device)); runner.load(args.checkpoint, load_optimizer=False)
policy = runner.get_inference_policy(device=str(env.device))
de = env.env; obs = env.get_observations(); obs = obs[0] if isinstance(obs, tuple) else obs
dev, N = de.device, de.num_envs
names = list(de.joint_names); A = len(names)
W = names.index("waist_joint")
waist_body = de.robot.find_bodies("waist")[0][0]
drum_pos = de.reward.drum_pos  # (N, M, 3)
SH = {n: names.index(n) for n in COMFORT_DEG}
print("env ready", round(time.time() - T0), flush=True)

def angles():
    return torch.rad2deg(de.robot.data.joint_pos[:, de.joint_ids])

def turn(points, centre, dtheta):
    """points (K, 3) turned about the vertical axis through centre (K, 3) by dtheta (K,) [rad]."""
    v = points - centre
    c, s = torch.cos(dtheta), torch.sin(dtheta)
    return centre + torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], dim=1)

MOVE = 0.02  # [m] along the direction to the target
dt = de.policy_dt
p0 = torch.zeros(N, 2, 3, device=dev); th0 = torch.zeros(N, 2, device=dev); target = torch.zeros(N, 2, 3, device=dev)
dist0 = torch.zeros(N, 2, device=dev); on_w = torch.full((N, 2), -1.0, device=dev); on_a = torch.full((N, 2), -1.0, device=dev)
last_tick = de.score.next_tick[:, 0].clone()
rows = []  # (distance, waist onset before hit, arm onset before hit) [m, s, s]
out_all = {n: [0.0, 0.0, 0] for n in SH}; out_app = {n: [0.0, 0.0, 0] for n in SH}  # outside count, degrees sum, steps
work = torch.zeros(A, device=dev)

def start(mask, h, tips, waist_th, waist_c):
    drum = de.score.next_drum[:, 0, h].clamp(min=0)
    tgt = drum_pos[torch.arange(N, device=dev), drum]
    p0[mask, h] = tips[mask, h]; th0[mask, h] = waist_th[mask]; target[mask, h] = tgt[mask]
    dist0[mask, h] = (tgt - tips[:, h]).norm(dim=-1)[mask]
    on_w[mask, h] = -1.0; on_a[mask, h] = -1.0
    centre[mask, h] = waist_c[mask]

centre = torch.zeros(N, 2, 3, device=dev)
with torch.inference_mode():
    tips = stick_state.tip_position(de.robot, de.tip_ids); th = de.robot.data.joint_pos[:, de.joint_ids[W]]
    wc = de.robot.data.body_link_pos_w[:, waist_body]
    for h in range(2):
        start(torch.ones(N, dtype=torch.bool, device=dev), h, tips, th, wc)
    for step in range(args.steps):
        obs, _, dones, *_ = env.step(policy(obs))
        done = dones.bool()
        tips = stick_state.tip_position(de.robot, de.tip_ids); th = de.robot.data.joint_pos[:, de.joint_ids[W]]
        wc = de.robot.data.body_link_pos_w[:, waist_body]
        a = angles(); seg = de.reward.phase.segments
        work += de.joint_work.work.sum(dim=0)
        for n, col in SH.items():
            h = 0 if n.startswith("left") else 1
            lo, hi = COMFORT_DEG[n]
            e = torch.maximum(lo - a[:, col], a[:, col] - hi).clamp(min=0)
            for acc, m in ((out_all[n], torch.ones(N, dtype=torch.bool, device=dev)), (out_app[n], seg["approach"][:, h] > 0.5)):
                acc[0] += (e[m] > 0).sum().item(); acc[1] += e[m].sum().item(); acc[2] += m.sum().item()
        s = float(step)
        for h in range(2):
            u = target[:, h] - p0[:, h]; u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            waist_part = turn(p0[:, h], centre[:, h], th - th0[:, h])
            gw = ((waist_part - p0[:, h]) * u).sum(-1); ga = ((tips[:, h] - waist_part) * u).sum(-1)
            on_w[:, h] = torch.where((on_w[:, h] < 0) & (gw > MOVE), s, on_w[:, h])
            on_a[:, h] = torch.where((on_a[:, h] < 0) & (ga > MOVE), s, on_a[:, h])
            tick = de.score.next_tick[:, 0, h]
            changed = tick != last_tick[:, h]
            ended = changed & (last_tick[:, h] >= 0) & ~done
            for e in ended.nonzero().flatten().tolist():
                rows.append((dist0[e, h].item(), (s - on_w[e, h].item()) * dt if on_w[e, h] >= 0 else None,
                             (s - on_a[e, h].item()) * dt if on_a[e, h] >= 0 else None))
            start(changed | done, h, tips, th, wc)
            last_tick[:, h] = tick
        if step % 500 == 0:
            print("step", step, round(time.time() - T0), flush=True)

m = de.metrics(clear=True)
print("RESULT recall", round(m.get("recall", float("nan")), 3), "waist_lead", round(m.get("waist_lead", float("nan")), 3),
      "waist_play_rms", round(m.get("waist_play_rms", float("nan")), 3))
hand = {k: v for k, v in m.items() if k.startswith("recall_hand/")}
low = sorted(hand.items(), key=lambda kv: kv[1])[:6]
print("RESULT lowest recall per hand and drum:", ", ".join(f"{k.split('/')[1]} {v:.3f}" for k, v in low))
print("RESULT shoulders: share outside the comfortable range, mean degrees outside (when outside); all steps | approach")
for n in SH:
    o, d, c = out_all[n]; oa, da, ca = out_app[n]
    print(f"RESULT   {n:18s} {o / max(c, 1):5.0%} {d / max(o, 1):5.1f} deg | {oa / max(ca, 1):5.0%} {da / max(oa, 1):5.1f} deg")
tw = work.sum().item()
print(f"RESULT energy: joint work {tw / (args.steps * dt * N):.1f} J/s per robot; share per joint:")
print("RESULT   " + ", ".join(f"{names[j]} {work[j].item() / tw:.0%}" for j in sorted(range(A), key=lambda j: -work[j].item())))
print("RESULT approaches: waist first / together (within 20 ms) / arm first, by start distance to the target")
for lo, hi in ((0.0, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 9.0)):
    g = [(w, a_) for d, w, a_ in rows if lo <= d < hi]
    both = [(w, a_) for w, a_ in g if w is not None and a_ is not None]
    wf = sum(1 for w, a_ in both if w - a_ > 0.02); tg = sum(1 for w, a_ in both if abs(w - a_) <= 0.02)
    af = len(both) - wf - tg
    only_w = sum(1 for w, a_ in g if w is not None and a_ is None); only_a = sum(1 for w, a_ in g if a_ is not None and w is None)
    k = max(len(both), 1)
    mw = sum(w for w, _ in both) / k; ma = sum(a_ for _, a_ in both) / k
    print(f"RESULT   {lo:.2f}-{hi:.2f} m  n {len(g):5d}  both {len(both):5d}: waist first {wf / k:4.0%}  together {tg / k:4.0%}"
          f"  arm first {af / k:4.0%}  (waist {mw:.3f} s, arm {ma:.3f} s before the hit)  only waist {only_w}  only arm {only_a}")
import os, sys
sys.stdout.flush(); os._exit(0)
