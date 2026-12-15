"""Check the drum environment without learning: zero action, a strike, reset, time limit, speed.

    python scripts/checks/check_env.py --headless                    # 1 environment
    python scripts/checks/check_env.py --headless --num_envs 1024
"""

import argparse
import dataclasses
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the drum environment.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--speed_steps", type=int, default=200, help="Policy steps of the speed measurement.")
parser.add_argument("--max_hits", type=int, default=None, help="Hit times a score can hold; default: as in ScoreCfg.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch

from drum_robot.env.drum_env import EVENT_FIELDS, DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg
from drum_robot.tasks.score.score import replace_all
from drum_robot.sensors.contact_cfg import STICK_PARTS, ZONES
from drum_robot.state import stick_state

EPISODE_S = 1.0  # short, to see the time limit; longer than the strike of section 3


def say(text=""):
    print(text, flush=True)


def verdict(ok):
    return "OK" if ok else "FAILED"


def events_text(env, e=0):
    """Events of the last policy step in environment e: 'kind stick>drum/zone @physics step'."""
    out = []
    for kind in ("hit", "off_center", "tip_bad_zone", "body_touch"):
        for k, stick, zone in env.events[kind][:, e].nonzero().tolist():
            extra = f" {env.events['hit_speed'][k, e, stick, zone].item():.2f} m/s" if kind != "body_touch" else ""
            out.append(f"{kind} {('left', 'right')[stick]}>{'/'.join(ZONES[zone])} @{k + 1}{extra}")
    return ", ".join(out) or "-"


# Poses with the tip 5 cm above the centre of the drum, the wrist 0.3 rad further down
# (the left wrist lowers the stick with a positive angle, the right one with a negative angle).
STRIKE = {
    "left_shoulder_1": -1.212, "left_shoulder_2": -0.642, "left_elbow": 1.637, "left_wrist": -0.227 + 0.3,  # snare
    "right_shoulder_1": -1.582, "right_shoulder_2": 0.722, "right_elbow": -1.613, "right_wrist": 0.331 - 0.3,  # floor tom
}
STRIKE_STEPS = 60  # policy steps: the arms first have to travel there from the start pose


def main():
    cfg = DrumEnvCfg(num_envs=args.num_envs, episode_length_s=EPISODE_S)
    if args.max_hits is not None:
        cfg.score = replace_all(cfg.score, max_hits=args.max_hits)
    env = DrumEnv(cfg)
    n, a, d = env.num_envs, env.num_actions, env.cfg.decimation
    robot = env.robot
    zero = torch.zeros(n, a, device=env.device)

    say("=== 1. Setup ===")
    say(f"environments {n}, device {env.device}, physics {env.physics_dt * 1e3:.1f} ms x {d} = policy {env.policy_dt * 1e3:.0f} ms, "
        f"episode {env.max_episode_steps} policy steps")
    say("action  joint               default [rad]  scale [rad]  target lead [rad]  limits [rad]")
    for i, name in enumerate(env.joint_names):
        j = env.joint_ids[i]
        say(f"{i:6d}  {name:18s} {env.default_joint_pos[0, j].item():+13.3f}  {env.action_scale:11.4f}  {env.max_lead[i].item():17.3f}  "
            f"{env.joint_low[i].item():+.2f} .. {env.joint_high[i].item():+.2f}")
    say("event buffers: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in env.events.items()))
    start_tip = stick_state.tip_position(robot, env.tip_ids).clone()
    start_error = (robot.data.joint_pos - env.default_joint_pos).abs().max().item()
    say(f"after the first reset: joints within {start_error:.1e} rad of the default pose, tips at "
        f"{[round(x, 3) for x in (start_tip[0, 0] - env.scene.env_origins[0]).tolist()]} (left), "
        f"{[round(x, 3) for x in (start_tip[0, 1] - env.scene.env_origins[0]).tolist()]} (right)")

    say()
    say("=== 2. Zero action for 0.4 s: the motors hold the default pose ===")
    touched = False
    for _ in range(20):
        env.step(zero)
        touched |= bool(env.events["tip_onset"].any() or env.events["body_touch"].any())
    error = (robot.data.joint_pos - env.default_joint_pos)[:, env.joint_ids].abs().amax(dim=0)
    say("largest joint error [rad]: " + ", ".join(f"{name} {e.item():.4f}" for name, e in zip(env.joint_names, error)))
    say(f"stick touched a drum: {touched}")

    say()
    say(f"=== 3. Left stick to the snare, right stick to the floor tom, held for {STRIKE_STEPS} policy steps ===")
    env.reset()
    action = zero.clone()
    for name, angle in STRIKE.items():
        i = env.joint_names.index(name)
        action[:, i] = (angle - env.default_joint_pos[0, env.joint_ids[i]]) / env.action_scale
    hits_zone, hits_drum, same = 0, 0, True
    counts_before = env.detector.hit_count.clone()
    for k in range(STRIKE_STEPS):
        measured = robot.data.joint_pos[:, env.joint_ids].clone()
        env.step(action)
        if k == 0:
            raw = env.default_joint_pos[:, env.joint_ids] + env.action_scale * action
            expected = torch.clamp(raw, measured - env.max_lead, measured + env.max_lead).clamp(env.joint_low, env.joint_high)
            held = int((expected != raw).sum())
            say(f"joint target = default + scale x action, kept within the lead of the measured angle and the limits: "
                f"{verdict(torch.allclose(env.joint_target[:, env.joint_ids], expected))} ({held} of {raw.numel()} targets were held back)")
            say(f"physics step numbers in the buffer after the first step: {env.events['physics_step'][:, 0].tolist()}")
        text = events_text(env)
        if text != "-":
            say(f"policy step {k + 1}, environment 0: {text}")
        hits_zone += int(env.events["hit"].sum())
        hits_drum += int(env.hits_per_drum().sum())
        same &= bool((env.events["hit"] == env.events["hit"][:, :1]).all())
    counted = int((env.detector.hit_count - counts_before).sum())
    say(f"hits in the buffers, all environments: {hits_zone} by zone, {hits_drum} by drum; the detector counted {counted}: {verdict(hits_zone == counted)}; "
        f"same in every environment: {verdict(same)}")
    onset_steps = env.events["tip_resting"].any(dim=-1)  # (D, N): a tip is on a drum
    history = env.contact_force_history()
    now = torch.stack([env.scene[f'{part}_contact'].data.force_matrix_w[:, 0] for part in STICK_PARTS], dim=1)
    force_at_onset = history.norm(dim=-1).sum(dim=(-1, -2)) > 0  # (D, N)
    say(f"force history {tuple(history.shape)}: newest entry equals the sensors now: {verdict(torch.equal(history[-1], now))}; "
        f"a force at every step where a tip rests on a drum ({int(onset_steps.sum())} steps): {verdict(bool(force_at_onset[onset_steps].all()))}")

    say()
    say("=== 4. Reset of one environment ===")
    env.reset()
    torch.manual_seed(0)
    for _ in range(10):
        env.step(0.5 * torch.randn(n, a, device=env.device))
    if n > 1:
        before = robot.data.joint_pos.clone()
        steps_before = env.episode_step.clone()
        counts_before = env.detector.hit_count.clone()
        env.reset(torch.tensor([0], device=env.device))
        pose_ok = torch.allclose(robot.data.joint_pos[0], env.default_joint_pos[0], atol=1e-6) and float(robot.data.joint_vel[0].abs().max()) == 0.0
        tip_ok = torch.allclose(stick_state.tip_position(robot, env.tip_ids)[0], start_tip[0], atol=1e-4)
        state_ok = env.episode_step[0].item() == 0 and not env.detector.hit_count[0].any() and not env.actions[0].any()
        others_ok = (torch.equal(robot.data.joint_pos[1:], before[1:]) and torch.equal(env.episode_step[1:], steps_before[1:])
                     and torch.equal(env.detector.hit_count[1:], counts_before[1:]))
        say(f"environment 0: default pose at rest {verdict(pose_ok)}, tips back at their start position before any physics step {verdict(tip_ok)}, "
            f"counters cleared {verdict(state_ok)}")
        say(f"the other environments: unchanged {verdict(others_ok)}; episode steps now {env.episode_step[:4].tolist()}")
    else:
        say("skipped: needs more than one environment")

    say()
    say(f"=== 5. Time limit ({EPISODE_S} s = {env.max_episode_steps} policy steps), random actions ===")
    fired = []
    start_steps = env.episode_step.clone()
    for k in range(env.max_episode_steps + 5):
        terminated, truncated = env.step(0.5 * torch.randn(n, a, device=env.device))
        if truncated.any():
            fired.append((k + 1, int(truncated.sum())))
            after_ok = bool((env.episode_step[truncated] == 0).all()) and torch.allclose(
                robot.data.joint_pos[truncated], env.default_joint_pos[truncated], atol=1e-6)
            due_ok = bool(((start_steps + k + 1 == env.max_episode_steps) == truncated).all()) if len(fired) <= 2 else True
            say(f"step {k + 1}: truncated {int(truncated.sum())} of {n}, terminated {int(terminated.sum())}; "
                f"exactly those that were due {verdict(due_ok)}; reset to the default pose {verdict(after_ok)}")
    say(f"truncations at (step, environments): {fired}")

    say()
    low = (robot.data.joint_pos[:, env.joint_ids] < env.joint_low - 1e-3).any().item()
    high = (robot.data.joint_pos[:, env.joint_ids] > env.joint_high + 1e-3).any().item()
    say(f"a joint outside its limits after the random actions: {low or high}")

    say()
    say("=== 6. Speed, random actions ===")
    env.reset()
    for _ in range(5):
        env.step(0.5 * torch.randn(n, a, device=env.device))
    torch.cuda.synchronize() if "cuda" in str(env.device) else None
    t0 = time.perf_counter()
    ended = torch.zeros(args.speed_steps, device=env.device)  # environments reset at each step
    for k in range(args.speed_steps):
        terminated, truncated = env.step(0.5 * torch.randn(n, a, device=env.device))
        ended[k] = (terminated | truncated).sum()
    torch.cuda.synchronize() if "cuda" in str(env.device) else None
    elapsed = time.perf_counter() - t0
    per_step = elapsed / args.speed_steps
    say(f"{args.speed_steps} policy steps in {elapsed:.1f} s: {per_step * 1e3:.1f} ms per policy step ({per_step / d * 1e3:.2f} ms per physics step), "
        f"{n / per_step:,.0f} environment steps/s, {n * env.policy_dt / per_step:.1f} x real time in total")
    # Where the time of a physics step goes.
    sync = torch.cuda.synchronize if "cuda" in str(env.device) else (lambda: None)
    say(f"score buffers: {env.score.hit_ticks.shape[1]} hit times, {int(env.score.score_length.max())} in use; "
        f"resets: at {(ended > 0).float().mean().item():.1%} of the steps, {ended.mean().item():.1f} environments per step on average")
    parts = {"write + physics": 0.0, "scene update (sensors)": 0.0, "stick state + hit detector + buffers": 0.0, "hit matcher": 0.0}
    rounds = 200
    for k in range(rounds):
        sync(); t = time.perf_counter()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        sync(); parts["write + physics"] += time.perf_counter() - t; t = time.perf_counter()
        env.scene.update(env.physics_dt)
        sync(); parts["scene update (sensors)"] += time.perf_counter() - t; t = time.perf_counter()
        hits = env.detector.step(stick_state.contact_forces(env.scene), stick_state.tip_position(robot, env.tip_ids),
                                 stick_state.tip_velocity(robot, env.tip_ids),
                                 *stick_state.wrist_swing(robot, env.tip_ids, env.wrist_ids, env.elbow_ids))
        for name, field in EVENT_FIELDS.items():
            env.events[name][k % d] = getattr(hits, field)
        sync(); parts["stick state + hit detector + buffers"] += time.perf_counter() - t; t = time.perf_counter()
        if k % d == 0:
            env.matcher.begin()
        env.matcher.step(hits.physics_step, hits.hit, hits.speed, hits.distance, hits.swing_speed, hits.angle)
        sync(); parts["hit matcher"] += time.perf_counter() - t
    say("per physics step: " + ", ".join(f"{name} {value / rounds * 1e3:.2f} ms" for name, value in parts.items()))
    # Once per policy step, and a reset.
    tips = stick_state.tip_position(robot, env.tip_ids)
    resting = env.events["tip_resting"] | env.events["body_resting"]
    sync(); t = time.perf_counter()
    for _ in range(rounds):
        env.reward.compute(tips, env.robot.data.joint_pos[:, env.waist_joint], env.robot.data.joint_vel[:, env.waist_joint], env.joint_range_pos(), resting, env.actions, env.last_actions, env.joint_work.work, env.joint_work.limited, env.stick_near, env.events["bad_contact"],
                           env.sticks.tip_velocity(), env.sticks.link_pos[:, 2:4])
    sync(); reward_time = (time.perf_counter() - t) / rounds
    few = env.all_envs[:max(1, n // 100)]
    resets = {}
    for name, ids in (("all environments", env.all_envs), (f"{len(few)} of them", few)):
        sync(); t = time.perf_counter()
        for _ in range(10):
            env.reset(ids)
        sync(); resets[name] = (time.perf_counter() - t) / 10
    say(f"per policy step: reward {reward_time * 1e3:.2f} ms; one reset: "
        + ", ".join(f"{name} {value * 1e3:.2f} ms" for name, value in resets.items()))
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
