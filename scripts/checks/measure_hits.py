"""Measure what a stroke of the left stick looks like, from a light touch to a hard hit.

The numbers are for deciding what counts as a hit and what an intensity means; nothing
is decided here. Every environment makes one stroke: the arm goes above the drum, the
wrist lifts the stick by `lift`, then the wrist target is put `depth` below the pose that
has the tip 5 cm above the drum, and held. A small depth barely reaches the surface; a
large one drives the wrist at its torque limit.

    python scripts/checks/measure_hits.py --headless                 # snare
    python scripts/checks/measure_hits.py --headless --drum crash_l
"""

import argparse

from isaaclab.app import AppLauncher

# Left arm with the stick tip 5 cm above the centre of the drum, 20 deg to the surface:
# left_shoulder_1, left_shoulder_2, left_elbow, left_wrist [rad].
ABOVE = {
    "snare": (-1.212, -0.642, 1.637, -0.227),
    "floor": (-0.606, 0.426, 0.683, -0.112),
    "high": (-1.260, 0.282, 1.492, 0.426),
    "crash_l": (-1.564, 0.782, 1.497, 0.861),
}
LIFTS = [0.0, 0.4, 0.8]  # the wrist raises the stick by this before the stroke [rad]
DEPTHS = [0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30, 0.40, 0.60, 1.00]  # wrist target below the pose above the drum [rad]
MOVE_STEPS = 80  # policy steps to get above the drum and come to rest
STROKE_STEPS = 60  # policy steps the stroke is recorded for
FORCE_EPS = 0.001  # a force above this is a contact [N], as in the hit detector

parser = argparse.ArgumentParser(description="Measure strokes of different strength.")
parser.add_argument("--drum", default="snare", choices=list(ABOVE))
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import torch

from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg
from drum_robot.instruments.drum_cfg import DRUMS
from drum_robot.sensors.contact_cfg import STICK_PARTS, ZONE_OF_FILTER, ZONES

ARM = ["left_shoulder_1", "left_shoulder_2", "left_elbow", "left_wrist"]


def main():
    cases = [(lift, depth) for lift in LIFTS for depth in DEPTHS]
    env = DrumEnv(DrumEnvCfg(num_envs=len(cases)))
    device, dt = env.device, env.physics_dt
    lift = torch.tensor([c[0] for c in cases], device=device)
    depth = torch.tensor([c[1] for c in cases], device=device)

    def action_for(wrist):
        """Action that asks for the pose above the drum with the given wrist angle (N,)."""
        action = torch.zeros(env.num_envs, env.num_actions, device=device)
        for name, angle in zip(ARM, ABOVE[args.drum]):
            i = env.joint_names.index(name)
            target = wrist if name == "left_wrist" else torch.full_like(wrist, angle)
            action[:, i] = (target - env.default_joint_pos[:, env.joint_ids[i]]) / env.action_scale
        return action

    wrist_above = ABOVE[args.drum][3]
    # The left wrist lowers the stick with a positive angle.
    for _ in range(MOVE_STEPS):
        env.step(action_for(wrist_above - lift))
    touched_early = env.detector.hit_count[:, 0].sum(dim=-1) > 0  # (N,) the stick met something on the way

    tip = STICK_PARTS.index("left_tip")
    drum = list(DRUMS).index(args.drum)
    normal = env.detector.drum_normal[drum]
    filters = torch.tensor([f for f, zone in enumerate(ZONE_OF_FILTER) if ZONES[zone][0] == args.drum], device=device)
    zones = torch.tensor([z for z, (name, _) in enumerate(ZONES) if name == args.drum], device=device)
    force, speed, hits = [], [], torch.zeros(env.num_envs, dtype=torch.long, device=device)
    stroke = action_for(wrist_above + depth)
    for _ in range(STROKE_STEPS):
        env.step(stroke)
        history = env.contact_force_history()  # (D, N, parts, colliders, 3)
        on_tip = history[:, :, tip][:, :, filters].sum(dim=2)  # (D, N, 3) from the whole drum
        force.append((on_tip * normal).sum(dim=-1))  # along the drum normal
        onset = env.events["tip_onset"][:, :, 0][:, :, zones]
        speed.append((env.events["hit_speed"][:, :, 0][:, :, zones] * onset).amax(dim=-1))  # (D, N), 0 without an onset
        hits += (env.events["hit"][:, :, 0][:, :, zones].any(dim=-1)).sum(dim=0)
    force, speed = torch.cat(force).T.cpu(), torch.cat(speed).T.cpu()  # (N, T) one row per stroke, one column per physics step
    hits, touched_early = hits.cpu(), touched_early.cpu()

    print(f"\n=== Strokes of the left stick on {args.drum}: {STROKE_STEPS * env.cfg.decimation} ms recorded, physics step {dt * 1e3:.1f} ms ===", flush=True)
    print("First contact = from the first step with a force to the first step without one.")
    print("lift   depth | approach  peak force  impulse  duration | contacts  hits  force at the end")
    print("[rad]  [rad] |   [m/s]       [N]      [N s]     [ms]   |  in all         [N]")
    for e, (case_lift, case_depth) in enumerate(cases):
        f = force[e]
        contact = f.abs() > FORCE_EPS
        note = "  (touched something on the way there)" if touched_early[e] else ""
        if not contact.any():
            print(f"{case_lift:5.2f}  {case_depth:5.2f} | no contact{note}")
            continue
        start = int(contact.float().argmax())
        after = (~contact[start:]).float()
        end = start + (int(after.argmax()) if after.any() else len(after))  # first step without a force
        first = f[start:end]
        starts = contact & ~torch.cat([torch.tensor([False]), contact[:-1]])
        approach = float(speed[e][max(start - 1, 0):start + 2].max())  # the onset is reported at the step of the contact
        still_on = "+" if end == len(f) else " "  # the first contact never ended
        print(f"{case_lift:5.2f}  {case_depth:5.2f} | {approach:7.2f}  {float(first.abs().max()):9.1f}  {float(first.sum()) * dt:8.4f}  {(end - start) * dt * 1e3:6.0f}{still_on}  |"
              f" {int(starts.sum()):6d}  {int(hits[e]):5d}  {float(f[-50:].mean()):9.2f}{note}")
    print("\n+ : the stick was still on the drum when the recording ended.")
    print("The force is sampled once per physics step, so the peak of a contact that lasts a few steps is a rough value.", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
