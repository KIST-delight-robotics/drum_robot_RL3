"""Check that a stick cannot go through the robot's own body.

    python scripts/checks/check_self_collision.py --headless
    python scripts/checks/check_self_collision.py --headless --contact_offset 0.03
    python scripts/checks/check_self_collision.py --headless --max_joint_speed 20
    python scripts/checks/check_self_collision.py --headless --contact_offset 0.03 --max_joint_speed 20
    python scripts/checks/check_self_collision.py --headless --usd assets/robot/usd/<other>.usd

The arms are thrown about with random joint targets, held for HOLD_S each, which keeps the
motors at their torque limit as the first trained policies did. After every policy step the
centre line of each stick is compared with every link it can collide with: how deep its
points are inside the solid of the link. For the arms that solid is the convex hull of the
link's mesh, which is also what the USD file asks PhysX to collide them as (approximation
"convexHull"). The waist is two plates with the shoulder motors between them and a tower in
the middle; its hull would count the empty space beside the tower, so WAIST_BOXES stand
for it. The stick collider is 7 mm in radius: a centre line DEEP_M or more inside a solid
means the stick has gone into the link. With sound physics this never happens.

The state is read once per policy step (10 physics steps): a stick that goes through a
link and out again within those is not seen. The counts are a lower bound.
"""

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check that a stick cannot go through the robot's own body.")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--steps", type=int, default=1000, help="Policy steps.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--contact_offset", type=float, default=None,
                    help="Contact offset of all colliders of the robot [m]; default: as in the USD file.")
parser.add_argument("--usd", type=str, default=None, help="Robot USD file; default: as in robot_cfg.py.")
parser.add_argument("--max_joint_speed", type=float, default=None,
                    help="Upper limit of the speed of every motor [rad/s]; default: as in motor_cfg.py.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import numpy as np
import omni.usd
import torch
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull

from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg
from drum_robot.state import stick_state

HOLD_S = 0.2  # a random joint target is kept this long
ACTION_RANGE = 2.0  # random targets: start pose +- this [rad]
DEEP_M = 0.015  # a point of the centre line this far inside a hull counts as inside the link
SAMPLES = 16  # points on the centre line of a stick

# Centre line of the stick collider in the frame of the wrist link: from, to [m]
# (the capsule `stick_collider` of assets/robot/usd/drum_robot.usd).
STICK_LINE = {
    "left": ((0.07, 0.0, -0.023), (0.373, 0.0, -0.023)),
    "right": ((0.07, 0.0, -0.026), (0.373, 0.0, -0.026)),
}
# The solid of the waist in the frame of the waist link: centre, size of each box [m].
WAIST_BOXES = [((0.0, 0.032, 0.031), (0.09, 0.264, 0.126)), ((0.0, 0.012, 0.118), (0.04, 0.05, 0.048))]
for _sign in (-1, 1):
    WAIST_BOXES += [((_sign * 0.0925, 0.0, 0.037), (0.095, 0.18, 0.106)), ((_sign * 0.185, 0.0, 0.037), (0.09, 0.15, 0.106)),
                    ((_sign * 0.27, 0.0, 0.037), (0.08, 0.11, 0.106)), ((_sign * 0.315, 0.0, 0.037), (0.01, 0.06, 0.106))]
LINKS = ["waist", "left_shoulder_1", "left_shoulder_2", "left_elbow", "right_shoulder_1", "right_shoulder_2", "right_elbow"]
LINK_PRIM_PATH = "/World/envs/env_0/Robot/drumrobot_RL_urdf"


def say(text=""):
    print(text, flush=True)


env_cfg = DrumEnvCfg(num_envs=args.num_envs)
robot_cfg = env_cfg.scene.robot
spawn, actuators = robot_cfg.spawn, dict(robot_cfg.actuators)
if args.usd is not None:
    spawn = spawn.replace(usd_path=os.path.abspath(args.usd))
if args.contact_offset is not None:
    spawn = spawn.replace(collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=args.contact_offset))
if args.max_joint_speed is not None:
    for name in ("waist", "arm", "wrist"):
        actuators[name] = actuators[name].replace(velocity_limit_sim=min(actuators[name].velocity_limit_sim, args.max_joint_speed))
env_cfg.scene = env_cfg.scene.replace(robot=robot_cfg.replace(spawn=spawn, actuators=actuators))

env = DrumEnv(env_cfg)
robot, device, num_envs = env.robot, env.device, env.num_envs
torch.manual_seed(args.seed)



def hull_planes(link: str) -> np.ndarray:
    """Faces of the convex hull of the link's meshes in the link frame: (F, 4) rows
    (nx, ny, nz, d) with n . x + d <= 0 inside, n of length 1."""
    stage = omni.usd.get_context().get_stage()
    link_prim = stage.GetPrimAtPath(f"{LINK_PRIM_PATH}/{link}")
    cache = UsdGeom.XformCache()
    to_link = cache.GetLocalToWorldTransform(link_prim).GetInverse()
    points = []
    for prim in Usd.PrimRange(link_prim, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh):
            mesh_points = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
            matrix = np.array(cache.GetLocalToWorldTransform(prim) * to_link)  # row vectors: p' = p M
            points.append(np.c_[mesh_points, np.ones(len(mesh_points))] @ matrix)
    if not points:
        raise RuntimeError(f"no mesh found under {link_prim.GetPath()}")
    return ConvexHull(np.concatenate(points)[:, :3]).equations


def box_planes(centre, size) -> np.ndarray:
    """The six faces of a box, as `hull_planes` gives them."""
    normals = np.concatenate([np.eye(3), -np.eye(3)])
    return np.c_[normals, -(normals @ np.array(centre)) - np.abs(normals) @ np.array(size) / 2]


links = LINKS
# The convex pieces of every link: (link index, faces). A point is as deep inside a link as
# inside the piece it is deepest in.
pieces = []
for index, name in enumerate(links):
    pieces += [(index, box_planes(*box)) for box in WAIST_BOXES] if name == "waist" else [(index, hull_planes(name))]
link_of_piece = [index for index, _ in pieces]
link_ids = [robot.find_bodies(links[index])[0][0] for index in link_of_piece]  # body of every piece
faces = max(len(p) for _, p in pieces)
# Same number of faces for every piece: the extra ones (0, 0, 0, -1) hold for every point.
padded = np.tile(np.array([0.0, 0.0, 0.0, -1.0]), (len(pieces), faces, 1))
for index, (_, p) in enumerate(pieces):
    padded[index, : len(p)] = p
hull = torch.tensor(padded, dtype=torch.float32, device=device)  # (P, F, 4)
piece_of_link = [torch.tensor([i for i, link in enumerate(link_of_piece) if link == index], device=device) for index in range(len(links))]
sticks = list(STICK_LINE)
wrist_ids = [robot.find_bodies(f"{side}_wrist")[0][0] for side in sticks]
share = torch.linspace(0.0, 1.0, SAMPLES, device=device)[None, :, None]
line = torch.stack([torch.tensor(STICK_LINE[side][0], device=device) + share[0] * (
    torch.tensor(STICK_LINE[side][1], device=device) - torch.tensor(STICK_LINE[side][0], device=device)) for side in sticks])  # (2, K, 3)
# A stick does not collide with the forearm it is mounted on (PhysX skips links joined by a joint).
checked = torch.tensor([[link != f"{side}_elbow" for link in links] for side in sticks], device=device)  # (2, L)

say("=== 1. Setup ===")
say(f"environments {num_envs}, policy steps {args.steps}, physics step {env.physics_dt * 1000:.1f} ms, "
    f"random targets +-{ACTION_RANGE} rad kept {HOLD_S} s")
say(f"contact offset: {'as in the USD file' if args.contact_offset is None else f'{args.contact_offset} m'}")
say(f"robot: {spawn.usd_path}")
limits = robot.data.joint_vel_limits[0] if hasattr(robot.data, "joint_vel_limits") else robot.data.soft_joint_vel_limits[0]
say("speed limit of the joints [rad/s]: " + ", ".join(f"{name} {limits[i]:.1f}" for i, name in zip(env.joint_ids.tolist(), env.joint_names)))

# A collider the USD file asks for and PhysX could not build does not show up here.
shapes = {path.split("/")[-1]: robot._physics_sim_view.create_rigid_body_view(path).max_shapes for path in robot.root_physx_view.link_paths[0]}
say("colliders PhysX holds per link: " + ", ".join(f"{name} {count}" for name, count in shapes.items()))

inside = torch.zeros(2, len(links), dtype=torch.long, device=device)  # (stick, link): environment steps with the stick inside
deepest = torch.zeros(2, len(links), device=device)  # (stick, link): deepest the centre line was inside [m]
any_inside = 0
# What a stick inside the waist feels and how long it stays: (2,) per stick.
body_sensors = [env.scene[f"{side}_body_contact"] for side in sticks]  # on the wrist links, which carry the sticks
waist = links.index("waist")
in_waist_steps = torch.zeros(2, dtype=torch.long, device=device)
in_waist_with_force = torch.zeros_like(in_waist_steps)
stay = torch.zeros(num_envs, 2, dtype=torch.long, device=device)  # policy steps in a row inside the waist, so far
longest_stay = torch.zeros_like(in_waist_steps)
top_tip_speed = 0.0
top_joint_speed = torch.zeros(robot.num_joints, device=device)
hold = round(HOLD_S / env.policy_dt)
actions = torch.zeros(num_envs, env.num_actions, device=device)
with torch.inference_mode():
    for step in range(args.steps):
        if step % hold == 0:
            actions = (torch.rand(num_envs, env.num_actions, device=device) * 2 - 1) * ACTION_RANGE
        env.step(actions)
        position, rotation = robot.data.body_link_pos_w, robot.data.body_link_quat_w  # (N, B, 3), (N, B, 4)
        # Centre lines in the world frame: (N, 2, K, 3).
        wrist_rotation = rotation[:, wrist_ids, None, :].expand(-1, -1, SAMPLES, -1)
        points = position[:, wrist_ids, None, :] + math_utils.quat_apply(wrist_rotation, line[None].expand(num_envs, -1, -1, -1))
        # The same points in the frame of the link of every piece: (N, 2, P, K, 3).
        offset = points[:, :, None, :, :] - position[:, None, link_ids, None, :]
        link_rotation = rotation[:, None, link_ids, None, :].expand(-1, 2, -1, SAMPLES, -1)
        local = math_utils.quat_apply_inverse(link_rotation, offset)
        # Depth inside every piece, above 0 inside: (N, 2, P, K), then the deepest point of the stick.
        depth = -(torch.einsum("nslkc,lfc->nslkf", local, hull[:, :, :3]) + hull[None, None, :, None, :, 3]).amax(dim=-1)
        depth = depth.amax(dim=-1)  # (N, 2, P)
        depth = torch.stack([depth[:, :, ids].amax(dim=-1) for ids in piece_of_link], dim=-1)  # (N, 2, L)
        depth = torch.where(checked[None], depth, -1.0)
        deepest = torch.maximum(deepest, depth.amax(dim=0))
        stick_in_link = depth >= DEEP_M
        inside += stick_in_link.sum(dim=0)
        any_inside += int(stick_in_link.flatten(1).any(dim=1).sum())
        in_waist = stick_in_link[:, :, waist]  # (N, 2)
        force = torch.stack([sensor.data.net_forces_w[:, 0].norm(dim=-1) for sensor in body_sensors], dim=1)  # (N, 2) [N]
        in_waist_steps += in_waist.sum(dim=0)
        in_waist_with_force += (in_waist & (force > 1.0)).sum(dim=0)
        stay = torch.where(in_waist, stay + 1, 0)
        longest_stay = torch.maximum(longest_stay, stay.amax(dim=0))
        top_tip_speed = max(top_tip_speed, float(stick_state.tip_velocity(robot, env.tip_ids).norm(dim=-1).max()))
        top_joint_speed = torch.maximum(top_joint_speed, robot.data.joint_vel.abs().amax(dim=0))

total = args.steps * num_envs
say()
say("=== 2. Speeds reached ===")
say(f"highest speed of a stick tip: {top_tip_speed:.1f} m/s = {top_tip_speed * env.physics_dt * 1000:.1f} mm per physics step "
    f"(the stick collider is 14 mm thick)")
say("highest joint speed [rad/s] (limit): " + ", ".join(
    f"{name} {top_joint_speed[i]:.1f} ({limits[i]:.1f})" for i, name in zip(env.joint_ids.tolist(), env.joint_names)))

say()
say(f"=== 3. Stick inside a link (centre line {DEEP_M * 1000:.0f} mm or more inside its solid) ===")
say(f"share of the {total} environment steps, and the deepest the centre line was inside; sound physics: 0 and below 7 mm")
say(f"{'link':18s} {'left stick':>12s} {'deepest':>9s} {'right stick':>12s} {'deepest':>9s}")
for index, name in enumerate(links):
    cells = []
    for s_ in range(2):
        cells += [f"{'-':>12s}", f"{'-':>9s}"] if not checked[s_, index] else [
            f"{inside[s_, index] / total:12.5f}", f"{deepest[s_, index] * 1000:6.0f} mm"]
    say(f"{name:18s} " + " ".join(cells))
say(f"environment steps with a stick inside any link: {any_inside / total:.5f}")
say(f"a stick inside a link: {'never' if int(inside.sum()) == 0 else 'YES'}")

say()
say("=== 4. A stick inside the waist ===")
say("A collider that works pushes the stick out within a few physics steps and with a large force.")
for index, side in enumerate(sticks):
    steps = int(in_waist_steps[index])
    felt = f"{int(in_waist_with_force[index]) / steps:.3f}" if steps else "-"
    say(f"{side} stick: inside at {steps} environment steps; contact force above 1 N on the stick at {felt} of them; "
        f"longest stay {int(longest_stay[index]) * env.policy_dt:.2f} s")

env.close()
simulation_app.close()
