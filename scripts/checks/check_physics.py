"""Check the passive physics model of the drum robot (motors removed, no torque commands).

    python scripts/checks/check_physics.py --headless
    python scripts/checks/check_physics.py --headless --no-self-collision   # for comparison

Reads back the parameters PhysX actually uses, then releases the robot from a few
initial states and reports joint motion, energy, joint limits and stick clearance.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the passive physics model of the drum robot.")
parser.add_argument("--no-self-collision", action="store_true", help="Disable self collisions, for comparison.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

simulation_app = AppLauncher(args).app

import math

import torch
from pxr import UsdPhysics

import omni.physics.tensors as physx_tensors
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import matrix_from_quat, quat_apply

from drum_robot.simulation.scene_cfg import SCENE_CFG
from drum_robot.simulation.simulation_cfg import SIMULATION_CFG

ROBOT_PRIM = "/World/envs/env_0/Robot/drumrobot_RL_urdf"
GRAVITY = 9.81
# Stick capsule centre line in the wrist link frame, and its radius (from drum_robot.usd).
STICK_X = (0.0775, 0.3775)
STICK_Z = {"left_wrist": -0.023, "right_wrist": -0.026}
STICK_RADIUS = 0.0075


def say(text=""):
    print(text, flush=True)


def row(values, fmt="{:9.4f}"):
    return " ".join(fmt.format(v) for v in values)


class Checker:
    def __init__(self, sim, scene):
        self.sim, self.scene = sim, scene
        self.robot = scene["robot"]
        self.view = self.robot.root_physx_view
        self.dt = sim.get_physics_dt()
        self.names = self.robot.joint_names
        self.masses = self.view.get_masses()[0].to(sim.device)  # (bodies,)
        self.inertias = self.view.get_inertias()[0].reshape(-1, 3, 3).to(sim.device)  # centre-of-mass frame

    def joint(self, name):
        return self.names.index(name)

    def energy(self):
        d = self.robot.data
        rot = matrix_from_quat(d.body_com_quat_w[0])
        inertia_w = rot @ self.inertias @ rot.transpose(1, 2)
        w = d.body_com_ang_vel_w[0]
        kinetic = 0.5 * (self.masses * d.body_com_lin_vel_w[0].square().sum(-1)).sum()
        kinetic += 0.5 * (w.unsqueeze(1) @ inertia_w @ w.unsqueeze(2)).sum()
        potential = (self.masses * GRAVITY * d.body_com_pos_w[0, :, 2]).sum()
        return float(kinetic), float(potential)

    def stick_gap(self):
        """Smallest distance between the two stick capsule surfaces [m]."""
        d = self.robot.data
        t = torch.linspace(0.0, 1.0, 40, device=self.sim.device).unsqueeze(1)
        lines = []
        for body, z in STICK_Z.items():
            i = self.robot.body_names.index(body)
            local = torch.cat([STICK_X[0] + t * (STICK_X[1] - STICK_X[0]), torch.zeros_like(t), torch.full_like(t, z)], 1)
            lines.append(d.body_pos_w[0, i] + quat_apply(d.body_quat_w[0, i].expand(len(t), 4), local))
        return float(torch.cdist(lines[0], lines[1]).min()) - 2 * STICK_RADIUS

    def release(self, duration, joint_pos=None, joint_vel=None):
        """Set an initial joint state, then step with no commands. Returns per-step logs."""
        q = torch.zeros(1, len(self.names), device=self.sim.device)
        qd = torch.zeros_like(q)
        for name, value in (joint_pos or {}).items():
            q[0, self.joint(name)] = value
        for name, value in (joint_vel or {}).items():
            qd[0, self.joint(name)] = value
        self.robot.write_joint_state_to_sim(q, qd)
        self.robot.reset()
        self.scene.update(self.dt)
        log = {"q": [], "qd": [], "energy": [], "gap": [], "torque": []}
        for _ in range(round(duration / self.dt)):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.dt)
            log["q"].append(self.robot.data.joint_pos[0].clone())
            log["qd"].append(self.robot.data.joint_vel[0].clone())
            log["energy"].append(sum(self.energy()))
            log["gap"].append(self.stick_gap())
            log["torque"].append(float(self.robot.data.applied_torque.abs().max()))
        log["q"], log["qd"] = torch.stack(log["q"]), torch.stack(log["qd"])
        return log


def report_parameters(c: Checker):
    v, stage = c.view, c.sim.stage
    say("=== 1. Parameters applied in PhysX ===")
    say(f"physics dt {c.dt} s, gravity {c.sim.cfg.gravity}, device {c.sim.device}")
    say(f"fixed base {c.robot.is_fixed_base}, joints {c.robot.num_joints}, bodies {c.robot.num_bodies}")
    root = stage.GetPrimAtPath(ROBOT_PRIM + "/root_joint")
    for attr in ("enabledSelfCollisions", "solverPositionIterationCount", "solverVelocityIterationCount"):
        say(f"  articulation {attr} = {root.GetAttribute('physxArticulation:' + attr).Get()}")
    body = stage.GetPrimAtPath(ROBOT_PRIM + "/left_wrist")
    for attr in ("physxRigidBody:disableGravity", "physxRigidBody:maxDepenetrationVelocity"):
        say(f"  rigid body {attr} = {body.GetAttribute(attr).Get()}  (left_wrist)")

    drive_names = {int(t): n for n, t in physx_tensors.DofDriveType.__members__.items()}
    lim = v.get_dof_limits()[0]
    columns = {
        "stiffness": v.get_dof_stiffnesses()[0],
        "damping": v.get_dof_dampings()[0],
        "armature": v.get_dof_armatures()[0],
        "friction": v.get_dof_friction_coefficients()[0],
        "max_force": v.get_dof_max_forces()[0],
        "max_vel": v.get_dof_max_velocities()[0],
    }
    say(f"\n{'joint':18s} {'stiffness':>9s} {'damping':>9s} {'armature':>9s} {'friction':>9s} {'max_force':>10s} {'max_vel':>10s}"
        f" {'lower':>8s} {'upper':>8s}  PhysX drive / USD drive type")
    for i, name in enumerate(c.names):
        joint_prim = stage.GetPrimAtPath(f"{ROBOT_PRIM}/joints/{name}")
        usd_type = UsdPhysics.DriveAPI(joint_prim, "angular").GetTypeAttr().Get()
        say(f"{name:18s} {float(columns['stiffness'][i]):9.4f} {float(columns['damping'][i]):9.4f} {float(columns['armature'][i]):9.4f}"
            f" {float(columns['friction'][i]):9.4f} {float(columns['max_force'][i]):10.3g} {float(columns['max_vel'][i]):10.3g}"
            f" {math.degrees(float(lim[i, 0])):8.1f} {math.degrees(float(lim[i, 1])):8.1f}"
            f"  {drive_names.get(int(v.get_drive_types()[0][i]), '?')} / {usd_type}")
    zero = all(float(columns[k].abs().max()) == 0.0 for k in ("stiffness", "damping", "armature", "friction"))
    say(f"\nall joints: stiffness = damping = armature = friction = 0 -> {'OK' if zero else 'FAIL'}")

    say(f"\n{'body':18s} {'mass [kg]':>10s}   inertia diagonal in the centre-of-mass frame [kg m^2]")
    for i, name in enumerate(c.robot.body_names):
        say(f"{name:18s} {float(c.masses[i]):10.4f}   {row(torch.diagonal(c.inertias[i]).tolist(), '{:11.6f}')}")
    say(f"total mass {float(c.masses.sum()):.4f} kg")


def report_run(c: Checker, title, log, joints=None):
    q, qd = log["q"], log["qd"]
    say(f"\n--- {title} ---")
    say(f"max |applied joint torque| = {max(log['torque']):.3g} N m")
    say(f"{'joint':18s} {'q start':>9s} {'q min':>9s} {'q max':>9s} {'q end':>9s} {'max |qd|':>9s}   [rad, rad/s]")
    for i, name in enumerate(c.names):
        if joints is None or name in joints:
            say(f"{name:18s} {row([q[0, i], q[:, i].min(), q[:, i].max(), q[-1, i], qd[:, i].abs().max()])}")
    e = log["energy"]
    say(f"energy [J]: start {e[0]:.4f}, min {min(e):.4f}, max {max(e):.4f}, end {e[-1]:.4f}")
    say(f"stick-to-stick gap [m]: min {min(log['gap']):.4f}")


def report_limits(c: Checker, logs):
    say("\njoint range reached over all runs above")
    lim = c.view.get_dof_limits()[0]
    q = torch.cat([log["q"] for log in logs])
    say(f"{'joint':18s} {'lower':>9s} {'q min':>9s} {'q max':>9s} {'upper':>9s} {'overshoot':>10s}   [deg]")
    worst = 0.0
    for i, name in enumerate(c.names):
        lo, hi = math.degrees(float(lim[i, 0])), math.degrees(float(lim[i, 1]))
        qmin, qmax = math.degrees(float(q[:, i].min())), math.degrees(float(q[:, i].max()))
        over = max(lo - qmin, qmax - hi, 0.0)
        worst = max(worst, over)
        say(f"{name:18s} {row([lo, qmin, qmax, hi], '{:9.2f}')} {over:10.3f}")
    say(f"largest overshoot beyond a limit: {worst:.3f} deg")


def main():
    scene_cfg = SCENE_CFG.copy()
    # Replace the motors with zero-gain drives on every joint: this script checks the passive mechanism.
    scene_cfg.robot.actuators = {
        "passive": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0.0, damping=0.0, armature=0.0)
    }
    if args.no_self_collision:
        scene_cfg.robot.spawn.articulation_props.enabled_self_collisions = False
    sim = SimulationContext(SIMULATION_CFG.replace(device=args.device))
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    c = Checker(sim, scene)

    report_parameters(c)

    say("\n=== 2. Motion under gravity (no torque) ===")
    rest = c.release(5.0)
    report_run(c, "released at the initial pose (all joints 0), 5 s", rest)
    raised = {"left_shoulder_2": -0.6, "right_shoulder_2": -0.6, "left_elbow": -1.0, "right_elbow": -1.0}
    swing = c.release(5.0, joint_pos=raised)
    report_run(c, "released with both arms raised outwards, 5 s", swing)

    say("\n=== 3. Self collision ===")
    say(f"self collisions enabled: {not args.no_self_collision}")
    cross = c.release(2.0, joint_vel={"left_elbow": 3.0, "right_elbow": 3.0})
    report_run(c, "forearms swung towards each other (elbows 3 rad/s), 2 s", cross, joints=["left_elbow", "right_elbow"])

    say("\n=== 4. Joint limits ===")
    fast = c.release(3.0, joint_vel={"head": 8.0, "head_2": 8.0, "waist_joint": 10.0, "left_shoulder_1": 10.0, "right_shoulder_1": -10.0})
    report_run(c, "waist, shoulder yaw and head thrown at their limits, 3 s", fast)
    back = c.release(3.0, joint_vel={"head": -8.0, "head_2": -8.0, "left_wrist": 15.0, "right_wrist": 15.0})
    report_run(c, "head thrown the other way, wrists spun outwards at 15 rad/s, 3 s", back)
    report_limits(c, [rest, swing, cross, fast, back])

    say("\n=== 5. High-speed stress ===")
    stress = c.release(3.0, joint_vel={"waist_joint": 10.0, "head": 8.0, "head_2": 8.0, "left_elbow": 25.0, "right_elbow": -25.0,
                                        "left_wrist": 40.0, "right_wrist": -40.0})
    report_run(c, "waist 10, elbows 25 and wrists 40 rad/s at once, 3 s", stress)

    sim.clear_all_callbacks()
    sim.clear_instance()


if __name__ == "__main__":
    main()
    simulation_app.close()
