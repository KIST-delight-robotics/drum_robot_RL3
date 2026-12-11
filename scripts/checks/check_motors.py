"""Check the motors of the drum robot: applied parameters, holding, step response and limits.

    python scripts/checks/check_motors.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the motors of the drum robot.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

simulation_app = AppLauncher(args).app

import torch

from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from drum_robot.simulation.scene_cfg import SCENE_CFG
from drum_robot.simulation.simulation_cfg import SIMULATION_CFG

# Step targets [rad] from the initial pose, signed so that the arms move away from the body.
STEPS = {
    "waist_joint": 0.5,
    "left_shoulder_1": 0.5,
    "right_shoulder_1": 0.5,
    "left_shoulder_2": -0.5,
    "right_shoulder_2": -0.5,
    "left_elbow": -0.5,
    "right_elbow": -0.5,
    "left_wrist": 0.3,
    "right_wrist": 0.3,
}
# Steps large enough to saturate the motor, one joint per motor type.
LARGE_STEPS = {"waist_joint": 2.5, "left_shoulder_1": 2.5, "left_elbow": -2.5, "left_wrist": 2.5}


def say(text=""):
    print(text, flush=True)


class Checker:
    def __init__(self, sim, scene):
        self.sim, self.scene = sim, scene
        self.robot = scene["robot"]
        self.view = self.robot.root_physx_view
        self.dt = sim.get_physics_dt()
        self.names = self.robot.joint_names

    def run(self, duration, targets=None, joint_vel=None):
        """Reset to the initial pose, apply position targets, and log every physics step."""
        robot = self.robot
        q = robot.data.default_joint_pos.clone()
        qd = torch.zeros_like(q)
        for name, value in (joint_vel or {}).items():
            qd[0, self.names.index(name)] = value
        robot.write_joint_state_to_sim(q, qd)
        robot.reset()
        target = robot.data.default_joint_pos.clone()
        for name, value in (targets or {}).items():
            target[0, self.names.index(name)] = value
        robot.set_joint_position_target(target)
        log = {"q": [], "qd": [], "torque": []}
        for _ in range(round(duration / self.dt)):
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.dt)
            log["q"].append(robot.data.joint_pos[0].clone())
            log["qd"].append(robot.data.joint_vel[0].clone())
            log["torque"].append(robot.data.applied_torque[0].clone())  # Isaac Lab's PD estimate, clipped
        return {k: torch.stack(v) for k, v in log.items()}, target[0]

    def torque_from_acceleration(self, name, step):
        """Torque PhysX applied in the first step of a position step, from tau = (M + armature) qdd + gravity.

        Independent of Isaac Lab's torque estimate: it uses only the measured acceleration.
        """
        robot, i = self.robot, self.names.index(name)
        q = robot.data.default_joint_pos.clone()
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.reset()
        self.scene.update(self.dt)
        mass = self.view.get_generalized_mass_matrices()[0].to(q.device).clone()
        mass += torch.diag(self.view.get_dof_armatures()[0].to(q.device))
        gravity = self.view.get_generalized_gravity_forces()[0].to(q.device).clone()
        target = q.clone()
        target[0, i] = step
        robot.set_joint_position_target(target)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.dt)
        return float((mass @ (robot.data.joint_vel[0] / self.dt) + gravity)[i])


def report_parameters(c: Checker):
    say("=== 1. Motor parameters applied in PhysX ===")
    v = c.view
    applied = {
        "stiffness": v.get_dof_stiffnesses()[0],
        "damping": v.get_dof_dampings()[0],
        "armature": v.get_dof_armatures()[0],
        "effort_limit_sim": v.get_dof_max_forces()[0],
        "velocity_limit_sim": v.get_dof_max_velocities()[0],
    }
    say(f"{'joint':18s} {'motor':8s} {'stiffness':>9s} {'damping':>9s} {'armature':>9s} {'max torque':>10s} {'max vel':>9s}  matches config")
    all_ok = True
    for group, actuator in c.robot.actuators.items():
        for i in actuator.joint_indices if not isinstance(actuator.joint_indices, slice) else range(len(c.names)):
            i = int(i)
            ok = True
            for key, values in applied.items():
                want = getattr(actuator.cfg, key)
                if isinstance(want, dict):  # given per joint
                    want = want[c.names[i]]
                if want is not None and abs(float(values[i]) - float(want)) > 1e-6 * max(1.0, abs(float(want))):
                    ok = False
            all_ok &= ok
            say(f"{c.names[i]:18s} {group:8s} {float(applied['stiffness'][i]):9.3f} {float(applied['damping'][i]):9.3f}"
                f" {float(applied['armature'][i]):9.4f} {float(applied['effort_limit_sim'][i]):10.3g}"
                f" {float(applied['velocity_limit_sim'][i]):9.3g}  {'OK' if ok else 'MISMATCH'}")
    covered = sorted(int(i) for a in c.robot.actuators.values() for i in
                     (a.joint_indices if not isinstance(a.joint_indices, slice) else range(len(c.names))))
    say(f"every joint assigned exactly one motor: {'OK' if covered == list(range(len(c.names))) else 'FAIL'}")
    say(f"all applied values match the config: {'OK' if all_ok else 'FAIL'}")


def report_hold(c: Checker):
    say("\n=== 2. Holding the initial pose, 3 s ===")
    log, target = c.run(3.0)
    last = log["q"][-1000:]
    say(f"{'joint':18s} {'target':>9s} {'position':>9s} {'error':>9s} {'max |vel|':>10s} {'torque':>9s}   [rad, rad/s, N m; last 1 s]")
    for i, name in enumerate(c.names):
        say(f"{name:18s} {float(target[i]):9.4f} {float(last[-1, i]):9.4f} {float(last[-1, i] - target[i]):9.4f}"
            f" {float(log['qd'][-1000:, i].abs().max()):10.5f} {float(log['torque'][-1, i]):9.4f}")


def step_metrics(t, q, start, target):
    """Rise time (10-90 %), overshoot, 2 % settling time and final error of a step response."""
    span = target - start
    progress = (q - start) / span
    rise_start = t[(progress >= 0.1).nonzero()[0]] if (progress >= 0.1).any() else float("nan")
    rise_end = t[(progress >= 0.9).nonzero()[0]] if (progress >= 0.9).any() else float("nan")
    overshoot = max(float(progress.max()) - 1.0, 0.0) * 100.0
    outside = ((progress - progress[-1]).abs() > 0.02).nonzero()
    settle = float(t[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(t) else (0.0 if not len(outside) else float("nan"))
    return float(rise_end - rise_start), overshoot, settle, float(q[-1] - target)


def report_steps(c: Checker):
    say("\n=== 3. Step response (one joint at a time, 2 s) ===")
    say(f"{'joint':18s} {'step':>7s} {'rise':>8s} {'overshoot':>10s} {'settle':>8s} {'final err':>10s} {'peak vel':>9s} {'peak torque':>12s}")
    say(f"{'':18s} {'[rad]':>7s} {'[s]':>8s} {'[%]':>10s} {'[s]':>8s} {'[rad]':>10s} {'[rad/s]':>9s} {'[N m]':>12s}")
    for name, step in STEPS.items():
        log, _ = c.run(2.0, targets={name: step})
        i = c.names.index(name)
        t = torch.arange(1, len(log["q"]) + 1, device=log["q"].device) * c.dt
        rise, overshoot, settle, error = step_metrics(t, log["q"][:, i], 0.0, step)
        say(f"{name:18s} {step:7.2f} {rise:8.3f} {overshoot:10.1f} {settle:8.3f} {error:10.4f}"
            f" {float(log['qd'][:, i].abs().max()):9.2f} {float(log['torque'][:, i].abs().max()):12.2f}")


def report_limits(c: Checker):
    say("\n=== 4. Torque and velocity limits ===")
    limits_f = c.view.get_dof_max_forces()[0]
    limits_v = c.view.get_dof_max_velocities()[0]
    say("large position steps (motor saturates)")
    say(f"{'joint':18s} {'step':>7s} {'torque, estimate':>17s} {'torque, measured':>17s} {'limit':>8s} {'peak vel':>9s} {'limit':>8s}")
    for name, step in LARGE_STEPS.items():
        log, _ = c.run(1.5, targets={name: step})
        i = c.names.index(name)
        measured = c.torque_from_acceleration(name, step)
        say(f"{name:18s} {step:7.2f} {float(log['torque'][:, i].abs().max()):17.3f} {abs(measured):17.3f}"
            f" {float(limits_f[i]):8.2f} {float(log['qd'][:, i].abs().max()):9.2f} {float(limits_v[i]):8.2f}")
    say("estimate: Isaac Lab's PD torque, clipped at the limit. measured: from the acceleration in the first step.")
    say("\njoint started at twice its velocity limit")
    say(f"{'joint':18s} {'start vel':>10s} {'vel after 1 step':>17s} {'peak vel':>9s} {'limit':>8s}")
    for name in LARGE_STEPS:
        i = c.names.index(name)
        start = 2.0 * float(limits_v[i])
        log, _ = c.run(0.5, joint_vel={name: start})
        say(f"{name:18s} {start:10.2f} {float(log['qd'][0, i]):17.2f} {float(log['qd'][:, i].abs().max()):9.2f} {float(limits_v[i]):8.2f}")


def main():
    sim = SimulationContext(SIMULATION_CFG.replace(device=args.device))
    scene = InteractiveScene(SCENE_CFG.copy())
    sim.reset()
    c = Checker(sim, scene)
    say(f"physics dt {c.dt} s")
    report_parameters(c)
    report_hold(c)
    report_steps(c)
    report_limits(c)
    sim.clear_all_callbacks()
    sim.clear_instance()


if __name__ == "__main__":
    main()
    simulation_app.close()
