"""Check the contact between the left stick and the drums: resting, strikes at several speeds, every zone.

    python scripts/check_drums.py --headless

The stick is placed above a point on a drum, then swung down by the wrist. Heights are
measured from the drum surface (taken from the visual meshes) to the lowest point of the
stick's tip. The zone table also shows what the contact sensors reported, against the zone
that was aimed at.

    --position-iterations N --velocity-iterations N   override the robot's solver iteration counts
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Check the contact between the stick and the drums.")
parser.add_argument("--position-iterations", type=int, help="Solver position iterations of the robot.")
parser.add_argument("--velocity-iterations", type=int, help="Solver velocity iterations of the robot.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

simulation_app = AppLauncher(args).app

import math

import torch
from pxr import Usd, UsdGeom

import isaaclab.utils.math as math_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from drum_robot.sensors.contact_cfg import FILTER_PRIM_PATHS, STICK_PARTS, ZONES
from drum_robot.simulation.scene_cfg import SCENE_CFG
from drum_robot.simulation.simulation_cfg import SIMULATION_CFG
from drum_robot.state import stick_state

ARM = ["left_shoulder_1", "left_shoulder_2", "left_elbow", "left_wrist"]
SHOULDER_RADIUS = 0.26  # left shoulder: distance from the waist axis [m]
CLEARANCE = 0.05  # start height of the stick above the surface [m]
PITCH = 20.0  # default start angle between the stick and the surface [deg]
# Strike speeds of the stick's end at the snare [m/s].
SPEEDS = [0.2, 0.5, 1.0, 2.0, 4.0, 8.0]
# (drum, zone aimed at, radius of the struck point from the drum centre [m], side of the
# drum, angle between the stick and the surface [deg], stick part expected to touch).
# "near": towards the shoulder. "side": 90 degrees from that, so that the stick lies along
# the rim or edge and its swing stays over it.
STRIKES = [
    ("snare", "center", 0.0, "near", 20, "left_tip"),
    ("snare", "rim", 0.158, "side", 20, "left_tip"),
    ("snare", "rim", 0.10, "near", 3, "left_body"),  # nearly flat: the shaft lands on the rim
    ("floor", "center", 0.0, "near", 20, "left_tip"),
    ("mid", "center", 0.0, "near", 20, "left_tip"),
    ("high", "center", 0.0, "near", 20, "left_tip"),
    ("hihat", "bow", 0.08, "near", 20, "left_tip"),
    ("hihat", "bow", 0.0, "near", 20, "left_tip"),  # on the bell, which counts as bow on the hi-hat
    ("hihat", "edge", 0.147, "side", 20, "left_tip"),
    ("crash_l", "bow", 0.08, "near", 20, "left_tip"),
    ("crash_r", "bow", 0.08, "near", 20, "left_tip"),
    ("ride", "bow", 0.09, "near", 20, "left_tip"),
    ("ride", "bell", 0.0, "near", 20, "left_tip"),
    ("ride", "edge", 0.168, "side", 20, "left_tip"),
]

def say(text=""):
    print(text, flush=True)


class Checker:
    def __init__(self, sim, scene):
        self.sim, self.scene = sim, scene
        self.robot = scene["robot"]
        self.dt = sim.get_physics_dt()
        self.names = self.robot.joint_names
        self.arm = [self.names.index(name) for name in ARM]
        self.waist = self.names.index("waist_joint")
        self.wrist_body = self.robot.body_names.index("left_wrist")
        self.tip_ids = stick_state.tip_body_ids(self.robot)
        self.stick_radius = stick_state.TIP_RADIUS
        self.axis_local = torch.tensor([[1.0, 0.0, 0.0]], device=sim.device)

    # -- drums ---------------------------------------------------------------------------------

    def drum(self, name):
        """World transform of a drum and its surface profile, read from the visual meshes.

        The profile is a list with one entry per mesh: (radii, heights) of its top surface.
        """
        prim = self.sim.stage.GetPrimAtPath(f"/World/envs/env_0/{name}")
        profile = []
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdGeom.Mesh) and "/visuals/" in child.GetPath().pathString:
                top = {}
                for p in UsdGeom.Mesh(child).GetPointsAttr().Get():
                    r = round(math.hypot(p[0], p[1]), 4)
                    top[r] = max(top.get(r, -1.0), p[2])
                radii = sorted(top)
                profile.append((radii, [top[r] for r in radii]))
        return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), profile

    @staticmethod
    def surface_height(profile, radius):
        """Height of the drum surface at `radius` in the drum frame; far below outside the drum."""
        heights = [-1.0]
        for radii, tops in profile:
            if radii[0] - 1e-6 <= radius <= radii[-1] + 1e-6:
                i = max(k for k, r in enumerate(radii) if r <= radius + 1e-6)
                j = min(i + 1, len(radii) - 1)
                t = 0.0 if j == i else (radius - radii[i]) / (radii[j] - radii[i])
                heights.append(tops[i] + t * (tops[j] - tops[i]))
        return max(heights)

    def height(self, matrix, profile):
        """Height of the lowest point of the stick's end above the drum surface below it."""
        end, _ = self.stick()
        local = matrix.GetInverse().Transform(tuple(end.tolist()))
        return local[2] - self.surface_height(profile, math.hypot(local[0], local[1])) - self.stick_radius

    # -- robot ---------------------------------------------------------------------------------

    def stick(self):
        """World position of the centre of the left stick's tip, and the stick direction."""
        quat = self.robot.data.body_quat_w[0, self.wrist_body].unsqueeze(0)
        return stick_state.tip_position(self.robot, self.tip_ids)[0, 0], math_utils.quat_apply(quat, self.axis_local)[0]

    def joint_vector(self, arm, waist):
        q = self.robot.data.default_joint_pos.clone()
        q[0, self.arm] = arm
        q[0, self.waist] = waist
        return q

    def place(self, arm, waist):
        """Put the robot in a pose at rest and return the stick end and direction."""
        q = self.joint_vector(arm, waist)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        self.robot.set_joint_position_target(q)
        self.step()
        return self.stick()

    def step(self):
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.dt)

    @staticmethod
    def shoulder(waist):
        return (-SHOULDER_RADIUS * math.cos(waist), -SHOULDER_RADIUS * math.sin(waist), 1.0)

    def reach(self, point, normal, waist, pitch):
        """Arm joints that put the stick tip CLEARANCE above `point` at `pitch` [rad] to the surface, or None."""
        goal = point + normal * (CLEARANCE + self.stick_radius)
        shoulder = self.shoulder(waist)
        azimuth = math.pi / 2 + math.atan2(goal[0].item() - shoulder[0], goal[1].item() - shoulder[1]) + waist

        def residual(x):
            end, direction = self.place(x, waist)
            return torch.cat([end - goal, 0.1 * (direction @ normal + math.sin(pitch)).reshape(1)])

        for guess in ((0.42, -0.975, 1.0), (0.0, -1.2, 0.6), (0.9, -1.5, 1.0)):
            arm = torch.tensor([azimuth, *guess], device=self.sim.device)
            for _ in range(40):
                r = residual(arm)
                if r[:3].norm() < 5e-4 and r[3].abs() < 1e-3:
                    # Accept only a pose where the stick points away from the shoulder. The
                    # other solution reaches over the drum from behind and puts the wrist in it.
                    _, direction = self.stick()
                    outwards = (goal[0].item() - shoulder[0]) * direction[0].item() + (goal[1].item() - shoulder[1]) * direction[1].item()
                    if outwards > 0:
                        return arm
                    break
                jacobian = torch.zeros(4, 4, device=arm.device)
                for i in range(4):
                    bumped = arm.clone()
                    bumped[i] += 1e-3
                    jacobian[:, i] = (residual(bumped) - r) / 1e-3
                damped = jacobian @ jacobian.T + 1e-6 * torch.eye(4, device=arm.device)
                arm = arm + (-jacobian.T @ torch.linalg.solve(damped, r)).clamp(-0.3, 0.3)
        return None

    def strike(self, drum, radius, side, speed, duration, pitch=PITCH):
        """Swing the wrist down onto a drum from CLEARANCE above it and log the stick tip.

        pitch: angle between the stick and the surface at the start [deg].

        speed: speed of the stick end towards the surface at the start [m/s]; 0 lets the motor lower it.
        Returns None if the start pose could not be reached, else the height and its rate at every step.
        """
        matrix, profile = self.drum(drum)
        centre = matrix.ExtractTranslation()
        # Turn the waist so that the drum is at a comfortable distance from the left shoulder.
        candidates = [0.05 * k for k in range(-28, 29)]
        waist = min(candidates, key=lambda w: (abs(math.dist(centre, self.shoulder(w)) - 0.58), abs(w)))
        # Struck point, in the drum frame.
        shoulder = self.shoulder(waist)
        towards = (shoulder[0] - centre[0], shoulder[1] - centre[1], 0.0)
        if side == "side":
            towards = (-towards[1], towards[0], 0.0)
        local = matrix.GetInverse().TransformDir(towards)
        scale = radius / math.hypot(local[0], local[1])
        point = matrix.Transform((local[0] * scale, local[1] * scale, self.surface_height(profile, radius)))
        device = self.sim.device
        point = torch.tensor(list(point), device=device, dtype=torch.float32)
        normal = torch.tensor(list(matrix.TransformDir((0.0, 0.0, 1.0))), device=device, dtype=torch.float32)

        arm = self.reach(point, normal, waist, math.radians(pitch))
        if arm is None:
            return None

        # How fast the height changes with the wrist angle.
        self.place(arm, waist)
        start = self.height(matrix, profile)
        bumped = arm.clone()
        bumped[3] += 1e-3
        self.place(bumped, waist)
        gain = (self.height(matrix, profile) - start) / 1e-3  # [m/rad]

        q = self.joint_vector(arm, waist)
        qd = torch.zeros_like(q)
        qd[0, self.arm[3]] = -speed / gain
        target = q.clone()
        target[0, self.arm[3]] -= (CLEARANCE / abs(gain) + 0.1) * math.copysign(1.0, gain)  # 0.1 rad past the surface
        self.robot.write_joint_state_to_sim(q, qd)
        self.robot.reset()
        self.robot.set_joint_position_target(target)
        heights, positions, velocities, free = [], [], [], []
        contact = torch.zeros(len(STICK_PARTS), len(ZONES), device=device)  # largest force per stick part and zone [N]
        for _ in range(round(duration / self.dt)):
            self.step()
            heights.append(self.height(matrix, profile))
            positions.append(stick_state.tip_position(self.robot, self.tip_ids)[0, 0].clone())
            velocities.append(stick_state.tip_velocity(self.robot, self.tip_ids)[0, 0].clone())
            force = stick_state.contact_forces(self.scene)[0].norm(dim=-1)
            free.append(not bool(force.any()))
            contact = torch.maximum(contact, force)
        h = torch.tensor(heights)
        # Reported tip velocity against the change of the reported tip position, away from
        # impacts (the velocity jumps there, so the two cannot agree within one step).
        p, v = torch.stack(positions), torch.stack(velocities)
        free = torch.tensor(free)
        clear = free[1:] & free[:-1]
        clear[1:] &= free[:-2]
        velocity_error = ((p[1:] - p[:-1]) / self.dt - v[1:]).norm(dim=-1)[clear].max().item()
        return {"h": h, "v": torch.diff(h, prepend=h[:1]) / self.dt, "waist": waist, "start": start,
                "contact": contact.cpu(), "velocity_error": velocity_error, "speed": v.norm(dim=-1).max().item()}


def impact(log, dt):
    """Approach speed, deepest point and rebound speed of the first impact."""
    h, v = log["h"], log["v"]
    touching = (h < 0.002).nonzero()
    if len(touching) == 0:
        return float("nan"), h.min().item(), float("nan")
    first = int(touching[0])
    lowest = first + int(torch.argmin(h[first : first + round(0.015 / dt)]))
    v_in = -v[max(first - 1, 0)].item()
    v_out = v[lowest : lowest + round(0.03 / dt)].max().item()
    return v_in, h[lowest].item(), v_out


def report_setup(c: Checker):
    say("=== 1. Setup ===")
    physx = c.sim.get_physics_context()
    props = SCENE_CFG.robot.spawn.articulation_props
    say(f"physics step {c.dt * 1e3:.1f} ms")
    say(f"robot solver iterations: position {props.solver_position_iteration_count}, velocity {props.solver_velocity_iteration_count}")
    say(f"bounce threshold velocity {physx.get_bounce_threshold():.2f} m/s (slower contacts do not bounce)")
    stick = c.sim.stage.GetPrimAtPath("/World/envs/env_0/Robot/drumrobot_RL_urdf/left_stick_tip/tip_collider")
    head = c.sim.stage.GetPrimAtPath("/World/envs/env_0/snare/collisions/center")
    for label, prim in (("stick tip", stick), ("snare head", head)):
        offsets = [prim.GetAttribute(f"physxCollision:{name}Offset") for name in ("contact", "rest")]
        values = [str(a.Get()) if a and a.HasAuthoredValue() else "not set (PhysX default)" for a in offsets]
        material = prim.GetRelationship("material:binding:physics").GetTargets()
        say(f"{label:11s} contact offset: {values[0]}, rest offset: {values[1]}, material: {material[0] if material else 'none (default)'}")
    say(f"stick tip radius {c.stick_radius * 1e3:.1f} mm")
    say(f"robot: {len(c.robot.joint_names)} joints, {len(c.robot.body_names)} links, total mass {c.robot.root_physx_view.get_masses()[0].sum().item():.4f} kg")
    say(f"contact sensors: {len(STICK_PARTS)} stick parts x {len(ZONES)} zones ({len(FILTER_PRIM_PATHS)} colliders)")


def report_rest(c: Checker):
    say()
    say("=== 2. Stick lowered slowly onto the snare head ===")
    log = c.strike("snare", 0.0, "near", speed=0.0, duration=2.0)
    if log is None:
        say("start pose not reachable")
        return
    h, v = log["h"], log["v"]
    say(f"start height {log['start'] * 1e3:.1f} mm, lowest {h.min().item() * 1e3:+.2f} mm")
    say(f"last 0.2 s: height {h[-200:].mean().item() * 1e3:+.2f} mm, largest speed {v[-200:].abs().max().item():.4f} m/s")
    say("(height < 0 means the stick is inside the head)")


def report_speeds(c: Checker):
    say()
    say("=== 3. Strikes on the snare head at several speeds ===")
    say("(the wrist motor brakes the swing, so the approach is slower than ordered)")
    say("ordered [m/s]  approach [m/s]  deepest [mm]  rebound [m/s]  rebound/approach")
    for speed in SPEEDS:
        log = c.strike("snare", 0.0, "near", speed=speed, duration=0.5)
        v_in, lowest, v_out = impact(log, c.dt)
        say(f"{speed:13.1f}  {v_in:14.2f}  {lowest * 1e3:+12.2f}  {v_out:13.2f}  {v_out / v_in:16.2f}")


def touched(contact, threshold=0.5):
    """Sensor cells above `threshold` N, as text: 'part>drum/zone force'."""
    cells = (contact > threshold).nonzero().tolist()
    return ", ".join(f"{STICK_PARTS[i]}>{'/'.join(ZONES[j])} {contact[i, j].item():.0f}N" for i, j in cells) or "nothing"


def report_zones(c: Checker):
    say()
    say("=== 4. Strike on every zone, ordered at 2 m/s ===")
    say("'sensors' lists every stick part and zone that reported more than 0.5 N; 'ok' means exactly the cell aimed at.")
    say("drum     zone   stick  waist [rad]  approach [m/s]  deepest [mm]  rebound/approach  sensors")
    wrong, worst_velocity_error, fastest = 0, 0.0, 0.0
    for drum, zone, radius, side, pitch, part in STRIKES:
        log = c.strike(drum, radius, side, speed=2.0, duration=0.4, pitch=pitch)
        if log is None:
            say(f"{drum:8s} {zone:5s} start pose not reachable")
            wrong += 1
            continue
        v_in, lowest, v_out = impact(log, c.dt)
        expected = torch.zeros(len(STICK_PARTS), len(ZONES), dtype=torch.bool)
        expected[STICK_PARTS.index(part), ZONES.index((drum, zone))] = True
        ok = bool(((log["contact"] > 0.5) == expected).all())
        wrong += not ok
        worst_velocity_error, fastest = max(worst_velocity_error, log["velocity_error"]), max(fastest, log["speed"])
        shown = "tip" if part == "left_tip" else "shaft"
        say(f"{drum:8s} {zone:5s}  {shown:5s} {log['waist']:11.2f}  {v_in:14.2f}  {lowest * 1e3:+12.2f}  {v_out / v_in:16.2f}  {'ok ' if ok else 'NOT AS AIMED '}[{touched(log['contact'])}]")
    say()
    say(f"strikes where the sensors did not report exactly the zone aimed at: {wrong} of {len(STRIKES)}")
    say(f"reported tip velocity against the change of the reported tip position, outside contact: largest difference {worst_velocity_error:.3f} m/s (tip speeds up to {fastest:.1f} m/s)")


def main():
    props = SCENE_CFG.robot.spawn.articulation_props
    if args.position_iterations is not None:
        props.solver_position_iteration_count = args.position_iterations
    if args.velocity_iterations is not None:
        props.solver_velocity_iteration_count = args.velocity_iterations
    sim = SimulationContext(SIMULATION_CFG)
    scene = InteractiveScene(SCENE_CFG)
    sim.reset()
    scene.update(sim.get_physics_dt())
    checker = Checker(sim, scene)
    report_setup(checker)
    report_rest(checker)
    report_speeds(checker)
    report_zones(checker)
    sim.clear_all_callbacks()
    sim.clear_instance()


if __name__ == "__main__":
    main()
    simulation_app.close()
