"""Check the contact between a stick and the drums: resting, strikes at several speeds, every zone.

    python scripts/checks/check_drums.py --headless

The stick is placed above a point on a drum, then swung down by the wrist. Heights are
measured from the drum surface (taken from the visual meshes) to the lowest point of the
stick's tip. The zone table also shows what the contact sensors reported, against the zone
that was aimed at, and the last table what the hit detector made of each strike.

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
from drum_robot.instruments.drum_cfg import DRUMS, PLAYING_RADIUS
from drum_robot.tasks.hit_detector import CENTER_LIMIT, REST_TIME, STICKS, HitDetector

ARM = ["shoulder_1", "shoulder_2", "elbow", "wrist"]
SHOULDER_RADIUS = 0.26  # shoulder: distance from the waist axis [m]
# shoulder_1 angle that holds the arm not in use out to the side [rad]
PARKED = {"left": -2.9, "right": -0.2}
# Arm shapes of the real robot to start the pose search from (drum_robot_RL2 IK results, as USD angles).
STARTS = {
    "left": ((-1.4, 0.0, 1.5, -0.17), (-1.3, -0.8, 1.8, -0.17), (-1.6, 0.3, 1.3, -0.17), (-1.6, 0.3, 2.2, 1.2)),
    "right": ((-1.7, 0.3, -1.4, 0.17), (-1.7, 0.5, -1.6, 0.17), (-1.5, -0.4, -1.1, 0.17), (-2.5, -1.2, -0.5, -0.5)),
}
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
    ("snare", "center", 0.137, "side", 20, "left_tip"),  # on the head, 0.9 of its radius out: off centre
    ("snare", "rim", 0.158, "side", 20, "left_tip"),
    ("snare", "rim", 0.10, "near", 3, "left_body"),  # nearly flat: the shaft lands on the rim
    ("floor", "center", 0.0, "near", 20, "left_tip"),
    ("mid", "center", 0.0, "near", 20, "left_tip"),
    ("high", "center", 0.0, "near", 20, "left_tip"),
    # The hi-hat bow is played by the right arm: inside its joint limits the left arm can only
    # hold the stick over it with the elbow and the wrist at their ends.
    ("hihat", "bow", 0.08, "near", 20, "right_tip"),
    ("hihat", "bow", 0.0, "near", 20, "right_tip"),  # on the bell, which counts as bow on the hi-hat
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
        self.waist = self.names.index("waist_joint")
        self.use("left")
        self.tip_ids = stick_state.tip_body_ids(self.robot)
        self.stick_radius = stick_state.TIP_RADIUS
        self.axis_local = torch.tensor([[1.0, 0.0, 0.0]], device=sim.device)
        self.detector = HitDetector(scene.env_origins, self.dt)

    def use(self, side):
        """Choose the arm that strikes; the other one is held out to the side."""
        self.side, self.other = side, "right" if side == "left" else "left"
        self.k = 0 if side == "left" else 1  # index of the stick
        self.arm = [self.names.index(f"{side}_{name}") for name in ARM]
        self.wrist_body = self.robot.body_names.index(f"{side}_wrist")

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
        """World position of the centre of the striking stick's tip, and the stick direction."""
        quat = self.robot.data.body_quat_w[0, self.wrist_body].unsqueeze(0)
        return stick_state.tip_position(self.robot, self.tip_ids)[0, self.k], math_utils.quat_apply(quat, self.axis_local)[0]

    def joint_vector(self, arm, waist):
        q = self.robot.data.default_joint_pos.clone()
        q[0, self.names.index(f"{self.other}_shoulder_1")] = PARKED[self.other]  # away from the drums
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

    def shoulder(self, waist):
        x = -SHOULDER_RADIUS if self.side == "left" else SHOULDER_RADIUS
        return (x * math.cos(waist), x * math.sin(waist), 1.0)

    def reach(self, point, normal, waist, pitch):
        """Arm joints that put the stick tip CLEARANCE above `point` at `pitch` [rad] to the surface, or None."""
        goal = point + normal * (CLEARANCE + self.stick_radius)
        shoulder = self.shoulder(waist)

        def residual(x):
            end, direction = self.place(x, waist)
            return torch.cat([end - goal, 0.1 * (direction @ normal + math.sin(pitch)).reshape(1)])

        # Start from arm shapes of the real robot and stay inside the joint limits; without
        # them the search can settle on the other shape of the arm (elbow bent backwards).
        limits = self.robot.data.joint_pos_limits[0, self.arm]
        for start in STARTS[self.side]:
            arm = torch.tensor(start, device=self.sim.device).clamp(limits[:, 0], limits[:, 1])
            for _ in range(40):
                r = residual(arm)
                if r[:3].norm() < 5e-4 and r[3].abs() < 1e-3:
                    # Accept only a pose where the stick points away from the shoulder.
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
                arm = (arm + (-jacobian.T @ torch.linalg.solve(damped, r)).clamp(-0.3, 0.3)).clamp(limits[:, 0], limits[:, 1])
        return None

    def strike(self, drum, radius, side, speed, duration, pitch=PITCH):
        """Swing the wrist down onto a drum from CLEARANCE above it and log the stick tip.

        pitch: angle between the stick and the surface at the start [deg].

        speed: speed of the stick end towards the surface at the start [m/s]; 0 lets the motor lower it.
        Returns None if the start pose could not be reached, else the height and its rate at every step.
        """
        matrix, profile = self.drum(drum)
        centre = matrix.ExtractTranslation()
        # Turn the waist so that the drum is at a comfortable distance from the left shoulder;
        # try the next best angles if the arm cannot take the pose inside its joint limits.
        device = self.sim.device
        normal = torch.tensor(list(matrix.TransformDir((0.0, 0.0, 1.0))), device=device, dtype=torch.float32)
        candidates = [0.05 * k for k in range(-31, 32)]
        candidates.sort(key=lambda w: (abs(math.dist(centre, self.shoulder(w)) - 0.58), abs(w)))
        arm = None
        for waist in candidates[:6] + [0.0]:
            # Struck point, in the drum frame.
            shoulder = self.shoulder(waist)
            towards = (shoulder[0] - centre[0], shoulder[1] - centre[1], 0.0)
            if side == "side":
                towards = (-towards[1], towards[0], 0.0)
            local = matrix.GetInverse().TransformDir(towards)
            scale = radius / math.hypot(local[0], local[1])
            point = matrix.Transform((local[0] * scale, local[1] * scale, self.surface_height(profile, radius)))
            point = torch.tensor(list(point), device=device, dtype=torch.float32)
            arm = self.reach(point, normal, waist, math.radians(pitch))
            if arm is None:
                continue
            # The wrist must be able to swing 0.1 rad past the surface inside its limits.
            self.place(arm, waist)
            start = self.height(matrix, profile)
            bumped = arm.clone()
            bumped[3] += 1e-3
            self.place(bumped, waist)
            gain = (self.height(matrix, profile) - start) / 1e-3  # [m/rad]
            end = arm[3].item() - (CLEARANCE / abs(gain) + 0.1) * math.copysign(1.0, gain)
            low, high = self.robot.data.joint_pos_limits[0, self.arm[3]].tolist()
            if low < end < high:
                break
            arm = None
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
        self.detector.reset(torch.arange(self.scene.num_envs, device=device))
        events = []  # (physics step, kind, stick, zone, speed, distance)
        contact = torch.zeros(len(STICK_PARTS), len(ZONES), device=device)  # largest force per stick part and zone [N]
        for _ in range(round(duration / self.dt)):
            self.step()
            heights.append(self.height(matrix, profile))
            positions.append(stick_state.tip_position(self.robot, self.tip_ids)[0, self.k].clone())
            velocities.append(stick_state.tip_velocity(self.robot, self.tip_ids)[0, self.k].clone())
            forces = stick_state.contact_forces(self.scene)
            force = forces[0].norm(dim=-1)
            free.append(not bool(force.any()))
            contact = torch.maximum(contact, force)
            hits = self.detector.step(forces, stick_state.tip_position(self.robot, self.tip_ids),
                                      stick_state.tip_velocity(self.robot, self.tip_ids),
                                      *stick_state.wrist_swing(self.robot, self.tip_ids, *stick_state.wrist_body_ids(self.robot)))
            for kind in ("hit", "off_center", "tip_bad_zone", "body_touch"):
                for stick, zone in getattr(hits, kind)[0].nonzero().tolist():
                    events.append((hits.physics_step[0].item(), kind, stick, zone,
                                   hits.speed[0, stick, zone].item(), hits.distance[0, stick, zone].item()))
        h = torch.tensor(heights)
        # Reported tip velocity against the change of the reported tip position, away from
        # impacts (the velocity jumps there, so the two cannot agree within one step).
        p, v = torch.stack(positions), torch.stack(velocities)
        free = torch.tensor(free)
        clear = free[1:] & free[:-1]
        clear[1:] &= free[:-2]
        velocity_error = ((p[1:] - p[:-1]) / self.dt - v[1:]).norm(dim=-1)[clear].max().item()
        return {"h": h, "v": torch.diff(h, prepend=h[:1]) / self.dt, "waist": waist, "start": start,
                "contact": contact.cpu(), "velocity_error": velocity_error, "speed": v.norm(dim=-1).max().item(),
                "events": events, "hits": hits}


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
    say("drum     zone    stick        waist [rad]  approach [m/s]  deepest [mm]  rebound/approach  sensors")
    wrong, worst_velocity_error, fastest = 0, 0.0, 0.0
    logs = []
    for strike in STRIKES:
        drum, zone, radius, side, pitch, part = strike
        c.use(part.split("_")[0])
        log = c.strike(drum, radius, side, speed=2.0, duration=0.4, pitch=pitch)
        logs.append(log)
        if log is None:
            say(f"{drum:8s} {zone:6s} start pose not reachable")
            wrong += 1
            continue
        v_in, lowest, v_out = impact(log, c.dt)
        log["v_in"] = v_in
        expected = torch.zeros(len(STICK_PARTS), len(ZONES), dtype=torch.bool)
        expected[STICK_PARTS.index(part), ZONES.index((drum, zone))] = True
        ok = bool(((log["contact"] > 0.5) == expected).all())
        wrong += not ok
        worst_velocity_error, fastest = max(worst_velocity_error, log["velocity_error"]), max(fastest, log["speed"])
        shown = part.replace("_body", "_shaft")
        say(f"{drum:8s} {zone:6s}  {shown:11s} {log['waist']:11.2f}  {v_in:14.2f}  {lowest * 1e3:+12.2f}  {v_out / v_in:16.2f}  {'ok ' if ok else 'NOT AS AIMED '}[{touched(log['contact'])}]")
    say()
    c.use("left")
    say(f"strikes where the sensors did not report exactly the zone aimed at: {wrong} of {len(STRIKES)}")
    say(f"reported tip velocity against the change of the reported tip position, outside contact: largest difference {worst_velocity_error:.3f} m/s (tip speeds up to {fastest:.1f} m/s)")
    return logs


def report_hits(c: Checker, logs):
    say()
    say("=== 5. Hit detector on the strikes of section 4 ===")
    say(f"center limit {CENTER_LIMIT} of the head radius, resting after {REST_TIME * 1e3:.0f} ms of unbroken contact")
    say("'first' is the first thing the detector reported; 'speed' its tip speed towards the surface one step before")
    say("(section 4 measures the same from the tip height); 'dist' the tip distance from the drum axis / playing radius.")
    say("drum     zone    aimed dist  expected      first         at [ms]  speed [m/s]  sec.4 [m/s]   dist  hits  other events           tip on drum at end [ms]")
    wrong = 0
    for (drum, zone, radius, side, pitch, part), log in zip(STRIKES, logs):
        if log is None:
            continue
        aimed = radius / PLAYING_RADIUS[drum]
        k = 0 if part.startswith("left") else 1
        if part.endswith("_body"):
            expected = "body_touch"
        elif zone in ("rim", "shell"):
            expected = "tip_bad_zone"
        elif zone == "center" and aimed > CENTER_LIMIT:
            expected = "off_center"
        else:
            expected = "hit"
        events, hits = log["events"], log["hits"]
        index = ZONES.index((drum, zone))
        if not events:
            say(f"{drum:8s} {zone:6s} {aimed:10.2f}  {expected:12s}  nothing reported")
            wrong += 1
            continue
        step, kind, stick, where, speed, distance = events[0]
        ok = kind == expected and stick == k and where == index
        count = hits.hit_count[0].sum().item()
        # Everything reported on another zone, by the other stick, or of a kind that is neither the first nor a hit.
        other = sorted({f"{e[1]}>{'/'.join(ZONES[e[3]])}" for e in events if (e[2], e[3]) != (k, index) or e[1] not in (kind, "hit")})
        counted = sum(e[1] == "hit" for e in events)
        ok &= counted == count
        wrong += not ok
        say(f"{drum:8s} {zone:6s} {aimed:10.2f}  {expected:12s}  {kind:12s} {step:8d}  {speed:11.2f}  {log['v_in']:11.2f}  {distance:5.2f}  {count:4d}  {', '.join(other) or '-':22s} "
            f"{hits.tip_contact_time[0, k].item() * 1e3:6.0f}{' resting' if hits.tip_resting[0, k] else ''}  {'ok' if ok else 'NOT AS EXPECTED'}")
    say()
    say(f"strikes whose first report was not the expected one: {wrong} of {len(STRIKES)}")
    # Drum frames used by the detector against those of the prims on the stage.
    worst_pos, worst_normal = 0.0, 0.0
    for k, name in enumerate(DRUMS):
        matrix, _ = c.drum(name)
        pos = torch.tensor(list(matrix.ExtractTranslation()), dtype=torch.float32)
        normal = torch.tensor(list(matrix.TransformDir((0.0, 0.0, 1.0))), dtype=torch.float32)
        worst_pos = max(worst_pos, (c.detector.drum_pos[0, k].cpu() - pos).norm().item())
        worst_normal = max(worst_normal, (c.detector.drum_normal[k].cpu() - normal).norm().item())
    say(f"drum frames of the detector against the stage, 8 drums: origin within {worst_pos * 1e3:.3f} mm, normal within {worst_normal:.1e}")
    # Reset: one environment's history is cleared.
    c.detector.reset(torch.arange(c.scene.num_envs, device=c.sim.device))
    d = c.detector
    cleared = not (d.hit_count.any() or d.physics_step.any() or d.tip_touched.any() or d.tip_contact_time.any())
    say(f"reset clears the counters and the contact history: {'OK' if cleared else 'FAILED'}")


def report_sequence(c: Checker):
    say()
    say("=== 6. Hit detector on a made-up contact sequence (2 environments, no physics) ===")
    device = c.sim.device
    origins = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], device=device)
    detector = HitDetector(origins, c.dt)
    center, rim = ZONES.index(("snare", "center")), ZONES.index(("snare", "rim"))
    bow, edge = ZONES.index(("ride", "bow")), ZONES.index(("ride", "edge"))
    tip = {"left": STICK_PARTS.index("left_tip"), "right": STICK_PARTS.index("right_tip")}
    # Tips above the middle of the snare (left) and the ride (right), in both environments.
    tip_pos = torch.stack([detector.drum_pos[:, list(DRUMS).index("snare")], detector.drum_pos[:, list(DRUMS).index("ride")]], dim=1)
    tip_vel = torch.zeros(2, 2, 3, device=device)
    # Environment 0, step by step: (left tip zones, right tip zones) with a force of 10 N.
    # Environment 1 gets no contact, except a force below the contact threshold at the start.
    steps = [([center], []), ([center], []), ([center, rim], []), ([rim], []), ([], []), ([center], [bow]),
             ([], [bow, edge]), ([], [edge]), ([], [])] + [([], [])] * 2
    names = ["left lands on the snare center", "stays", "slides: center and rim", "rim only", "lifts off",
             "left lands on the center again, right on the ride bow", "right slides: bow and edge", "edge only", "lifts off", "", ""]
    expected = [  # (kind, stick, zone) in environment 0
        {("hit", 0, center)}, set(), {("tip_bad_zone", 0, rim)}, set(), set(),
        {("hit", 0, center), ("hit", 1, bow)}, set(), set(), set(), set(), set()]
    failures = 0
    longest = 0.0
    for k, (left, right) in enumerate(steps):
        forces = torch.zeros(2, len(STICK_PARTS), len(ZONES), 3, device=device)
        for zone in left:
            forces[0, tip["left"], zone, 2] = 10.0
        for zone in right:
            forces[0, tip["right"], zone, 2] = 10.0
        if k == 0:
            forces[1, tip["left"], center, 2] = 1e-4
        hits = detector.step(forces, tip_pos, tip_vel, torch.zeros_like(tip_vel), torch.zeros_like(tip_vel))
        got = {(kind, stick, zone) for kind in ("hit", "off_center", "tip_bad_zone", "body_touch")
               for stick, zone in getattr(hits, kind)[0].nonzero().tolist()}
        quiet = not any(getattr(hits, kind)[1].any() for kind in ("hit", "off_center", "tip_bad_zone", "body_touch", "tip_onset"))
        ok = got == expected[k] and quiet
        failures += not ok
        longest = max(longest, hits.tip_contact_time[0, 0].item())
        if names[k]:
            shown = ", ".join(f"{kind} {STICKS[stick]}>{'/'.join(ZONES[zone])}" for kind, stick, zone in sorted(got)) or "-"
            say(f"step {k + 1:2d}  {names[k]:54s} {shown:44s} left tip on the drums {hits.tip_contact_time[0, 0].item() * 1e3:3.0f} ms  {'ok' if ok else 'NOT AS EXPECTED'}")
    count = hits.hit_count
    counts_ok = count[0, 0, center].item() == 2 and count[0, 1, bow].item() == 1 and count[0].sum().item() == 3 and count[1].sum().item() == 0
    time_ok = abs(longest - 4 * c.dt) < 1e-9  # steps 1 to 4: unbroken through the change of zone
    detector.reset(torch.tensor([0], device=device))
    reset_ok = detector.hit_count[0].sum().item() == 0 and detector.physics_step.tolist() == [0, len(steps)]
    say(f"steps not as expected: {failures} of {len(steps)}; hit counts (left center 2, right bow 1, environment 1 none): {'OK' if counts_ok else 'FAILED'}; "
        f"contact time kept through the zone change: {'OK' if time_ok else 'FAILED'}; reset of environment 0 only: {'OK' if reset_ok else 'FAILED'}")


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
    report_hits(checker, report_zones(checker))
    report_sequence(checker)
    sim.clear_all_callbacks()
    sim.clear_instance()


if __name__ == "__main__":
    main()
    simulation_app.close()
