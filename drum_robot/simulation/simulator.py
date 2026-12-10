"""Builds the scene and steps physics. Import only after the Isaac Sim app is running."""

from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext

from drum_robot.sensors.contact_cfg import STICK_PARTS, ZONES
from drum_robot.state import stick_state


def run(
    simulation_app,
    sim_cfg: SimulationCfg,
    scene_cfg: InteractiveSceneCfg,
    duration: float | None = None,
    joint_targets: dict[str, float] | None = None,
    later_targets: dict[str, float] | None = None,
    later_time: float = 1.5,
):
    """Step the simulation until the app closes, or for `duration` simulated seconds.

    The robot starts in its initial joint pose and the motors hold it. `joint_targets` (joint name -> angle in rad)
    replaces the position target of the named joints, and `later_targets` replaces them
    again `later_time` simulated seconds in. A line is printed whenever a stick starts to
    touch a drum zone.
    """
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=(1.5, 2.5, 1.8), target=(0.0, 0.0, 1.0))
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    robot = scene["robot"]
    # Start in the initial pose. Without this the robot starts with every joint at 0 and the
    # motors swing the arms up into the pose, through whatever is in the way.
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    target = robot.data.default_joint_pos.clone()
    for name, angle in (joint_targets or {}).items():
        target[:, robot.find_joints(name)[0]] = angle
    robot.set_joint_position_target(target)
    print("joints: " + ", ".join(robot.joint_names), flush=True)

    dt = sim.get_physics_dt()
    steps_per_second = round(1.0 / dt)
    step = 0
    touching = set()
    while simulation_app.is_running() and (duration is None or step * dt < duration):
        # One physics step per pass. sim.step() with rendering would advance physics by a
        # whole rendered frame (render_interval steps) at once.
        if later_targets and step == round(later_time / dt):
            for name, angle in later_targets.items():
                target[:, robot.find_joints(name)[0]] = angle
            robot.set_joint_position_target(target)
            print(f"[t={step * dt:7.3f}s] targets changed: {later_targets}", flush=True)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt)
        step += 1
        if step % sim_cfg.render_interval == 0:
            sim.render()
        forces = stick_state.contact_forces(scene)[0].norm(dim=-1)  # (stick parts, zones)
        now = {(part, zone) for part, zone in (forces > 0).nonzero().tolist()}
        for part, zone in sorted(now - touching):
            print(f"[t={step * dt:7.3f}s] {STICK_PARTS[part]} touches {'/'.join(ZONES[zone])}: {forces[part, zone].item():.1f} N", flush=True)
        touching = now
        if step % steps_per_second == 0:
            joint_pos = ", ".join(f"{q:+.3f}" for q in robot.data.joint_pos[0].tolist())
            print(f"[t={step * dt:6.2f}s] joint_pos [rad]: {joint_pos}", flush=True)

    # Release the simulation context before the app closes. Without this, Isaac Lab's
    # stop handler keeps rendering forever when the loop ends while the app is running.
    sim.clear_all_callbacks()
    sim.clear_instance()
