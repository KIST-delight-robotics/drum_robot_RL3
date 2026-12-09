"""Builds the scene and steps physics. Import only after the Isaac Sim app is running."""

from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext


def run(simulation_app, sim_cfg: SimulationCfg, scene_cfg: InteractiveSceneCfg, duration: float | None = None):
    """Step the simulation until the app closes, or for `duration` simulated seconds.

    No joint command is sent: the joints are passive and move under gravity and contact only.
    """
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=(1.5, 2.5, 1.8), target=(0.0, 0.0, 1.0))
    scene = InteractiveScene(scene_cfg)
    sim.reset()

    robot = scene["robot"]

    dt = sim.get_physics_dt()
    steps_per_second = round(1.0 / dt)
    step = 0
    while simulation_app.is_running() and (duration is None or step * dt < duration):
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        step += 1
        if step % steps_per_second == 0:
            joint_pos = ", ".join(f"{q:+.3f}" for q in robot.data.joint_pos[0].tolist())
            print(f"[t={step * dt:6.2f}s] joint_pos [rad]: {joint_pos}", flush=True)

    # Release the simulation context before the app closes. Without this, Isaac Lab's
    # stop handler keeps rendering forever when the loop ends while the app is running.
    sim.clear_all_callbacks()
    sim.clear_instance()
