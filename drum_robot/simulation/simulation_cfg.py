"""Physics simulation settings. Everything not listed here uses the Isaac Lab default.

Contact properties (friction, restitution, bounce threshold) are left at their
defaults until the drums are added; see docs/robot_physics.md.
"""

from isaaclab.sim import PhysxCfg, SimulationCfg

SIMULATION_CFG = SimulationCfg(
    dt=0.001,  # physics at 1000 Hz
    render_interval=20,  # rendering at 50 Hz
    gravity=(0.0, 0.0, -9.81),
    use_fabric=True,
    physx=PhysxCfg(solver_type=1),  # TGS
)
