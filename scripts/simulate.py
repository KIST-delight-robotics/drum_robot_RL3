"""Run the basic physics scene: one drum robot on a ground plane.

    python scripts/simulate.py                           # GUI, until the window is closed
    python scripts/simulate.py --headless --duration 5   # headless, 5 simulated seconds
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Simulate the drum robot on a ground plane.")
parser.add_argument("--duration", type=float, default=None, help="Simulated seconds to run. Default: until closed.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

simulation_app = AppLauncher(args).app

# Isaac Lab modules can be imported only after the app is launched.
from drum_robot.simulation.scene_cfg import SCENE_CFG
from drum_robot.simulation.simulation_cfg import SIMULATION_CFG
from drum_robot.simulation.simulator import run

if __name__ == "__main__":
    run(simulation_app, SIMULATION_CFG.replace(device=args.device), SCENE_CFG, duration=args.duration)
    simulation_app.close()
