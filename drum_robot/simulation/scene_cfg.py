"""Scene: ground plane, light, one drum robot, its eight drums and the stick contact sensors."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from drum_robot.instruments.drum_cfg import (
    CRASH_LEFT,
    CRASH_RIGHT,
    FLOOR_TOM,
    HIGH_TOM,
    HIHAT,
    MID_TOM,
    RIDE,
    SNARE,
)
from drum_robot.robots.robot_cfg import DRUM_ROBOT_CFG
from drum_robot.sensors.contact_cfg import (
    LEFT_BODY_CONTACT,
    LEFT_TIP_CONTACT,
    RIGHT_BODY_CONTACT,
    RIGHT_TIP_CONTACT,
)


@configclass
class DrumRobotSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )

    robot: ArticulationCfg = DRUM_ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    snare: AssetBaseCfg = SNARE
    floor: AssetBaseCfg = FLOOR_TOM
    mid: AssetBaseCfg = MID_TOM
    high: AssetBaseCfg = HIGH_TOM
    hihat: AssetBaseCfg = HIHAT
    ride: AssetBaseCfg = RIDE
    crash_r: AssetBaseCfg = CRASH_RIGHT
    crash_l: AssetBaseCfg = CRASH_LEFT

    # Named "<stick part>_contact", as drum_robot.state.stick_state expects.
    left_tip_contact: ContactSensorCfg = LEFT_TIP_CONTACT
    left_body_contact: ContactSensorCfg = LEFT_BODY_CONTACT
    right_tip_contact: ContactSensorCfg = RIGHT_TIP_CONTACT
    right_body_contact: ContactSensorCfg = RIGHT_BODY_CONTACT


SCENE_CFG = DrumRobotSceneCfg(num_envs=1, env_spacing=2.0)
