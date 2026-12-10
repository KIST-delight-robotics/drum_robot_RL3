"""Settings of the drum environment."""

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from drum_robot.observations.observation_cfg import ObservationCfg
from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.simulation.scene_cfg import SCENE_CFG
from drum_robot.simulation.simulation_cfg import SIMULATION_CFG
from drum_robot.tasks.hit_matcher_cfg import HitMatcherCfg
from drum_robot.tasks.score_cfg import ScoreCfg


@configclass
class DrumEnvCfg:
    sim: SimulationCfg = SIMULATION_CFG  # physics step and device
    scene: InteractiveSceneCfg = SCENE_CFG
    num_envs: int = 1024

    # Physics steps per policy step: 1000 Hz physics, 10 ms policy (100 Hz).
    # drum_robot_RL2 and the values it exported for the real controller used 15 ms.
    decimation: int = 10

    # Joints the policy drives. The action follows the order these have in the robot.
    controlled_joints: list[str] = [
        "waist_joint",
        "left_shoulder_1",
        "left_shoulder_2",
        "left_elbow",
        "left_wrist",
        "right_shoulder_1",
        "right_shoulder_2",
        "right_elbow",
        "right_wrist",
    ]

    # Joint target = start pose (robot_cfg.py) + action_scale * action, then kept within
    # effort limit / stiffness of the measured angle (so that the position error alone never
    # asks for more than the motor's torque limit; from drum_robot_RL2), then within the
    # joint limits. The action itself is not clipped: the joint limits set the range.
    action_scale: float = 1.0  # [rad] per unit of action, every joint

    observation: ObservationCfg = ObservationCfg()
    # Stages of training, easiest first; A is set. Only these settings change between them.
    #   A  one drum repeated (a different one per environment), 0.6 s apart
    #   B  one drum repeated, 0.3 to 0.6 s apart       interval_s=(0.3, 0.6)
    #   C  drums drawn anew for every hit, 0.6 s apart  mode="random"
    #   D  drums drawn anew, 0.3 to 0.6 s apart
    #   E  with two drums at once                       double_hit_probability > 0
    score: ScoreCfg = ScoreCfg(mode="repeat", interval_s=(0.6, 0.6))
    matcher: HitMatcherCfg = HitMatcherCfg()
    reward: RewardCfg = RewardCfg()

    # Time limit from outside [s]; None = none. An episode ends by itself when its score is
    # over, after 10 s with the settings of stage A (terminated); this limit ends it earlier
    # (truncated).
    episode_length_s: float | None = None
