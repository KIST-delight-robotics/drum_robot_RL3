"""Settings of the drum environment."""

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from drum_robot.observations.observation_cfg import ObservationCfg
from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.simulation.scene_cfg import SCENE_CFG
from drum_robot.simulation.simulation_cfg import SIMULATION_CFG
from drum_robot.tasks.hit_matcher_cfg import HitMatcherCfg
from drum_robot.tasks.score.score import ScoreMix
from drum_robot.tasks.score.score_cfg import ScoreCfg


# One drum per environment (a different one each), 16 quarter notes at 100 BPM: 0.6 s apart
# from 0.5 s on, 10 s in all. The simplest task, for tests and for comparison; not what the
# first training plays.
REPEAT_SCORE_CFG = ScoreCfg(kind_weights={"repeat": 1.0}, bpm_range=(100, 100), quarter_note_probability=1.0)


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
    # the target lead of the measured angle, then within the joint limits. The action itself
    # is not clipped: the joint limits set the range.
    action_scale: float = 1.0  # [rad] per unit of action, every joint
    # Target lead per motor group of robot_cfg.py. A group in target_lead_full_range gets the
    # smallest lead at which the PD, K * lead - D * speed, never asks for less than the motor
    # can give, up to its velocity limit (dc_motor.full_range_lead; wrist 0.97 rad). Any other
    # group gets target_lead_scale (1 if not listed) * effort limit / stiffness. At 1 the
    # damping takes back the torque once the joint moves and it stops speeding up at
    # effort / damping; at 3 the arm (0.93 rad) is held back by its torque-speed curve up to
    # about 14 rad/s, and by the PD above that.
    target_lead_scale: dict[str, float] = {"arm": 3.0}
    target_lead_full_range: list[str] = ["wrist"]

    # True: the waist is not the policy's. It turns to the angle of the reward's waist mode
    # (Reward.waist.goal), at no more than waist_follow_rate. The action keeps its size; its
    # waist entry is not used. A first value, not tuned.
    waist_follow: bool = False
    waist_follow_rate: float = 3.0  # [rad/s]
    # What follows each physics step (stick state, hit detector, hit matcher) is recorded as
    # a CUDA graph and replayed (step_graph.py). Same results; off on the CPU. Turn it off to
    # step through that code or to change it while it runs.
    cuda_graph: bool = True

    observation: ObservationCfg = ObservationCfg()
    # What to play. Set for the first training: every kind of score with the same share, the
    # patterns at 100 BPM (an eighth note 0.3 s), the random scores 0.3 to 0.6 s apart,
    # intensity 0.5. A score lasts 5.5 to 10.3 s. Planned for later:
    #   ScoreCfg(kind_weights={"repeat": 0.1, "rudiment": 0.1, "groove": 0.3, "groove_fill": 0.1,
    #                          "syncopation": 0.1, "random": 0.3})   with the default 60 to 120 BPM
    # One ScoreCfg, or (weight, ScoreCfg) pairs: a mix, e.g. of the stages (tasks/score/stages.py).
    score: ScoreMix = ScoreCfg(
        kind_weights={"repeat": 1.0, "rudiment": 1.0, "groove": 1.0, "groove_fill": 1.0, "syncopation": 1.0, "random": 1.0},
        bpm_range=(100, 100),
        quarter_note_probability=0.5,
        intensity_range=(0.5, 0.5),
        interval_s=(0.3, 0.6),
        max_hits=32,
        num_hits=16,
    )
    matcher: HitMatcherCfg = HitMatcherCfg()
    reward: RewardCfg = RewardCfg()

    # Time limit from outside [s]; None = none. An episode ends by itself when its score is
    # over (terminated); this limit ends it earlier (truncated).
    episode_length_s: float | None = None
