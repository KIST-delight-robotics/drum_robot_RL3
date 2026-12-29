"""Settings of the drum environment."""

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from drum_robot.observations.observation_cfg import ObservationCfg
from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.simulation.scene_cfg import SCENE_CFG
from drum_robot.simulation.simulation_cfg import SIMULATION_CFG
from drum_robot.tasks.hit_matcher_cfg import HitMatcherCfg
from drum_robot.tasks.score import ScoreCfg


@configclass
class DrumEnvCfg:
    sim: SimulationCfg = SIMULATION_CFG  # physics step and device
    scene: InteractiveSceneCfg = SCENE_CFG
    num_envs: int = 1024

    # Physics steps per policy step: 1000 Hz physics, 10 ms policy (100 Hz).
    # drum_robot_RL2 and the values it exported for the real controller used 15 ms.
    decimation: int = 10
    # With a window: draw it every this many policy steps (play sets the video frame interval).
    render_every: int = 1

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

    # What follows each physics step (stick state, hit detector, hit matcher) is recorded as
    # a CUDA graph and replayed (step_graph.py). Same results; off on the CPU. Turn it off to
    # step through that code or to change it while it runs.
    cuda_graph: bool = True

    observation: ObservationCfg = ObservationCfg()
    # What to play: the stages of tasks/stages mixed by weight; default stage 1.
    score: ScoreCfg = ScoreCfg()
    matcher: HitMatcherCfg = HitMatcherCfg()
    reward: RewardCfg = RewardCfg()

    # Time limit from outside [s]; None = none. An episode ends by itself when its score is
    # over (terminated); this limit ends it earlier (truncated).
    episode_length_s: float | None = None


# Physics and policy rates of the runs before 12-22; a run's settings.json keeps its own ("rates").
PHYSICS_HZ, POLICY_HZ = 1000, 100


def set_rates(cfg: DrumEnvCfg, physics_hz: int, policy_hz: int) -> None:
    """Run the physics at physics_hz and the policy at policy_hz (a whole number of physics steps
    each). The scene is drawn at about 50 Hz."""
    for name, value in (("physics_hz", physics_hz), ("policy_hz", policy_hz)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"set_rates: {name} = {value!r}: expected a whole number of at least 1")
    if physics_hz % policy_hz:
        raise ValueError(f"set_rates: physics {physics_hz} Hz is not a whole number of policy steps of {policy_hz} Hz")
    cfg.sim = cfg.sim.replace(dt=1.0 / physics_hz, render_interval=max(1, round(physics_hz / 50)))
    cfg.decimation = physics_hz // policy_hz


def rates_of_run(checkpoint: str) -> tuple[int, int]:
    """(physics_hz, policy_hz) of the run of a model_<iteration>.pt, from its settings.json;
    PHYSICS_HZ, POLICY_HZ if it has none."""
    import json, os
    path = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "settings.json")
    if os.path.exists(path):
        with open(path) as file:
            rates = json.load(file).get("rates")
        if rates:
            return int(rates["physics_hz"]), int(rates["policy_hz"])
    return PHYSICS_HZ, POLICY_HZ


def window_of_run(checkpoint: str) -> float | None:
    """ScoreCfg.window_by_time_s of the run of a model_<iteration>.pt, from its settings.json;
    None (a note leaves when answered or missed) if it has none."""
    import json, os
    path = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "settings.json")
    if os.path.exists(path):
        with open(path) as file:
            return json.load(file).get("score", {}).get("window_by_time_s")
    return None
