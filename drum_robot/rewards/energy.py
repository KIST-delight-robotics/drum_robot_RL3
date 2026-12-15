"""energy: the mechanical work of the joints (RewardCfg, state/joint_work.py)."""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.score.score import Score

TERMS = ["energy"]
# Per joint of the action: its work [J] and the physics steps its torque was at the limit.
# Per arm (its joints, without the waist), by what the hand has ahead: work [J] and time [s],
# both arms added.
#   strike   its next open hit is less than ready_time_full away
#   waiting  further away
#   idle     no hit left
PHASES = ("strike", "waiting", "idle")
STATS = {"joint_work": "joint", "torque_limited": "joint"}
STATS.update({f"arm_{what}_{phase}": "env" for what in ("work", "time") for phase in PHASES})


def compute(cfg: RewardCfg, score: Score, work: torch.Tensor, limited: torch.Tensor, hand_joints: torch.Tensor,
            policy_dt: float, terms: dict, stats: dict):
    """work, limited: (N, A) `JointWork` of the policy step. hand_joints: (2, A) bool, the
    joints of the left and of the right arm. The work already holds the time: no policy_dt."""
    terms["energy"] = cfg.energy * work.sum(dim=1)
    stats["joint_work"] = work
    stats["torque_limited"] = limited
    arm = work @ hand_joints.float().T  # (N, 2)
    has_hit = score.next_drum[:, 0] >= 0
    soon = score.time_to_hit[:, 0] < cfg.ready_time_full
    for phase, mask in zip(PHASES, (has_hit & soon, has_hit & ~soon, ~has_hit)):
        stats[f"arm_work_{phase}"] = (arm * mask).sum(dim=1)
        stats[f"arm_time_{phase}"] = mask.sum(dim=1) * policy_dt
