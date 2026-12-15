"""joint_limit, resting, action_rate: how the robot moves, whatever it plays (RewardCfg).

    joint_limit  joints near the end of their range
    resting      a stick lying on the drums
    action_rate  change of the action
"""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg

TERMS = ["joint_limit", "resting", "action_rate"]
# Time the sticks rested on the drums [s], both added. Per joint of the action: whether it
# is beyond joint_limit_ratio of its range.
STATS = {"resting_time": "env", "joint_near_limit": "joint"}


def compute(cfg: RewardCfg, joint_pos: torch.Tensor, resting: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
            physics_dt: float, policy_dt: float, terms: dict, stats: dict):
    """joint_pos: (N, A) the joints of the action, -1 at the lower limit and +1 at the upper
    one. resting: (D, N, 2) bool, whether each stick rested on the drums at each physics step
    of the policy step. actions, last_actions: (N, A) of this policy step and the one before."""
    beyond = (joint_pos.abs() - cfg.joint_limit_ratio).clamp(min=0.0) / (1.0 - cfg.joint_limit_ratio)
    terms["joint_limit"] = cfg.joint_limit * policy_dt * beyond.square().sum(dim=1)
    resting_time = resting.sum(dim=(0, 2)) * physics_dt  # (N,)
    terms["resting"] = cfg.resting * resting_time
    terms["action_rate"] = cfg.action_rate * (actions - last_actions).square().sum(dim=1)
    stats["resting_time"] = resting_time
    stats["joint_near_limit"] = (beyond > 0).float()
