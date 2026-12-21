"""joint_limit, resting, action_rate: 무엇을 치든 로봇이 움직이는 방식 (RewardCfg).

    joint_limit  가동 범위 끝 근처의 관절, 쉬는 팔은 (1 + joint_limit_idle * w_idle)배
    resting      드럼 위에 놓인 스틱
    action_rate  관절별 행동 변화: 쉬는 팔(w_idle 1)에는 action_rate_waiting, 움직이는 팔
                 (approach부터, w_idle 0)에는 action_rate, 그 사이는 w_idle로 섞음. w_idle은
                 유효 idle 가중치 (phase/schedule.py: effective_idle): 다른 손이 치는 동안 쉬는
                 팔은 덜 묶임
"""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg

TERMS = ["joint_limit", "resting", "action_rate"]
# 스틱이 드럼 위에 놓여 있던 시간 [s], 두 스틱 합. 행동의 관절별: 가동 범위의
# joint_limit_ratio를 넘었는지.
STATS = {"resting_time": "env", "joint_near_limit": "joint"}


def compute(cfg: RewardCfg, w_idle: torch.Tensor, hand_joints: torch.Tensor, joint_pos: torch.Tensor, resting: torch.Tensor,
            actions: torch.Tensor, last_actions: torch.Tensor, physics_dt: float, policy_dt: float, terms: dict, stats: dict):
    """joint_pos: (N, A) 행동의 관절, 하한에서 -1, 상한에서 +1. resting: (D, N, 2) bool,
    정책 스텝의 각 물리 스텝에서 각 스틱이 드럼 위에 놓여 있었는지.
    actions, last_actions: (N, A) 이번 정책 스텝과 직전 정책 스텝의 행동.
    w_idle: (N, 2) 손별 유효 idle 가중치 (Schedule.segments["idle_effective"]). hand_joints: (2, A) bool, 왼팔과 오른팔의
    관절; 나머지 관절 (허리)은 덜 쉬는 팔을 따른다."""
    hands = hand_joints.float()
    idle = w_idle @ hands + w_idle.amin(dim=1, keepdim=True) * (hands.sum(dim=0) == 0)  # (N, A)
    beyond = (joint_pos.abs() - cfg.joint_limit_ratio).clamp(min=0.0) / (1.0 - cfg.joint_limit_ratio)
    terms["joint_limit"] = cfg.joint_limit * policy_dt * ((1.0 + cfg.joint_limit_idle * idle) * beyond.square()).sum(dim=1)
    resting_time = resting.sum(dim=(0, 2)) * physics_dt  # (N,)
    terms["resting"] = cfg.resting * resting_time
    weight = cfg.action_rate + (cfg.action_rate_waiting - cfg.action_rate) * idle
    terms["action_rate"] = (weight * (actions - last_actions).square()).sum(dim=1)
    stats["resting_time"] = resting_time
    stats["joint_near_limit"] = (beyond > 0).float()
