"""energy: 관절의 기계적 일 (RewardCfg, state/joint_work.py)."""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg

TERMS = ["energy"]
# 행동의 관절별: 일 [J], 토크가 한계에 있던 물리 스텝 수.
# 팔별 (허리를 뺀 그 팔의 관절), 그 손의 phase 가중치(phase.py)로 나눈 일 [J]과 시간 [s],
# 두 팔 합. stroke = backswing + downstroke.
PHASES = ("idle", "approach", "stroke")
STATS = {"joint_work": "joint", "torque_limited": "joint"}
STATS.update({f"arm_{what}_{phase}": "env" for what in ("work", "time") for phase in PHASES})


def compute(cfg: RewardCfg, weights: dict, work: torch.Tensor, limited: torch.Tensor, hand_joints: torch.Tensor,
            policy_dt: float, terms: dict, stats: dict):
    """weights: phase.py의 가중치, 손별 (N, 2). work, limited: (N, A) 정책 스텝의 `JointWork`. hand_joints: (2, A) bool, 왼팔과
    오른팔의 관절. 일에는 이미 시간이 들어 있으므로 policy_dt를 곱하지 않는다."""
    terms["energy"] = cfg.energy * work.sum(dim=1)
    stats["joint_work"] = work
    stats["torque_limited"] = limited
    arm = work @ hand_joints.float().T  # (N, 2)
    share = {"idle": weights["idle"], "approach": weights["approach"], "stroke": weights["backswing"] + weights["downstroke"]}
    for phase in PHASES:
        mask = share[phase]
        stats[f"arm_work_{phase}"] = (arm * mask).sum(dim=1)
        stats[f"arm_time_{phase}"] = mask.sum(dim=1) * policy_dt
