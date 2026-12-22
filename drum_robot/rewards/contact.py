"""stick_collision, bad_contact, resting: 스트로크가 아닌 접촉 (RewardCfg).

    stick_collision  두 스틱이 서로 stick_distance 이내
    bad_contact      스틱 몸통이 드럼에 닿거나, 팁이 연주하지 않는 영역에 닿음
    resting          드럼 위에 놓인 스틱
"""

import torch

from drum_robot.rewards.reward_cfg import RewardCfg

TERMS = ["stick_collision", "bad_contact", "resting"]
# 스틱이 서로 stick_distance 이내에 있던 시간과 서로 닿아 있던 시간 [s].
# 시작된 잘못된 접촉 수. 스틱이 드럼 위에 놓여 있던 시간 [s], 두 스틱 합.
STATS = {"stick_close_time": "env", "stick_touch_time": "env", "bad_contacts": "env", "resting_time": "env"}


def compute(cfg: RewardCfg, stick_near: torch.Tensor, bad_contact: torch.Tensor, resting: torch.Tensor, physics_dt: float,
            terms: dict, stats: dict):
    """stick_near: (N, 3) 정책 스텝의 물리 스텝에 대한 합: 근접도의 제곱
    clip((stick_distance - gap) / stick_distance, 0, 1)^2, 간격이 stick_distance 미만인
    스텝 수, 스틱이 닿아 있던 스텝 수 (DrumEnv._detect). bad_contact:
    (D, N, 2) 각 물리 스텝에서 시작된 스틱별 잘못된 접촉. resting: (D, N, 2) bool, 각 물리 스텝에서
    각 스틱이 드럼 위에 놓여 있었는지."""
    terms["stick_collision"] = cfg.stick_collision * physics_dt * stick_near[:, 0]
    count = bad_contact.sum(dim=(0, 2))
    terms["bad_contact"] = cfg.bad_contact * count
    stats["stick_close_time"] = stick_near[:, 1] * physics_dt
    stats["stick_touch_time"] = stick_near[:, 2] * physics_dt
    stats["bad_contacts"] = count
    resting_time = resting.sum(dim=(0, 2)) * physics_dt  # (N,)
    terms["resting"] = cfg.resting * resting_time
    stats["resting_time"] = resting_time
