"""waist, waist_motion: 허리 관절 (WaistCfg).

    waist         두 손이 모두 쉴 때 허리가 스네어 정면에서 벗어난 만큼. 가중치는
                  w = min(왼손 w_idle, 오른손 w_idle) (phase/schedule.py): 한 손이라도
                  approach나 stroke에 들어가면 줄어들고, 완전히 들어가면 0
    waist_motion  허리 속도의 제곱, 언제나

연주 중의 허리 각도는 정책이 정한다. 다른 관절처럼 가동 범위와 joint_limit만 있다.
"""

import math
from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check

TERMS = ["waist", "waist_motion"]
STATS = {
    # 정책 스텝에 대한 합: 스네어 정면에서 떨어진 정도 [rad] (가중치 w 곱), w, 허리 속도 [rad/s].
    "waist_error": "env", "waist_weight": "env", "waist_speed": "env",
}


@dataclass
class WaistCfg:
    """초당:
        waist         rest * w * min(1, max(0, |angle - snare angle| - angle_allow) / angle_scale)^2
        waist_motion  motion * (허리 관절 속도 [rad/s])^2
    angle_allow 안에서는 0, angle_allow + angle_scale부터는 전부. 바꾸는 것은 코드에서만."""
    rest: float = -2.0
    angle_allow: float = math.radians(3.0)  # [rad]
    angle_scale: float = math.radians(15.0)  # [rad]
    motion: float = -0.2

    def __post_init__(self):
        check(self, above_zero=("angle_scale",), at_least_zero=("angle_allow",))


def snare_angle(drum_names: list[str], drum_xy: torch.Tensor) -> float:
    """스네어를 정면으로 보는 허리 관절 각도 [rad].

    drum_xy: (M, 2) 위에서 본 드럼, 허리 축 기준, x는 로봇의 오른쪽, y는 앞쪽. 허리 관절은
    양의 각도에서 몸통을 왼쪽으로 돌린다 (tests/test_env.py).
    """
    x, y = drum_xy[drum_names.index("snare")].tolist()
    return -math.atan2(x, y)


class Waist:
    def __init__(self, cfg: WaistCfg, angle: float):
        """angle: 쉴 때의 목표 각도 [rad], `snare_angle`."""
        self.cfg, self.angle = cfg, angle

    def compute(self, w_idle: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor, policy_dt: float, terms: dict, stats: dict):
        """w_idle: (N, 2) 손별 idle 가중치 (Schedule.segments["idle"]). joint_pos, joint_vel:
        허리 관절의 (N,) [rad], [rad/s]."""
        cfg = self.cfg
        weight = w_idle.amin(dim=1)
        error = (joint_pos - self.angle).abs()
        excess = ((error - cfg.angle_allow) / cfg.angle_scale).clamp(0.0, 1.0)
        terms["waist"] = cfg.rest * policy_dt * weight * excess.square()
        terms["waist_motion"] = cfg.motion * policy_dt * joint_vel.square()
        stats["waist_error"] = weight * error
        stats["waist_weight"] = weight
        stats["waist_speed"] = joint_vel.abs()
