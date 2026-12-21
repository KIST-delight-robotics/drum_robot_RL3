"""waist, waist_motion: 허리 관절 (WaistCfg).

    waist         두 손이 모두 쉴 때 허리가 스네어 정면에서 벗어난 만큼. 가중치는
                  w = min(왼손 w_idle, 오른손 w_idle) (phase/schedule.py): 한 손이라도
                  approach나 stroke에 들어가면 줄어들고, 완전히 들어가면 0
    waist_motion  허리 속도의 제곱, 같은 가중치 w: 쉴 때만. 연주 중에는 허리에만 붙는 비용이
                  없어, 허리와 팔을 똑같이 energy와 action_rate로만 따진다

    waist_face    아직 못 배운 손-드럼 (FACE_ALLOW)으로 approach할 때만, 허리가 그 드럼 쪽으로
                  덜 돈 만큼. 임시 안내: 배우고 나면 face를 0으로 줄인다

그 밖의 연주 중 허리 각도는 정책이 정한다. 다른 관절처럼 가동 범위와 joint_limit만 있다.
"""

import math
from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check

TERMS = ["waist", "waist_motion", "waist_face"]
STATS = {
    # 정책 스텝에 대한 합: 스네어 정면에서 떨어진 정도 [rad] (가중치 w 곱), w, 허리 속도 [rad/s].
    "waist_error": "env", "waist_weight": "env", "waist_speed": "env",
    # 허리 속도의 제곱 [rad^2/s^2], 연주 중 (1 - w를 곱함)과 그 가중치의 합.
    "waist_speed_sq": "env", "waist_play_speed_sq": "env", "waist_play_weight": "env",
    # 허리 속도 |v|의 히스토그램, 칸 SPEED_BIN [rad/s], 마지막 칸은 그 위 전부: 쉴 때 (w)와 연주 중 (1 - w).
    "waist_rest_hist": "waist_bin", "waist_play_hist": "waist_bin",
    # 올바른 히트마다, 손과 드럼별 (hits.py의 hand_drum): 스네어 정면에서 본 허리 각도 [rad]와 그 제곱.
    "hit_waist": "hand_drum", "hit_waist_sq": "hand_drum",
    # waist_face의 가중치 g p m의 합 (안내가 걸린 정도).
    "waist_face_weight": "env",
}
# waist_face의 손-드럼: (손 L/R, 드럼, 허용하는 가장 왼쪽 허리 각도 [deg], 허리 관절 그대로:
# 스네어 정면이 +19.1). 배운 것은 여기서 뺀다.
FACE_ALLOW = (("L", "ride", -25.0), ("L", "crash_r", -35.0))
SPEED_BIN = 0.1  # [rad/s]
SPEED_BINS = 50  # 0 to 5 rad/s, and one more above


@dataclass
class WaistCfg:
    """초당:
        waist         rest * w * min(1, max(0, |angle - snare angle| - angle_allow) / angle_scale)^2
        waist_motion  motion * w * (허리 관절 속도 [rad/s])^2
        waist_face    face * sum_h g_h p_h m_h e_h^2 / (face_scale^2 + e_h^2)
            e_h = max(0, 허리 각도 - 허용 각도): 손 h의 다음 히트가 FACE_ALLOW의 손-드럼이면
                  (g_h = 1) 허리가 그 허용 각도보다 왼쪽(+)으로 남은 만큼
            p_h = w_approach,h * clamp(1 - face_ramp * tau_h / face_time, 1 - face_ramp, 1)
            m_h = 1 - face_ease * clamp(다른 손의 w_backswing + w_downstroke, 0, 1)
    angle_allow 안에서는 0, angle_allow + angle_scale부터는 전부. face는 --reward waist.face=로 바꾼다."""
    rest: float = -2.0
    angle_allow: float = math.radians(3.0)  # [rad]
    angle_scale: float = math.radians(15.0)  # [rad]
    motion: float = -0.2
    face: float = 0.0  # 꺼짐; 못 배운 손-드럼이 생기면 --reward waist.face=-2.0으로 켠다
    face_scale: float = math.radians(15.0)  # [rad]
    face_time: float = 0.8  # [s]
    face_ramp: float = 0.5
    face_ease: float = 0.7

    def __post_init__(self):
        check(self, above_zero=("angle_scale", "face_scale", "face_time"), at_least_zero=("angle_allow",))
        if self.face > 0 or not 0 <= self.face_ramp <= 1 or not 0 <= self.face_ease <= 1:
            raise ValueError("WaistCfg: needs face <= 0 and face_ramp, face_ease in [0, 1]")


def snare_angle(drum_names: list[str], drum_xy: torch.Tensor) -> float:
    """스네어를 정면으로 보는 허리 관절 각도 [rad].

    drum_xy: (M, 2) 위에서 본 드럼, 허리 축 기준, x는 로봇의 오른쪽, y는 앞쪽. 허리 관절은
    양의 각도에서 몸통을 왼쪽으로 돌린다 (tests/test_env.py).
    """
    x, y = drum_xy[drum_names.index("snare")].tolist()
    return -math.atan2(x, y)


class Waist:
    def __init__(self, cfg: WaistCfg, angle: float, drum_names: list[str] | None = None, device="cpu"):
        """angle: 쉴 때의 목표 각도 [rad], `snare_angle`. drum_names: 드럼 순서, FACE_ALLOW를
        찾는 데 (None: waist_face 없음)."""
        self.cfg, self.angle = cfg, angle
        # (2, M) 손과 드럼별 허용 각도 [rad], 안내 없는 곳은 inf.
        self.allow = None
        if drum_names is not None:
            self.allow = torch.full((2, len(drum_names)), math.inf, device=device)
            for hand, drum, degrees in FACE_ALLOW:
                if drum in drum_names:
                    self.allow["LR".index(hand), drum_names.index(drum)] = math.radians(degrees)

    def compute(self, w_idle: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor, policy_dt: float, terms: dict, stats: dict,
                hit: torch.Tensor | None = None, drum_ids: torch.Tensor | None = None, aim=None, phases: dict | None = None):
        """w_idle: (N, 2) 손별 idle 가중치 (Schedule.segments["idle"]). joint_pos, joint_vel:
        허리 관절의 (N,) [rad], [rad/s]. hit, drum_ids: (N, S, 2) 이번 정책 스텝의 올바른 히트와
        그 드럼 (지표만; None이면 세지 않음). aim: `rewards.common.find`, phases: Schedule.weights
        (approach, backswing, downstroke); 둘 다 waist_face에만 (None: 0)."""
        cfg = self.cfg
        weight = w_idle.amin(dim=1)
        error = (joint_pos - self.angle).abs()
        excess = ((error - cfg.angle_allow) / cfg.angle_scale).clamp(0.0, 1.0)
        terms["waist"] = cfg.rest * policy_dt * weight * excess.square()
        terms["waist_motion"] = cfg.motion * policy_dt * weight * joint_vel.square()
        stats["waist_error"] = weight * error
        stats["waist_weight"] = weight
        stats["waist_speed"] = joint_vel.abs()
        play = 1.0 - weight
        stats["waist_speed_sq"] = joint_vel.square()
        stats["waist_play_speed_sq"] = play * joint_vel.square()
        stats["waist_play_weight"] = play
        bucket = (joint_vel.abs() / SPEED_BIN).long().clamp(max=SPEED_BINS)[:, None]
        stats["waist_rest_hist"] = torch.zeros_like(stats["waist_rest_hist"]).scatter_(1, bucket, weight[:, None])
        stats["waist_play_hist"] = torch.zeros_like(stats["waist_play_hist"]).scatter_(1, bucket, play[:, None])
        stats["waist_face_weight"] = torch.zeros_like(weight)
        terms["waist_face"] = torch.zeros_like(weight)
        if self.allow is not None and aim is not None:
            allow = self.allow.gather(1, aim.drum.T).T  # (N, 2)
            guided = aim.has_hit & torch.isfinite(allow)
            e = (joint_pos[:, None] - allow.where(guided, joint_pos[:, None])).clamp(min=0.0)
            p = phases["approach"] * (1.0 - cfg.face_ramp * aim.time / cfg.face_time).clamp(1.0 - cfg.face_ramp, 1.0)
            other = (phases["backswing"] + phases["downstroke"]).clamp(0.0, 1.0).flip(1)
            g = guided.float() * p * (1.0 - cfg.face_ease * other)
            q = e.square() / (cfg.face_scale ** 2 + e.square())
            terms["waist_face"] = cfg.face * policy_dt * (g * q).sum(dim=1)
            stats["waist_face_weight"] = g.sum(dim=1)
        stats["hit_waist"].zero_()
        stats["hit_waist_sq"].zero_()
        if hit is not None:
            num_envs, num_drums = hit.shape[0], stats["hit_waist"].shape[1] // 2
            index = (drum_ids.clamp(min=0) + num_drums * torch.arange(2, device=hit.device)).view(num_envs, -1)
            angle = (joint_pos - self.angle)[:, None] * hit.view(num_envs, -1).float()
            stats["hit_waist"].scatter_add_(1, index, angle)
            stats["hit_waist_sq"].scatter_add_(1, index, angle.square())
