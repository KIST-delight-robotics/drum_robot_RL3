"""waist, waist_motion: 허리 관절 (WaistCfg).

    waist         두 손이 모두 쉴 때 허리가 스네어 정면에서 벗어난 만큼. 가중치는
                  w = min(왼손 w_idle, 오른손 w_idle) (phase/schedule.py): 한 손이라도
                  approach나 stroke에 들어가면 줄어들고, 완전히 들어가면 0
    waist_motion  허리 속도의 제곱, 같은 가중치 w: 쉴 때만. 연주 중에는 허리에만 붙는 비용이
                  없어, 허리와 팔을 똑같이 energy와 action_rate로만 따진다

    waist_face    다음에 칠 드럼을 허리가 정면으로 보라는 안내. 한 손만 치면 그 손의 다음 드럼,
                  두 손이 다 치고 있으면 (둘 다 face_pair 안에 칠 음이 있으면) 두 손의 다음
                  드럼의 가운데를 보는 각도에서 face_allow보다 벗어난 만큼, 계속 커진다.
                  타격 face_window 전부터 걸어 (approach는 0.8 s 전) 허리가 팔보다 먼저 움직이게
                  한다. 임시 안내: shaping이라 --shaping_decay로 0까지 줄일 수 있다

그 밖의 연주 중 허리 각도는 정책이 정한다. 다른 관절처럼 가동 범위와 joint_limit만 있다.
"""

import math
from dataclasses import dataclass

import torch

from drum_robot.rewards.common import check, smoothstep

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
    # waist_face의 세기 A (안내가 걸린 정도).
    "waist_face_weight": "env",
}
SPEED_BIN = 0.1  # [rad/s]
SPEED_BINS = 50  # 0 to 5 rad/s, and one more above


@dataclass
class WaistCfg:
    """초당:
        waist         rest * w * min(1, max(0, |angle - snare angle| - angle_allow) / angle_scale)^2
        waist_motion  motion * w * (허리 관절 속도 [rad/s])^2
        waist_face    face * A * (sqrt(1 + (e / face_scale)^2) - 1)
            tau: 두 손의 다음 히트 중 먼저 오는 것까지 [s], 히트가 없으면 0 (A = 0)
            A = S((face_window - tau) / face_blend)
            target: 그 히트의 드럼을 정면으로 보는 허리 각도. 두 손 다 face_pair 안에 히트가
                    있으면 두 드럼의 각도의 평균
            e = max(0, |허리 각도 - target| - face_allow)
    angle_allow 안에서는 0, angle_allow + angle_scale부터는 전부. face는 --reward waist.face=로 바꾼다."""
    rest: float = -2.0
    angle_allow: float = math.radians(3.0)  # [rad]
    angle_scale: float = math.radians(15.0)  # [rad]
    motion: float = -0.2
    face: float = 0.0  # 꺼짐; --reward waist.face=-2.0으로 켠다
    face_scale: float = math.radians(15.0)  # [rad]
    face_allow: float = math.radians(3.0)  # [rad] 이 안에서는 0
    face_window: float = 1.3  # [s] approach_time (0.8 s)보다 먼저
    face_blend: float = 0.1  # [s]
    face_pair: float = 2.5  # [s] 두 손 다 이 안에 칠 음이 있으면 두 손이 다 치는 것으로 봄 (60 BPM 2, 4박 스네어도)

    def __post_init__(self):
        check(self, above_zero=("angle_scale", "face_scale", "face_window", "face_blend", "face_pair"), at_least_zero=("angle_allow", "face_allow"))
        if self.face > 0:
            raise ValueError(f"WaistCfg.face = {self.face!r}: expected a value of at most 0")


def snare_angle(drum_names: list[str], drum_xy: torch.Tensor) -> float:
    """스네어를 정면으로 보는 허리 관절 각도 [rad].

    drum_xy: (M, 2) 위에서 본 드럼, 허리 축 기준, x는 로봇의 오른쪽, y는 앞쪽. 허리 관절은
    양의 각도에서 몸통을 왼쪽으로 돌린다 (tests/test_env.py).
    """
    return face_angles(drum_xy)[drum_names.index("snare")].item()


def face_angles(drum_xy: torch.Tensor) -> torch.Tensor:
    """(M,) 각 드럼을 정면으로 보는 허리 관절 각도 [rad]. drum_xy는 `snare_angle`과 같다."""
    return -torch.atan2(drum_xy[:, 0], drum_xy[:, 1])


class Waist:
    def __init__(self, cfg: WaistCfg, angle: float, drum_angles: torch.Tensor | None = None):
        """angle: 쉴 때의 목표 각도 [rad], `snare_angle`. drum_angles: (M,) `face_angles`, 드럼
        순서대로 (None: waist_face 없음)."""
        self.cfg, self.angle, self.drum_angles = cfg, angle, drum_angles

    def compute(self, w_idle: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor, policy_dt: float, terms: dict, stats: dict,
                hit: torch.Tensor | None = None, drum_ids: torch.Tensor | None = None, aim=None):
        """w_idle: (N, 2) 손별 idle 가중치 (Schedule.segments["idle"]). joint_pos, joint_vel:
        허리 관절의 (N,) [rad], [rad/s]. hit, drum_ids: (N, S, 2) 이번 정책 스텝의 올바른 히트와
        그 드럼 (지표만; None이면 세지 않음). aim: `rewards.common.find`, waist_face에만 (None: 0)."""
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
        if self.drum_angles is not None and aim is not None and cfg.face != 0:
            time = aim.time.where(aim.has_hit, math.inf)  # (N, 2)
            tau, first = time.min(dim=1)
            angles = self.drum_angles.to(joint_pos.device)[aim.drum.clamp(min=0)]  # (N, 2)
            both = (time <= cfg.face_pair).all(dim=1)
            target = torch.where(both, angles.mean(dim=1), angles.gather(1, first[:, None])[:, 0])
            strength = aim.has_hit.any(dim=1).float() * smoothstep((cfg.face_window - tau.clamp(max=1e6)) / cfg.face_blend)
            e = ((joint_pos - target).abs() - cfg.face_allow).clamp(min=0.0)
            growing = torch.sqrt(1.0 + (e / cfg.face_scale).square()) - 1.0
            terms["waist_face"] = cfg.face * policy_dt * strength * growing
            stats["waist_face_weight"] = strength
        stats["hit_waist"].zero_()
        stats["hit_waist_sq"].zero_()
        if hit is not None:
            num_envs, num_drums = hit.shape[0], stats["hit_waist"].shape[1] // 2
            index = (drum_ids.clamp(min=0) + num_drums * torch.arange(2, device=hit.device)).view(num_envs, -1)
            angle = (joint_pos - self.angle)[:, None] * hit.view(num_envs, -1).float()
            stats["hit_waist"].scatter_add_(1, index, angle)
            stats["hit_waist_sq"].scatter_add_(1, index, angle.square())
