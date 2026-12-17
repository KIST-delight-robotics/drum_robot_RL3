"""각 스트로크가 히트 전 마지막 SWING_WINDOW_S 동안 어떻게 만들어졌나: 평가 전용,
보상 없음. 손의 올바른 히트마다, 그 타깃이 손의 다음 타깃이고 SWING_WINDOW_S 이내였던
정책 스텝들에서:

    드럼 표면 위 팁 중심의 최고 높이 (표면 법선 방향), 그리고 히트 얼마 전이었는지
    표면에 대한 스틱의 최대 각도 (위쪽 양수: 팁이 손목 관절보다 위), 그리고 그 시점
    드럼 법선 방향과 표면 방향의 팁 평균 속도

히트 속도 중 손목이 만든 몫은 stroke_rotation_ratio (stroke.py).
정책 스텝마다 한 번 샘플링 (10 ms).
"""

import torch

from drum_robot.tasks.score.score import Score

TERMS = []
SWING_WINDOW_S = 0.3
# 윈도우가 있었던 올바른 히트에 대한 합: 그 수, 최고 높이 [m]와 그 시점의 히트 전
# 시간 [s], 최대 각도 [rad]와 그 시간, 평균 속도 [m/s].
STATS = {"swing_hits": "env", "swing_height": "env", "swing_height_time": "env", "swing_angle": "env",
         "swing_angle_time": "env", "swing_normal_speed": "env", "swing_tangent_speed": "env"}
_NONE = -1e9


class StrokeShape:
    def __init__(self, num_envs: int, device):
        shape = (num_envs, 2)
        self.height = torch.full(shape, _NONE, device=device)  # 지금까지의 최고값, 손별
        self.height_time = torch.zeros(shape, device=device)
        self.angle = torch.full(shape, _NONE, device=device)
        self.angle_time = torch.zeros(shape, device=device)
        self.normal_speed = torch.zeros(shape, device=device)  # 윈도우에 대한 합
        self.tangent_speed = torch.zeros(shape, device=device)
        self.steps = torch.zeros(shape, device=device)
        self.last_time = torch.full(shape, float("inf"), device=device)  # 직전 스텝에서 손의 다음 히트까지 시간

    def _clear(self, mask: torch.Tensor):
        for value, empty in ((self.height, _NONE), (self.angle, _NONE), (self.height_time, 0.0), (self.angle_time, 0.0),
                             (self.normal_speed, 0.0), (self.tangent_speed, 0.0), (self.steps, 0.0)):
            value.masked_fill_(mask, empty)

    def reset(self, env_ids: torch.Tensor):
        mask = torch.zeros_like(self.steps, dtype=torch.bool)
        mask[env_ids] = True
        self._clear(mask)
        self.last_time[env_ids] = float("inf")

    def compute(self, score: Score, hit: torch.Tensor, tip_pos: torch.Tensor, tip_vel: torch.Tensor, wrist_pos: torch.Tensor,
                drum_pos: torch.Tensor, drum_normal: torch.Tensor, stats: dict):
        """hit: (N, S, 2) 이번 정책 스텝의 타깃별 올바른 히트, `hits.compute`. tip_pos,
        tip_vel, wrist_pos: (N, 2, 3) 현재. drum_pos: (N, M, 3), drum_normal: (M, 3)."""
        # 손의 올바른 히트: 그 윈도우에 담긴 것. 그 뒤 윈도우는 손의 다음 타깃을 위해 새로
        # 시작한다; 히트 없이 타깃이 바뀐 때도 (놓쳤거나, 아무도 응답하지 않음) 마찬가지.
        struck = hit.any(dim=1) & (self.steps > 0)  # (N, 2)
        stats["swing_hits"] = struck.sum(dim=1).float()
        for name, value in (("swing_height", self.height), ("swing_height_time", self.height_time), ("swing_angle", self.angle),
                            ("swing_angle_time", self.angle_time)):
            stats[name] = (value * struck).sum(dim=1)
        steps = self.steps.clamp(min=1.0)
        stats["swing_normal_speed"] = (self.normal_speed / steps * struck).sum(dim=1)
        stats["swing_tangent_speed"] = (self.tangent_speed / steps * struck).sum(dim=1)
        time = score.time_to_hit[:, 0]  # (N, 2)
        drum = score.next_drum[:, 0]
        self._clear(hit.any(dim=1) | (time > self.last_time + 1e-6) | (drum < 0))
        self.last_time.copy_(torch.where(drum >= 0, time, float("inf")))

        inside = (drum >= 0) & (time >= 0.0) & (time <= SWING_WINDOW_S + 1e-6)
        drum = drum.clamp(min=0)
        normal = drum_normal[drum]  # (N, 2, 3)
        height = ((tip_pos - drum_pos.gather(1, drum[..., None].expand(-1, -1, 3))) * normal).sum(dim=-1)
        stick = tip_pos - wrist_pos
        angle = torch.asin(((stick * normal).sum(dim=-1) / stick.norm(dim=-1).clamp(min=1e-6)).clamp(-1.0, 1.0))
        normal_speed = (tip_vel * normal).sum(dim=-1)
        tangent_speed = (tip_vel.square().sum(dim=-1) - normal_speed.square()).clamp(min=0.0).sqrt()
        higher, steeper = inside & (height > self.height), inside & (angle > self.angle)
        self.height.copy_(torch.where(higher, height, self.height))
        self.height_time.copy_(torch.where(higher, time, self.height_time))
        self.angle.copy_(torch.where(steeper, angle, self.angle))
        self.angle_time.copy_(torch.where(steeper, time, self.angle_time))
        self.normal_speed += normal_speed.abs() * inside
        self.tangent_speed += tangent_speed * inside
        self.steps += inside
