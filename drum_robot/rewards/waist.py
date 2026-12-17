"""waist, waist_motion: 허리 관절이 모드의 각도에 있고, 조용할 것 (RewardCfg).

모드는 세 개이며 각각 고정 각도를 가진다. 손의 다음 미결 히트는 그 드럼의 모드를 요구한다.
두 손의 히트 중 이른 쪽이 정하고, 동시이면 더 큰 모드, 칠 것이 남지 않으면
모드 0.
"""

import math

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.score.common.waist_reach import PREFERRED_MODE, WAIST_REACH
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score.score import Score

TERMS = ["waist", "waist_motion"]
STATS = {
    # 정책 스텝에 대한 합: 허리 관절이 모드의 각도에서 얼마나 떨어졌는지 [rad],
    # 그 속도 [rad/s], 모드 변경 수.
    "waist_error": "env", "waist_speed": "env", "waist_switches": "env",
    # 모드별: 그 모드에 있던 정책 스텝과 그동안의 허리 오차 합 [rad]; 자기 드럼과 손이
    # 그 모드를 요구하는 타깃 중 응답했거나 놓친 것, 그리고 응답한 것.
    "mode_steps": "mode", "mode_error": "mode", "mode_targets": "mode", "mode_correct": "mode",
}
NUM_MODES = 3



def waist_modes(drum_names: list[str], drum_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """모드 0, 1, 2에 대한 허리 관절 각도, (3,) [rad]; 각 손이 각 드럼에 선호하는 모드,
    (2, M) long: 왼손, 오른손; 각 손이 각 드럼을 칠 수 있는 모드,
    (2, M, 3) bool (common/waist_reach.py).

    drum_xy: (M, 2) 위에서 본 드럼, 허리 축 기준, x는 로봇의 오른쪽, y는 앞쪽.
    모드 0은 스네어를 향하고, 모드 1은 플로어 탐까지의 중간, 모드 2는 오른쪽 크래시까지의
    중간을 향한다. 허리 관절은 양의 각도에서 몸통을 왼쪽으로 돌리므로
    (tests/test_env.py), 오른쪽 드럼은 음의 각도를 가진다.
    """
    to_right = {name: math.atan2(drum_xy[drum_names.index(name), 0].item(), drum_xy[drum_names.index(name), 1].item())
                for name in ("snare", "floor", "crash_r")}
    snare = to_right["snare"]
    angles = [snare, snare + 0.5 * (to_right["floor"] - snare), snare + 0.5 * (to_right["crash_r"] - snare)]
    if not angles[0] < angles[1] < angles[2]:
        raise ValueError(f"waist modes: the angles {angles} do not go from the snare to the right")
    table = torch.zeros(2, len(drum_names), dtype=torch.long, device=drum_xy.device)
    for (hand, drum), mode in PREFERRED_MODE.items():
        table[("left", "right").index(hand), drum_names.index(drum)] = mode
    reach = torch.zeros(2, len(drum_names), NUM_MODES, dtype=torch.bool, device=drum_xy.device)
    for h, hand in enumerate(("left", "right")):
        for drum, modes in WAIST_REACH[hand].items():
            reach[h, drum_names.index(drum), list(modes)] = True
    if not (reach.gather(2, table[..., None]).squeeze(2) | ~reach.any(dim=2)).all():  # 손은 나머지 드럼을 치지 않음
        raise ValueError("A preferred waist mode does not let that hand play that drum (common/waist_reach.py)")
    return -torch.tensor(angles, device=drum_xy.device), table, reach


class Waist:
    """모드 변경을 세기 위해 정책 스텝 사이에 모드를 유지한다."""

    def __init__(self, angles: torch.Tensor, mode_of_drum: torch.Tensor, num_envs: int, reach: torch.Tensor | None = None):
        """angles, mode_of_drum, reach: `waist_modes`; reach None = 모든 모드가 모든 손과
        드럼에 맞음."""
        self.angles, self.mode_of_drum = angles, mode_of_drum
        self.reach = torch.ones(*mode_of_drum.shape, NUM_MODES, dtype=torch.bool, device=angles.device) if reach is None else reach
        # 직전 정책 스텝의 모드 (-1: 아직 없음)와 그 모드의 허리 관절 각도.
        self.mode = torch.full((num_envs,), -1, dtype=torch.long, device=angles.device)
        self.goal = angles[0].repeat(num_envs)

    def reset(self, env_ids: torch.Tensor):
        """주어진 환경의 새 에피소드: 아직 모드가 없으므로 첫 모드는 변경이 아니다."""
        self.mode[env_ids] = -1
        self.goal[env_ids] = self.angles[0]

    def _asked(self, drum: torch.Tensor) -> torch.Tensor:
        """각 손의 드럼이 요구하는 모드; drum: 손별 (..., 2), 음수 아님."""
        return torch.stack([self.mode_of_drum[0][drum[..., 0]], self.mode_of_drum[1][drum[..., 1]]], dim=-1)

    def compute(self, cfg: RewardCfg, score: Score, m: HitMatcher, hit: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor,
                physics_dt: float, policy_dt: float, terms: dict, stats: dict):
        """hit: (N, S, 2) `hits.compute`. joint_pos, joint_vel: 허리 관절의 (N,) [rad], [rad/s]."""
        num_envs = joint_pos.shape[0]
        drum, time = score.next_drum[:, 0], score.time_to_hit[:, 0]  # (N, 2) 손별
        has_hit = drum >= 0
        earliest = torch.where(has_hit, time, torch.inf).min(dim=1, keepdim=True).values
        first = has_hit & (time <= earliest + 0.5 * physics_dt)
        preferred = (self._asked(drum.clamp(min=0)) * first).max(dim=1).values
        # 칠 히트가 남은 모든 손에 맞는 모드; 없으면: 이른 쪽 손에 맞는 모드.
        serves = torch.stack([self.reach[0][drum[:, 0].clamp(min=0)], self.reach[1][drum[:, 1].clamp(min=0)]], dim=1)  # (N, 2, 3)
        both = (serves | ~has_hit[..., None]).all(dim=1)  # (N, 3)
        both = torch.where(both.any(dim=1, keepdim=True), both, (serves | ~first[..., None]).all(dim=1))
        # 이른 히트의 선호 모드가 맞으면 그것; 아니면 맞는 동안 현재 모드 유지, 그것도 아니면
        # 맞는 모드 중 가장 가까운 것. 칠 것이 없으면: 모드 0. 선호 모드를 먼저 보는 것은, 모드
        # 0으로도 닿는 오른쪽 크래시와 라이드에서 허리가 스네어를 향한 채 팔을 뻗지 않게 하려는 것.
        modes = torch.arange(NUM_MODES, device=drum.device)
        now = self.mode.clamp(min=0)
        keep = (self.mode >= 0) & both.gather(1, now[:, None]).squeeze(1)
        nearest = torch.where(both, (modes - now[:, None]).abs(), NUM_MODES).argmin(dim=1)
        mode = torch.where(both.gather(1, preferred[:, None]).squeeze(1), preferred, torch.where(keep, now, nearest))
        mode = torch.where(has_hit.any(dim=1), mode, 0)
        switched = (mode != self.mode) & (self.mode >= 0)
        self.mode = mode
        self.goal = self.angles[mode]
        error = (joint_pos - self.goal).abs()
        excess = ((error - cfg.waist_angle_allow) / cfg.waist_angle_scale).clamp(0.0, 1.0)
        terms["waist"] = cfg.waist * policy_dt * excess.square()
        terms["waist_motion"] = cfg.waist_motion * policy_dt * joint_vel.square()

        stats["waist_error"] = error
        stats["waist_speed"] = joint_vel.abs()
        stats["waist_switches"] = switched.float()
        in_mode = torch.nn.functional.one_hot(mode, NUM_MODES).float()
        stats["mode_steps"] = in_mode
        stats["mode_error"] = in_mode * error[:, None]
        own = self._asked(score.drum_ids.clamp(min=0)).view(num_envs, -1)  # 각 타깃의 모드
        stats["mode_correct"] = torch.zeros_like(stats["mode_correct"]).scatter_add_(1, own, hit.view(num_envs, -1).float())
        stats["mode_targets"] = torch.zeros_like(stats["mode_targets"]).scatter_add_(
            1, own, (hit | m.missed_now).view(num_envs, -1).float())
