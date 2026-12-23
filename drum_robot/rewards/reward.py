"""한 정책 스텝의 보상: 항들은 각자 자기 모듈에 있다.

    total = task + shaping_scale * shaping

  task      로봇이 해야 할 일, 학습 끝까지 유지
            연주:   hit (타이밍과 속도 포함), wrong, missed
            배경:   energy, action_rate, joint_limit, arm_comfort (background)
            노력:   waist_motion
            안전:   resting, stick_collision, bad_contact
  shaping   그것을 배우도록 돕는 것, 나중에 `shaping_scale`로 걷어낸다 (처음 1, 끝에 0)
            r_phase (phase), waist, stroke_quality
  만들지 않음: self_collision (task).

    hits           hit, wrong, missed       타격 매처가 찾은 것
    stroke         stroke_quality           손목과 팔꿈치가 함께 만든 올바른 타격
    phase          r_phase                  손별 phase (idle, approach, backswing, downstroke,
                                            strike)를 시간 가중치로 합친 것 (phase/schedule.py)
    waist          waist, waist_motion      두 손이 쉴 때 허리가 스네어 정면에 있고, 조용할 것
    background     energy, action_rate, joint_limit, arm_comfort   매 스텝 걸리는 작은 비용, 각자 설정을 가짐
    contact        stick_collision, bad_contact, resting
    stroke_shape   -                        각 스트로크를 어떻게 했는지, 평가용
    waist_lead     -                        타격으로 가는 길에 허리가 팔보다 먼저 도는지, 평가용

`compute`는 정책 스텝마다 한 번, 물리 스텝과 `Score.future` 뒤, 그리고 어떤 리셋보다도
전에 호출한다: 악보, `future`가 고른 다음 타격, 매처의 상태를 읽는데, 리셋이 이것들을
바꾸기 때문이다. 새 에피소드를 시작하는 환경에 대해서는 `reset`을 호출한다.

`terms`는 가중치를 곱한, 셰이핑 스케일은 빼고 계산한 보상의 각 부분을; `stats`는 평가를 위해
세는 것을 담는다; 둘 다 환경마다, 마지막 정책 스텝 것만. 가중치와 각 항이 요구하는 것은
RewardCfg에 있다.
"""

import torch

from drum_robot.rewards import common, contact, hits, stroke, stroke_shape, waist, waist_lead
from drum_robot.rewards import background, phase
from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score import Score

MODULES = [hits, stroke, phase, waist, background, contact, stroke_shape, waist_lead]
# 항들, 보고되는 순서대로.
TERMS = ["hit", "stroke_quality", "wrong", "missed", "r_phase", "waist", "waist_motion", "waist_face", "joint_limit", "arm_comfort", "resting", "action_rate", "energy",
         "stick_collision", "bad_contact"]
TASK = ["hit", "wrong", "missed", "energy", "action_rate", "arm_comfort", "waist_motion", "joint_limit", "resting", "stick_collision", "bad_contact"]
SHAPING = ["r_phase", "waist", "stroke_quality", "waist_face"]
assert sorted(TERMS) == sorted(name for module in MODULES for name in module.TERMS) == sorted(TASK + SHAPING)


class Reward:
    def __init__(self, cfg: RewardCfg, score: Score, matcher: HitMatcher, drum_pos: torch.Tensor,
                 drum_normal: torch.Tensor, drum_radius: torch.Tensor, waist_angle: float,
                 hand_joints: torch.Tensor, snare: int, waist_pos: torch.Tensor, physics_dt: float, policy_dt: float,
                 cymbal_side: torch.Tensor | None = None, drum_names: list[str] | None = None,
                 joint_names: list[str] | None = None, joint_limits: torch.Tensor | None = None):
        """drum_pos: (N, M, 3) 월드 좌표계에서 각 연주 표면의 중심.
        drum_normal: (M, 3). drum_radius: (M,) 연주 표면의 반지름 [m].
        waist_angle: 두 손이 쉴 때 허리의 목표 각도 [rad], `waist.snare_angle`. hand_joints: (2, A) bool, 행동의 어느 관절이
        왼팔과 오른팔에 속하는지. snare: 드럼들 중 스네어의 인덱스.
        waist_pos: (N, 3) 월드 좌표계에서의 허리 관절. cymbal_side:
        (M, 3) 심벌이면 그 평면 안에서 축으로부터 타격하는 에지로 향하는 단위 벡터,
        패드면 0 (None: 모두 패드). drum_names: 드럼 순서, 주어지면 waist_face가 켜질 수 있다
        (None: waist_face 없음). joint_names, joint_limits: (A, 2) [rad] 행동의 관절과 그 한계,
        arm_comfort에 (None: arm_comfort 없음)."""
        self.cfg, self.score, self.matcher = cfg, score, matcher
        self.drum_pos, self.drum_normal, self.drum_radius = drum_pos, drum_normal, drum_radius
        self.cymbal_side = torch.zeros_like(drum_normal) if cymbal_side is None else cymbal_side
        self.toward = common.toward_waist(drum_pos, drum_normal, waist_pos, self.cymbal_side)  # (N, M, 3)
        self.physics_dt, self.policy_dt, self.hand_joints = physics_dt, policy_dt, hand_joints
        num_joints = hand_joints.shape[1]
        self.snare, self.snare_radius = snare, drum_radius[snare].item()
        num_envs, device = drum_pos.shape[0], drum_pos.device
        drum_angles = None
        if drum_names is not None:
            # 허리 축 기준 위에서 본 드럼 (env 0). 로봇이 돌아가 있지 않아야 snare_angle과 맞는다.
            drum_angles = waist.face_angles((drum_pos[0] - waist_pos[0])[:, :2])
            if abs(drum_angles[snare].item() - waist_angle) > 1e-3:
                raise ValueError(f"Reward: drum angles from the world frame ({drum_angles[snare].item():.4f} rad for the snare) "
                                 f"do not match waist_angle {waist_angle:.4f}")
        self.waist = waist.Waist(cfg.waist, waist_angle, drum_angles)
        self.stroke_shape = stroke_shape.StrokeShape(num_envs, device)
        self.waist_lead = waist_lead.WaistLead(num_envs, drum_pos.shape[1], device)
        self.phase = phase.Schedule(cfg.phase, cfg.min_speed, cfg.max_speed, num_envs, device)
        self.background = background.Background(cfg.background, hand_joints, joint_names, joint_limits)
        self.phase.place(drum_pos[:, snare], self.snare_radius, drum_normal[snare], waist_pos)
        self.total = torch.zeros(num_envs, device=device)
        self.task = torch.zeros(num_envs, device=device)  # TASK 항들의 합
        self.shaping = torch.zeros(num_envs, device=device)  # SHAPING 항들의 합, 스케일 적용 전
        self.shaping_scale = 1.0  # 바깥에서 설정 (RslRlEnv.set_shaping_decay)
        self.terms = {name: torch.zeros(num_envs, device=device) for name in TERMS}
        # 각 모듈이 세는 것: 환경마다, 또는 환경과 드럼, 행동의 관절마다.
        shape = {"env": (num_envs,), "drum": (num_envs, drum_pos.shape[1]), "joint": (num_envs, num_joints),
                 "bin": (num_envs, len(cfg.phase.metric_bins) + 1), "hand_drum": (num_envs, 2 * drum_pos.shape[1]),
                 "waist_bin": (num_envs, waist.SPEED_BINS + 1)}
        self.stats = {name: torch.zeros(shape[kind], device=device) for module in MODULES for name, kind in module.STATS.items()}

    def reset(self, env_ids: torch.Tensor):
        """주어진 환경들에 새 에피소드."""
        self.stroke_shape.reset(env_ids)
        self.waist_lead.reset(env_ids)
        self.phase.reset(env_ids)

    def compute(self, tip_pos: torch.Tensor, waist_joint_pos: torch.Tensor, waist_joint_vel: torch.Tensor,
                joint_pos: torch.Tensor, resting: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
                work: torch.Tensor, torque_limited: torch.Tensor, stick_near: torch.Tensor, bad_contact: torch.Tensor,
                tip_vel: torch.Tensor, wrist_pos: torch.Tensor, steps: dict | None = None) -> torch.Tensor:
        """방금 끝난 정책 스텝의 보상, (N,).

        tip_pos: (N, 2, 3) 월드 좌표계에서의 팁 중심, 현재. waist_joint_pos,
        waist_joint_vel: (N,) 허리 관절의 [rad], [rad/s], 현재. joint_pos: (N, A) 행동의
        관절들, 하한에서 -1, 상한에서 +1. resting:
        (D, N, 2) bool, 정책 스텝의 각 물리 스텝에서 각 스틱이 드럼 위에 얹혀 있었는지.
        actions, last_actions: (N, A) 이번 정책 스텝의 행동과 그 이전 스텝의
        행동. work, torque_limited: (N, A) 정책 스텝의 `JointWork`.
        stick_near: (N, 3), bad_contact: (D, N, 2), `contact.compute`에서와 같음. tip_vel,
        wrist_pos: (N, 2, 3) 팁의 속도와 손목 관절의 위치, 현재.
        steps: 정책 스텝의 각 물리 스텝, "tip_pos", "tip_vel" (D, N, 2, 3)와 "tip_onset" (D, N, 2) (phase/schedule.py).
        None이면 스텝 내내 팁이 지금의 tip_pos, tip_vel이고 접촉은 없다고 본다 (테스트).
        """
        cfg, score, m, terms, stats = self.cfg, self.score, self.matcher, self.terms, self.stats
        if steps is None:
            D = resting.shape[0]
            steps = {"tip_pos": tip_pos.expand(D, *tip_pos.shape), "tip_vel": tip_vel.expand(D, *tip_vel.shape),
                     "tip_onset": torch.zeros(D, *tip_pos.shape[:2], dtype=torch.bool, device=tip_pos.device)}
        hit, target_speed, q_speed = hits.compute(cfg, score, m, self.physics_dt, terms, stats)
        stroke.compute(cfg, m, hit, target_speed, q_speed, terms, stats)
        if cfg.hits_only:
            return self._sum(terms)
        aimed = common.find(score, tip_pos, self.drum_pos, self.drum_normal, self.drum_radius, self.cymbal_side, self.toward)
        self.phase.compute(aimed, score, hit, m.hit_speed, tip_pos, tip_vel, steps,
                           self.drum_pos, self.drum_normal, self.drum_radius, self.physics_dt, self.policy_dt, terms, stats)
        segments = self.phase.segments
        self.waist.compute(segments["idle"], waist_joint_pos, waist_joint_vel, self.policy_dt, terms, stats, hit, score.drum_ids,
                           aimed)
        self.background.compute(segments["idle_effective"], segments, joint_pos, actions, last_actions, work, torque_limited,
                                self.policy_dt, terms, stats)
        contact.compute(cfg, stick_near, bad_contact, resting, self.physics_dt, terms, stats)
        self.stroke_shape.compute(score, hit, tip_pos, tip_vel, wrist_pos, self.drum_pos, self.drum_normal, stats)
        self.waist_lead.compute(aimed, hit, waist_joint_pos, stats)
        return self._sum(terms)

    def _sum(self, terms: dict) -> torch.Tensor:
        self.task.zero_()
        self.shaping.zero_()
        for name in TASK:
            self.task += terms[name]
        for name in SHAPING:
            self.shaping += terms[name]
        torch.add(self.task, self.shaping, alpha=self.shaping_scale, out=self.total)
        return self.total
