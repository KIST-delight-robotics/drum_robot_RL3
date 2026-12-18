"""보상 설정. 보상과 그 테스트가 시뮬레이터 없이 돌도록 평범한 dataclass로 둔다.
첫 학습을 위한 첫 설정이며, 튜닝된 값이 아니다."""

import math
from dataclasses import dataclass, field, is_dataclass

from drum_robot.rewards.shaping.phase import PhaseCfg


@dataclass
class RewardCfg:
    # 악보의 세기(intensity)가 뜻하는 것: 타격 직전 팁이 표면을 향하는 속도. 세기 0에서
    # min_speed, 1에서 max_speed, 그 사이는 선형 [m/s].
    # min_speed는 타격으로 인정되는 가장 낮은 속도다 (HitMatcherCfg.min_hit_speed).
    # max_speed는 정한 목표이며, 측정한 한계가 아니다. 지금 제어(DC 모터 모델)에서 왼손 스네어를
    # 고정 목표각으로 내려칠 때, 팔꿈치 + 손목은 높이 19 ~ 50 cm에서 7.3 ~ 8.5 m/s, 어깨까지
    # 쓰면 10 cm에서 7.9 m/s였다 (docs/measurements/2026-12-17_control_dc_lead). 5 m/s는 그
    # 안이다.
    min_speed: float = 0.5
    max_speed: float = 5.0

    # 올바른 타격은  hit + timing * Qt + speed * Qv,  최대 2.0을 얻는다:
    #   Qt = exp(-0.5 * (timing error / timing_sigma_s)^2)
    #   Qv = 1 / (1 + (speed error / speed_scale)^2)   꼬리가 길다: 목표 속도에서 먼 타격도
    #        가까워지면 여전히 이득을 본다
    hit: float = 1.0
    timing: float = 0.5
    timing_sigma_s: float = 0.02
    speed: float = 0.5
    speed_scale: float = 0.5  # [m/s]

    # 이벤트당. 튀도록 놔둔 스틱은 다시 치고, 이는 잘못된 타격이다: 스틱을 들어 올리는 법을
    # 배우지 못한 정책은 올바른 타격 하나당 한두 개를 얻는다. 거듭 치는 것과 아예 치지 않는
    # 것을 막는 값이다. 두 번 튀면 1.0~2.0의 올바른 타격이 1.0을 잃는다: wrong_hits를
    # correct_hits와 비교해 지켜볼 것.
    wrong: float = -0.50
    missed: float = -2.0

    # Weights of the phases of r_phase (rewards/shaping/phase/phase.py), both hands together.
    # Where and when each asks is in `phase` (PhaseCfg), changed in the code only.
    r_idle: float = 1.0      # per second, over the snare with nothing to play soon
    r_approach: float = 2.0  # per metre the tip comes closer to the sphere over its next drum
    r_strike: float = 2.0    # per second, heading for the valid contact region of the next hit
    # Per hit on a pad, not halved per hand; together at most 0.3 a hit.
    r_backswing: float = 0.15   # for the highest point reaching the intensity's height range, as progress
    r_downstroke: float = 0.3   # per hit on a pad, for the downward speed reaching the target, as progress
    phase: PhaseCfg = field(default_factory=PhaseCfg)

    # 스틱이 드럼 위에 얹혀 있는 초당 (팁이나 몸체가 타격 감지기의 REST_TIME보다 오래
    # 닿아 있음), 스틱마다 따로 센다.
    resting: float = -1.0
    # 직전 정책 스텝 대비 행동 변화의 제곱에 곱하며, 관절마다 (posture.py):
    #   action_rate + (action_rate_waiting - action_rate) * w_idle
    # w_idle은 그 팔 손의 idle 가중치 (phase.py): 쉬는 손은 가만히, approach부터는 약하게.
    # 허리는 덜 쉬는 팔을 따른다. -0.01은 추정.
    action_rate: float = -0.002
    action_rate_waiting: float = -0.01
    # 행동 관절의 기계적 일 1 J당, |torque * joint velocity|를 물리 스텝에 걸쳐 합한 것
    # (state/joint_work.py: 토크는 추정치이고, 움직임의 일이지 모터가 끌어 쓰는 전력이 아니다).
    # 학습된 정책은 약 64 W, 타격당 35 J를 썼고, 대부분이 0.3 s 안에 타격이 없을 때였다.
    # 기다리는 팔이 칠 때만큼(약 66 W) 써서 이 값으로 했다. 스트로크 하나는 약 0.03이 들고,
    # 타격 하나는 2를 준다.
    energy: float = -0.015

    # 두 스틱이 서로 가까울 때, 초당:
    #   stick_collision * clip((stick_distance - gap) / stick_distance, 0, 1)^2
    # gap: 스틱 표면 사이 거리, 스틱은 반지름 7.5 mm의 캡슐 (stick_state.py),
    # 매 물리 스텝마다. stick_distance 너머에서는 0, 닿으면 전부.
    # 스틱끼리 치지 않게 하려는 것이지 손을 떨어뜨려 두려는 것이 아니다; 시뮬레이션에서 실제로
    # 충돌한다. 왼손이 스네어를 치는 동안 오른손이 하이햇으로 넘어가는 곳에서 스틱이 만나기
    # 쉽다.
    stick_collision: float = -30.0
    stick_distance: float = 0.03  # [m]
    # 시작되는 나쁜 접촉마다: 스틱 몸체가 패드의 림이나 셸, 또는 심벌의 보우에 닿는 것
    # (hit_detector.BODY_BAD_ZONES; 스틱의 숄더로 치는 심벌의 에지나 라이드의 벨은 제외), 또는
    # 팁이 연주하지 않는 영역(패드의 림, 셸)에 닿는 것. 타격이 아니므로 잘못된 타격으로 함께
    # 세지 않는다; 그 하나만큼. 심벌 가장자리를 몸체로 치는 것은 정상 타격이라 세지 않는다.
    bad_contact: float = -0.50

    # 보상이 아님: 목표에 이만큼 가까운 올바른 타격은 완전한 성공이다.
    success_timing_s: float = 0.02
    success_speed: float = 0.3  # [m/s]

    # 허리 관절이 모드의 각도에 있지 않을 때, 초당:
    #   waist * min(1, max(0, |angle - angle of the mode| - waist_angle_allow) / waist_angle_scale)^2
    # 각각 고정 각도를 가진 세 모드 (waist.py: waist_modes), 팔에 공간을 주기 위함:
    # 0은 스네어 쪽, 1과 2는 오른쪽으로 돈 것. 손의 다음 열린 타격은 그 드럼의 모드를
    # 요구한다; 두 손의 타격 중 더 이른 것이 정하고, 동시라면 더 큰 모드, 더 칠 것이 없으면
    # 모드 0. waist_angle_allow 안에서는 0, waist_angle_allow + waist_angle_scale부터는 전부.
    # 약한 벌점은 정책이 따르지 않았다. 모드 1과 2는 9 deg 떨어져 있다.
    waist: float = -2.0
    waist_angle_allow: float = math.radians(3.0)  # [rad]
    waist_angle_scale: float = math.radians(15.0)  # [rad]
    # 허리를 돌리는 것에 대해, 초당: waist_motion * (speed of the waist joint [rad/s])^2,
    # 언제나, 다른 모드로 돌아가는 동안에도. `waist`는 각도를, 이것은 조용한 허리를
    # 요구한다.
    waist_motion: float = -0.2

    # 손목과 팔꿈치가 참여한 올바른 타격에 대해, `hit`에 더해:
    #   stroke_quality * (Qwrist + Qelbow) / 2 * Qv
    #   타격 전 팁이 표면을 향하는 속도는 v = v_wrist + v_elbow + v_rest:
    #   손목 관절의 회전이 더하는 것, 팔꿈치 관절의 회전이 더하는 것 (각각 관절 속도
    #   x 팁까지의 지렛대, stick_state), 그리고 어깨와 허리가 하는 것.
    #   share_j = max(0, v_j) / (|v_wrist| + |v_elbow| + |v_rest|)
    #   Qwrist  = min(1, share_wrist / stroke_wrist_share)
    #   Qelbow  = min(1, share_elbow / stroke_elbow_share)
    #   Qv      `hit`에서와 같음: 기준은 요구된 속도
    # 손목과 팔꿈치가 각자 최소한 제 몫을 하면 전부; 나머지를 어떻게 나눌지는 정책의 몫이다.
    # 어깨로 눌러 내린 스틱은 아무것도 얻지 못하고; 손목을 고정한 채 팔꿈치로 휘두른 스틱은
    # 절반. 스틱의 각도는 기록만 하고 보상하지 않는다.
    # 손목은 스틱을 아래로 꺾을 수 없다 (robot_cfg.JOINT_LIMITS_DEG). 손목만 보상하면 정책의
    # 손목 몫이 약 0.33에 머물러 팔꿈치도 함께 본다. 0.3과 0.3은 정한 값이며, 측정한 것이 아니다.
    stroke_quality: float = 0.50
    stroke_wrist_share: float = 0.3
    stroke_elbow_share: float = 0.3

    # 범위 끝 가까이의 관절에 대해, 초당 관절마다:
    #   joint_limit * (max(0, |p| - joint_limit_ratio) / (1 - joint_limit_ratio))^2
    # p: 관절 위치, 하한에서 -1, 상한에서 +1. 범위 중앙에서 joint_limit_ratio 안쪽은 0,
    # 한계에서 전부. 한계 자체와 행동의 범위는 그대로 둔다.
    joint_limit: float = -0.50
    joint_limit_ratio: float = 0.95

    def __post_init__(self):
        for name, value in vars(self).items():
            if is_dataclass(value):
                continue  # 스스로 검사한다
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"RewardCfg.{name} = {value!r}: expected a number")
        for name in ("timing_sigma_s", "speed_scale", "stroke_wrist_share", "stroke_elbow_share", "stick_distance",
                     "waist_angle_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"RewardCfg.{name} = {getattr(self, name)!r}: expected a value above 0")
        for name in ("min_speed", "success_timing_s", "success_speed",
                     "waist_angle_allow"):
            if getattr(self, name) < 0:
                raise ValueError(f"RewardCfg.{name} = {getattr(self, name)!r}: expected a value of at least 0")
        if not 0 <= self.joint_limit_ratio < 1:
            raise ValueError("RewardCfg.joint_limit_ratio has to be at least 0 and below 1")
        if self.max_speed <= self.min_speed:
            raise ValueError("RewardCfg.max_speed has to be above min_speed")
