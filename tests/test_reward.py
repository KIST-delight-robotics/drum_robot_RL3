"""Tests of the reward, with made-up hits and tip positions. They do not need the simulator.

    pytest tests/test_reward.py
"""

import dataclasses
import math

import pytest
import torch

from drum_robot.rewards.background import JointLimitCfg
from drum_robot.rewards.reward import Reward
from drum_robot.rewards.waist import WaistCfg, snare_angle
from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.rewards.phase import ScheduleCfg
from test_hit_matcher import DT, LEFT, N, RIGHT, Run, hit

POLICY_DT = 0.01
D = 10  # physics steps per policy step
# Made-up drums: drum m lies flat with its centre at x = m [m].
DRUM_POS = torch.zeros(N, 8, 3)
DRUM_POS[:, :, 0] = torch.arange(8.0)
DRUM_NORMAL = torch.tensor([0.0, 0.0, 1.0]).repeat(8, 1)
DRUM_RADIUS = torch.full((8,), 0.2)
FAR = [500.0, 0.0, 0.0]
# Made-up angle of the waist joint towards the snare [rad].
SNARE_ANGLE = 0.3
# Joints of the action: the waist, then left and right in turn, as in the robot.
# The waist 1 m behind drum 0 (the snare here): the idle points lie at x = -/+0.08 m, y = -0.04 m, 0.10 m up, free within 0.05 m.
WAIST_POS = torch.tensor([0.0, -1.0, 0.0]).repeat(N, 1)
HAND_JOINTS = torch.tensor([[j % 2 == 1 for j in range(9)], [j > 0 and j % 2 == 0 for j in range(9)]])


def reward_of(run, left=FAR, right=FAR, resting=None, actions=None, last_actions=None, cfg=None, waist=0.3, joints=None, waist_vel=0.0, work=None, limited=None, stick_near=None, bad_contact=None):
    """Reward for the policy step `run` just played; tips of environment 0 at left and right.
    waist: angle of the waist joint [rad]; 0.3 is the snare's (SNARE_ANGLE)."""
    reward = Reward(cfg or RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, SNARE_ANGLE, HAND_JOINTS, 0, WAIST_POS, DT, POLICY_DT)
    run.score.future(torch.full((N,), run.tick), run.matcher.resolved())  # the next hits, as the environment does
    tips = torch.tensor(FAR).repeat(N, 2, 1)
    tips[0, 0], tips[0, 1] = torch.tensor(left), torch.tensor(right)
    zero = torch.zeros(N, 9)
    reward.compute(tips, torch.full((N,), waist), torch.full((N,), waist_vel), zero if joints is None else joints,
                   torch.zeros(D, N, 2, dtype=torch.bool) if resting is None else resting,
                   zero if actions is None else actions, zero if last_actions is None else last_actions,
                   zero if work is None else work, zero if limited is None else limited,
                   torch.zeros(N, 3) if stick_near is None else stick_near, torch.zeros(D, N, 2) if bad_contact is None else bad_contact,
                   torch.zeros(N, 2, 3), tips + torch.tensor([0.0, 0.0, 0.3]))
    return reward


def one_hit(tick, speed):
    """A target on drum 0 at tick 1000 with intensity 0.3 (1.85 m/s), hit by the left stick."""
    return reward_of(Run([(1000, 0)]).play({tick: [hit(LEFT, 0, speed=speed)]}, tick + 5))


def test_settings():
    cfg = RewardCfg()
    assert cfg.min_speed + (cfg.max_speed - cfg.min_speed) * 0.5 == pytest.approx(2.75)
    for bad in (dict(max_speed=0.5), dict(speed_scale=0.0), dict(timing_sigma_s=-1.0), dict(wrong=float("nan"))):
        with pytest.raises(ValueError):
            RewardCfg(**bad)


def test_correct_hit():
    assert one_hit(1000, 1.85).terms["hit"][0].item() == pytest.approx(2.0)  # on time, at the target speed
    late = one_hit(1020, 1.85)  # one sigma late
    assert late.terms["hit"][0].item() == pytest.approx(1.5 + 0.5 * math.exp(-0.5))
    assert one_hit(980, 1.85).terms["hit"][0].item() == pytest.approx(late.terms["hit"][0].item())  # early is the same
    assert one_hit(1000, 2.35).terms["hit"][0].item() == pytest.approx(1.5 + 0.5 / 2)  # one scale too fast
    assert one_hit(1000, 1.35).terms["hit"][0].item() == pytest.approx(1.5 + 0.5 / 2)
    # Far from the target speed the reward still grows towards it.
    assert one_hit(1000, 4.85).terms["hit"][0] > one_hit(1000, 5.85).terms["hit"][0] > 1.5
    reward = one_hit(1000, 1.85)
    # The total also holds r_phase: after the hit both hands are idle, far from the snare.
    idle = reward.terms["r_phase"][0].item()
    far = sum(math.dist(FAR, (x, -0.04, 0.10)) - 0.05 for x in (-0.08, 0.08))
    assert idle == pytest.approx(-0.5 * 10.0 * POLICY_DT * far, rel=1e-4)
    assert reward.terms["hit"][1:].abs().sum() == 0 and reward.total[0].item() == pytest.approx(2.0 + idle)


def test_a_hit_is_paid_once():
    run = Run([(1000, 0)]).play({1000: [hit(LEFT, 0, speed=1.85)]}, 1005)
    assert reward_of(run).terms["hit"][0] > 0
    run.play({}, 1015)  # the target stays matched; the next policy step earns nothing for it
    assert reward_of(run).terms["hit"][0] == 0


def test_wrong_and_missed():
    reward = reward_of(Run([(1000, 0)]).play({500: [hit(LEFT, 3), hit(RIGHT, 5)]}, 505))
    assert (RewardCfg().wrong, RewardCfg().missed) == (-0.50, -2.0)
    assert reward.terms["wrong"][0].item() == pytest.approx(-1.0) and reward.terms["missed"][0] == 0  # two wrong hits
    reward = reward_of(Run([(1000, 0)]).play({}, 1050))
    assert reward.terms["missed"][0].item() == pytest.approx(-2.0)
    assert reward.total[0].item() == pytest.approx(-2.0 + reward.terms["r_phase"][0].item())  # and far from the snare


HAND = 0.5 * 2.0 * POLICY_DT  # the most one hand earns from strike in a policy step: 0.01


def over(drum, x=0.0, y=0.0, z=0.1):
    """A tip position relative to the centre of a pad (flat, R 0.2 m, its valid region 0.16 m)."""
    return [drum + x, y, z]


def sphere(drum, up):
    """A tip `up` [m] straight above the centre of a pad's approach sphere: 1/3 of its radius
    from its centre towards the waist, 0.08 m up. Outside the sphere (0.06 m) by up - 0.06."""
    toward = torch.tensor([-float(drum), -1.0])
    toward = 0.2 / 3 * toward / toward.norm()
    return [drum + toward[0].item(), toward[1].item(), 0.08 + up]


class Steps:
    """One Reward over the policy steps of a run, for what needs the step before (approach)."""

    def __init__(self, targets):
        self.run = Run(targets)
        self.reward = Reward(RewardCfg(), self.run.score, self.run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, SNARE_ANGLE,
                             HAND_JOINTS, 0, WAIST_POS, DT, POLICY_DT)

    def step(self, tick, left=FAR, right=FAR, hits=None):
        """Plays to tick and computes the reward there; returns its stats of environment 0."""
        self.run.play(hits or {}, tick)
        self.run.score.future(torch.full((N,), self.run.tick), self.run.matcher.resolved())
        tips = torch.tensor(FAR).repeat(N, 2, 1)
        tips[0, 0], tips[0, 1] = torch.tensor(left), torch.tensor(right)
        zero = torch.zeros(N, 9)
        self.reward.compute(tips, torch.full((N,), 0.3), torch.zeros(N), zero, torch.zeros(D, N, 2, dtype=torch.bool), zero, zero,
                            zero, zero, torch.zeros(N, 3), torch.zeros(D, N, 2), torch.zeros(N, 2, 3), tips + torch.tensor([0.0, 0.0, 0.3]))
        return {name: value[0].item() if value[0].numel() == 1 else value[0].tolist() for name, value in self.reward.stats.items()}


def test_phase_settings():
    """The weights in RewardCfg, where and when each phase asks in its own settings (ScheduleCfg)."""
    import dataclasses
    from drum_robot.rewards.phase.approach import ApproachCfg
    from drum_robot.rewards.phase import ScheduleCfg
    from drum_robot.rewards.phase.strike import StrikeCfg
    cfg = RewardCfg()
    assert (cfg.phase.r_idle, cfg.phase.r_approach, cfg.phase.r_strike) == (10.0, 10.0, 2.0)
    s, w = cfg.phase, cfg.phase.strike
    assert (s.idle_rest, s.approach_time, s.idle_blend, s.stroke_time) == (8.0, 0.8, 0.1, 0.24)
    assert (s.down_time, s.down_ratio, s.ab_blend, s.ab_ratio, s.bd_blend, s.bd_ratio, s.min_blend) == \
        (0.12, 0.6, 0.08, 0.4, 0.04, 0.4, 0.02)
    assert (w.aim_start, w.aim_full, w.aim_end, w.aim_free) == (0.06, 0.04, 0.03, 0.01)
    assert (w.radius_ratio, w.cymbal_margin, w.sigma_radius, w.v_min) == (0.8, 0.0075, 0.03, 0.2)
    a = cfg.phase.approach
    assert (a.pad_offset_ratio, a.pad_height, a.pad_radius, a.cymbal_offset_ratio, a.cymbal_height, a.cymbal_radius) == \
        pytest.approx((1 / 3, 0.08, 0.06, 3 / 4, 0.08, 0.06))
    assert dataclasses.asdict(cfg)["phase"]["idle"]["height"] == 0.10  # saved with the run's settings
    with pytest.raises(TypeError):  # train.py --reward: the phase weights are not RewardCfg's
        dataclasses.replace(cfg, r_strike=6.0)
    with pytest.raises(ValueError):
        ScheduleCfg(r_approach=-1.0)
    for bad in (dict(stroke_time=2.0), dict(min_blend=0.0), dict(down_time=0.3), dict(idle_rest=0.0), dict(ab_ratio=1.5)):
        with pytest.raises(ValueError):
            ScheduleCfg(**bad)
    for bad in (dict(aim_free=0.05), dict(v_min=0.0), dict(cymbal_margin=-0.01)):
        with pytest.raises(ValueError):
            StrikeCfg(**bad)
    with pytest.raises(ValueError):
        ScheduleCfg(strike=StrikeCfg(aim_start=0.3, aim_full=0.25))  # past the start of the stroke
    with pytest.raises(ValueError):
        ApproachCfg(pad_radius=0.0)


def test_strike_aims_in_its_last_moments_only():
    """Within the pad's region from 0.06 s before the scheduled hit to 0.01 s, fully from 0.04 to 0.03 s."""
    def strike(tick, **tips):
        return reward_of(Run([(1000, 0)]).play({}, tick), **tips).stats["phase_strike"][0].item()

    assert strike(965, left=over(0)) == pytest.approx(HAND)
    assert strike(965, left=over(0, z=0.5)) == pytest.approx(HAND)  # at any height
    assert strike(965, left=over(0, x=0.16)) == pytest.approx(HAND)  # anywhere within 0.8 of the radius
    assert strike(965, left=over(0, x=-0.11, y=0.11)) == pytest.approx(HAND)  # no side preferred
    assert strike(965, left=over(0, x=0.19)) == pytest.approx(HAND / 2)  # one sigma (0.03 m) further
    assert strike(950, left=over(0)) == pytest.approx(HAND / 2)  # half way up: smoothstep(0.5)
    assert strike(980, left=over(0)) == pytest.approx(HAND / 2)  # half way down
    for tick in (900, 935, 995, 1020):  # the backswing; after aim_free and after the hit time
        assert strike(tick, left=over(0)) == 0, tick
    reward = reward_of(Run([(1000, 0)]).play({}, 965), left=over(0), cfg=RewardCfg(phase=ScheduleCfg(r_strike=4.0)))
    assert reward.stats["phase_strike"][0].item() == pytest.approx(2 * HAND)
    assert reward.stats["strike_q_left"][0].item() == pytest.approx(1.0) and reward.stats["strike_q_right"][0] == 0


def strike_aim(to_centre, cymbal=False, radius=0.2):
    """An Aim of environment 0's left hand on a flat drum, the tip at to_centre (3,) from its centre."""
    from drum_robot.rewards.common import Aim
    zeros = torch.zeros(N, 2)
    tip = torch.zeros(N, 2, 3)
    tip[0, 0] = torch.tensor(to_centre)
    return Aim(drum=torch.zeros(N, 2, dtype=torch.long), has_hit=torch.ones(N, 2, dtype=torch.bool), time=torch.full((N, 2), 0.035),
               radius=torch.full((N, 2), radius), cymbal=torch.full((N, 2), cymbal), side=torch.zeros(N, 2, 3), to_centre=tip,
               normal=torch.tensor([0.0, 0.0, 1.0]).repeat(N, 2, 1), toward=torch.zeros(N, 2, 3),
               tick=torch.full((N, 2), 1000, dtype=torch.long), interval=torch.full((N, 2), math.inf),
              rest=torch.full((N, 2), math.inf))


def test_strike_quality_in_the_region():
    """Pad: the projection, 0.8 R. Cymbal: the point the tip reaches the contact height at its
    velocity, R + 7.5 mm; the projection while it rises or comes down slower than 0.2 m/s."""
    from drum_robot.rewards.common import CONTACT_HEIGHT
    from drum_robot.rewards.phase.strike import Strike, StrikeCfg
    cfg = StrikeCfg()
    quality = Strike(cfg, N, "cpu").quality

    def q(to_centre, vel=(0.0, 0.0, 0.0), cymbal=False):
        v = torch.zeros(N, 2, 3)
        v[0, 0] = torch.tensor(vel)
        return quality(strike_aim(to_centre, cymbal), v)[0, 0].item()

    # Pad: exactly 1 inside 0.16 m, whatever the velocity; 1 / (1 + (1/3)^2) at 0.01 m beyond.
    assert q((0.16, 0.0, 0.1)) == 1.0 and q((0.0, -0.16, 0.3), vel=(-5.0, 0.0, -1.0)) == 1.0
    assert q((0.17, 0.0, 0.1), vel=(-5.0, 0.0, -1.0)) == pytest.approx(0.9)
    # Cymbal (R 0.2 m, region 0.2075 m): 0.1 m above the contact height, 0.25 m out.
    up = 0.1 + CONTACT_HEIGHT
    outside = 1 / (1 + ((0.25 - 0.2075) / 0.03) ** 2)
    assert q((0.25, 0.0, up), vel=(-1.0, 0.0, -1.0), cymbal=True) == 1.0  # comes down to 0.15 m: inside
    assert q((0.15, 0.0, up), vel=(1.0, 0.0, -1.0), cymbal=True) == pytest.approx(outside)  # goes on out to 0.25 m
    assert q((0.25, 0.0, up), vel=(-1.0, 0.0, 1.0), cymbal=True) == pytest.approx(outside)  # rising: the projection
    assert q((0.25, 0.0, up), vel=(-1.0, 0.0, -0.1), cymbal=True) == pytest.approx(outside)  # slower than v_min
    assert q((0.25, 0.0, up), cymbal=True) == pytest.approx(outside)  # still: the projection, no division by 0
    assert q((0.25, 0.0, up), vel=(-0.2, 0.0, -cfg.v_min), cymbal=True) == 1.0  # at v_min the line counts: down at 0.15 m
    # Below the contact height: where it is.
    assert q((0.21, 0.0, 0.0), vel=(5.0, 0.0, -3.0), cymbal=True) == pytest.approx(1 / (1 + ((0.21 - 0.2075) / 0.03) ** 2))
    # Never outside [0, 1], never NaN, for any velocity.
    v = torch.randn(N, 2, 3) * 5
    out = quality(strike_aim((0.3, 0.1, up), cymbal=True), v)
    assert torch.isfinite(out).all() and (out >= 0).all() and (out <= 1).all()


def test_approach_is_potential_based():
    """r = w (gamma Phi_t - Phi_(t-1)), Phi = -a d (approach.py); here a = 1, 0.5 s ahead."""
    w, g = 0.5 * 10.0, 0.995  # r_approach for one hand [1/m], ApproachCfg.gamma
    steps = Steps([(1000, 0)])
    assert steps.step(500, left=sphere(0, 0.26))["phase_approach"] == 0  # the first step: nothing to compare with
    assert steps.step(510, left=sphere(0, 0.16))["phase_approach"] == pytest.approx(w * (0.20 - g * 0.10))  # closer
    assert steps.step(520, left=sphere(0, 0.21))["phase_approach"] == pytest.approx(w * (0.10 - g * 0.15))  # back
    assert steps.step(530, left=sphere(0, 0.03))["phase_approach"] == pytest.approx(w * 0.15)  # into the sphere
    assert steps.step(540, left=sphere(0, 0.0))["phase_approach"] == 0  # inside: no reward for staying
    assert steps.step(810, left=sphere(0, 0.0))["approach_ends_left"] == 0  # 0.19 s ahead: fading out
    stats = steps.step(850, left=sphere(0, 0.05))  # 0.15 s ahead: the approach ended inside
    assert stats["phase_approach"] == 0 and (stats["approach_ends_left"], stats["approach_arrived_left"]) == (1, 1)
    assert stats["approach_centre"] == pytest.approx(0.05)
    assert steps.step(860, left=sphere(0, 0.05))["approach_ends_left"] == 0  # once
    # Idle (a = 0, Phi = 0), then approach far from the drum: a hand away when a rises pays for it.
    steps = Steps([(2000, 0)])
    assert steps.step(400, left=sphere(0, 0.3))["idle_steps_left"] == 1
    assert steps.step(1300, left=sphere(0, 0.1))["phase_approach"] == pytest.approx(-w * g * 0.04)
    assert steps.step(1310, left=sphere(0, 0.0))["phase_approach"] == pytest.approx(w * 0.04)


def test_approach_starts_over_when_the_hit_changes():
    """A new hit, on another drum or the same one, is a new target: its first step is not paid."""
    from types import SimpleNamespace
    from drum_robot.rewards.phase.approach import Approach, ApproachCfg
    approach, active = Approach(ApproachCfg(), 1, "cpu"), torch.ones(1, 2, dtype=torch.bool)

    def aim(drum, tick, up):
        to_centre = torch.tensor([0.0, 0.0, 0.08 + up]).repeat(1, 2, 1)
        return SimpleNamespace(drum=torch.full((1, 2), drum), tick=torch.full((1, 2), tick), has_hit=torch.ones(1, 2, dtype=torch.bool),
                               cymbal=torch.zeros(1, 2, dtype=torch.bool), side=torch.zeros(1, 2, 3), toward=torch.zeros(1, 2, 3),
                               radius=torch.full((1, 2), 0.2), normal=torch.tensor([0.0, 0.0, 1.0]).repeat(1, 2, 1), to_centre=to_centre)

    approach.progress(aim(0, 1000, 0.3), active)
    assert approach.progress(aim(0, 1000, 0.2), active)[0][0, 0].item() == pytest.approx(0.1)
    assert approach.progress(aim(0, 1500, 0.1), active)[0][0, 0] == 0  # same drum, next hit
    assert approach.progress(aim(3, 1500, 0.0), active)[0][0, 0] == 0  # another drum
    approach.reset(torch.tensor([0]))
    assert approach.progress(aim(3, 1500, 0.0), active)[0][0, 0] == 0  # after a reset


def test_each_hand_has_its_own_next_hit():
    # The left on drum 0 at 1 s, the right on drum 3 at 2 s.
    reward = reward_of(Run([(1000, 0), (2000, None, 3)]).play({}, 10))
    assert reward.phase.approach.drum_prev[0].tolist() == [0, 3]
    # Two drums at once.
    reward = reward_of(Run([(1000, 0, 1)]).play({}, 10))
    assert reward.phase.approach.drum_prev[0].tolist() == [0, 1]


def test_the_next_hit_moves_on_when_it_is_resolved():
    run = Run([(1000, 0), (1500, 3)]).play({}, 900)
    # Answered ahead of its time: the next hit at once.
    run.play({960: [hit(LEFT, 0)]}, 965)
    assert reward_of(run).phase.approach.drum_prev[0, LEFT] == 3 and run.score.next_drum[0, 0, LEFT] == 3
    # Not answered: the first hit stays the next one until it is missed.
    run = Run([(1000, 0), (1500, 3)]).play({}, 1040)
    assert reward_of(run).phase.approach.drum_prev[0, LEFT] == 0 and run.score.next_drum[0, 0, LEFT] == 0
    run.play({}, 1050)
    assert reward_of(run).phase.approach.drum_prev[0, LEFT] == 3
    # Nothing open after the score.
    run.play({}, 1550)
    assert reward_of(run).phase.approach.drum_prev[0, LEFT] == -1


def test_reward_and_observation_have_the_same_next_hit():
    run = Run([(1000, 0), (1450, None, 5), (1500, 3)]).play({960: [hit(LEFT, 0)]}, 965)
    reward = reward_of(run)
    goal, time, _ = run.score.goal_drum, run.score.time_to_hit, run.score.target_intensity  # what the observation is given
    assert goal[0, 0].argmax(dim=-1).tolist() == [3, 5] and time[0, 0].tolist() == pytest.approx([0.535, 0.485])
    assert reward.phase.approach.drum_prev[0].tolist() == [3, 5]  # and those are the drums the reward aims at


def test_resting_and_action_rate():
    run = Run([(1000, 0)]).play({}, 10)
    resting = torch.zeros(D, N, 2, dtype=torch.bool)
    resting[:4, 0, LEFT] = True  # 4 ms
    resting[:, 0, RIGHT] = True  # 10 ms
    reward = reward_of(run, resting=resting)
    assert reward.terms["resting"][0].item() == pytest.approx(-0.014)
    assert reward.stats["resting_time"][0].item() == pytest.approx(0.014) and reward.terms["resting"][1] == 0
    actions, last = torch.zeros(N, 9), torch.zeros(N, 9)
    actions[0, 2], actions[0, 5], last[0, 5] = 0.1, 0.3, 0.1
    reward = reward_of(run, actions=actions, last_actions=last)
    # The same weight in every phase.
    assert RewardCfg().background.action_rate.weight == -0.002
    assert reward.terms["action_rate"][0].item() == pytest.approx(-0.002 * (0.01 + 0.04))
    run.play({}, 700)
    actions[0, 0] = 0.2
    actions[1], last[1] = actions[0], last[0]
    reward = reward_of(run, actions=actions, last_actions=last)
    assert reward.terms["action_rate"][0].item() == pytest.approx(-0.002 * (0.04 + 0.04 + 0.01))
    assert reward.terms["action_rate"][1].item() == pytest.approx(-0.002 * (0.04 + 0.04 + 0.01))


def test_energy():
    assert RewardCfg().background.energy.weight == -0.015
    run = Run([(1000, 0), (1300, None, 3)]).play({}, 850)  # left: 0.15 s to its hit, right: 0.45 s
    work, limited = torch.zeros(N, 9), torch.zeros(N, 9)
    work[0] = torch.tensor([4.0, 1.0, 0.1, 2.0, 0.2, 3.0, 0.3, 0.5, 0.4])  # waist, then left and right in turn [J]
    limited[0, 3] = 7.0
    reward = reward_of(run, work=work, limited=limited)
    assert reward.terms["energy"][0].item() == pytest.approx(-0.015 * 11.5)  # the work holds the time already
    assert reward.terms["energy"][1:].abs().sum() == 0
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert stats["joint_work"] == pytest.approx(work[0].tolist()) and stats["torque_limited"][3] == 7.0
    # The arms without the waist, each by its hand's phase weights: left in its stroke, right approaching.
    assert stats["arm_work_stroke"] == pytest.approx(6.5) and stats["arm_work_approach"] == pytest.approx(1.0)
    assert (stats["arm_time_stroke"], stats["arm_time_approach"], stats["arm_time_idle"]) == pytest.approx((0.01, 0.01, 0.0))
    assert stats["arm_work_idle"] == 0
    # An environment without a score: both arms idle.
    idle = {name: value[1].tolist() for name, value in reward.stats.items()}
    assert idle["arm_time_idle"] == pytest.approx(0.02) and idle["arm_time_stroke"] == 0


def test_stick_collision_and_bad_contact():
    cfg = RewardCfg()
    assert (cfg.stick_collision, cfg.stick_distance, cfg.bad_contact) == (-30.0, 0.03, -0.5)
    run = Run([(1000, 0)]).play({}, 10)
    near = torch.zeros(N, 3)
    near[0] = torch.tensor([2.5, 4.0, 1.0])  # closeness squared added up, 4 ms within 1 cm, 1 ms touching
    bad = torch.zeros(D, N, 2)
    bad[2, 0, LEFT], bad[7, 0, RIGHT] = 1.0, 2.0  # body or tip of the left; both of the right in one step
    reward = reward_of(run, stick_near=near, bad_contact=bad)
    assert reward.terms["stick_collision"][0].item() == pytest.approx(-30.0 * DT * 2.5)
    assert reward.terms["bad_contact"][0].item() == pytest.approx(-1.5)
    assert reward.terms["stick_collision"][1:].abs().sum() == 0 and reward.terms["bad_contact"][1:].abs().sum() == 0
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert stats["stick_close_time"] == pytest.approx(0.004) and stats["stick_touch_time"] == pytest.approx(0.001) and stats["bad_contacts"] == 3
    # Touching for a whole second: the weight.
    near[0, 0] = D
    assert reward_of(run, stick_near=near).terms["stick_collision"][0].item() == pytest.approx(-30.0 * POLICY_DT)


def test_idle_pose():
    cfg = RewardCfg()
    c = cfg.phase.idle
    assert (cfg.phase.r_idle, c.offset_ratio, c.back_ratio, c.height, c.free_radius) == (10.0, 0.4, 0.2, 0.10, 0.05)
    per_metre = -0.5 * 10.0 * POLICY_DT  # one idle hand, per metre outside the free sphere, in a policy step

    whole = RewardCfg(phase=dataclasses.replace(cfg.phase, single_hand_idle_scale=1.0))

    def idle_of(run, **tips):
        return reward_of(run, cfg=whole, **tips).stats["phase_idle"][0].item()

    # The right hand's idle point: (0.08, -0.04, 0.10), free within 0.05 m. The left plays; with
    # single_hand_idle_scale 1 the right still pays the whole (the default 0 frees it).
    one = per_metre
    run = Run([(1000, 0)]).play({}, 300)  # the left hand has a hit 0.7 s ahead (approach), the right nothing
    for tip in ([0.08, -0.04, 0.10], [0.08, -0.04, 0.06], [0.08, -0.04, 0.14], [0.125, -0.04, 0.10]):  # inside: 0
        assert idle_of(run, right=tip) == pytest.approx(0.0, abs=1e-9)
    assert idle_of(run, right=[0.15, -0.04, 0.10]) == pytest.approx(0.02 * one)  # 2 cm outside
    assert idle_of(run, right=[0.08, -0.04, 0.42]) == pytest.approx(0.27 * one)  # 27 cm outside: no flattening
    assert idle_of(run, right=[-0.08, -0.04, 0.10]) == pytest.approx(0.11 * one)  # the other side
    assert idle_of(run, left=[-0.08, -0.04, 0.10]) < 1e-6  # the left hand has a hit to play: nothing for it here
    stats = {name: value[0].tolist() for name, value in reward_of(run, right=[0.15, -0.04, 0.10]).stats.items()}
    assert (stats["idle_steps_left"], stats["idle_steps_right"], stats["idle_inside_right"]) == (0, 1, 0)
    assert stats["idle_excess_right"] == pytest.approx(0.02) and stats["idle_excess_left"] == 0
    # After the last hit both wait, each on its own side.
    run.play({1000: [hit(LEFT, 0)]}, 1010)
    assert idle_of(run, left=[-0.08, -0.04, 0.10], right=[0.08, -0.04, 0.10]) == pytest.approx(0.0, abs=1e-9)
    assert idle_of(run, left=[0.08, -0.04, 0.10], right=[-0.08, -0.04, 0.10]) == pytest.approx(2 * 0.11 * per_metre)  # crossed
    # Environments without a score: both hands idle, 500 m away: the penalty grows with the distance.
    far = sum(math.dist(FAR, (x, -0.04, 0.10)) - 0.05 for x in (-0.08, 0.08))
    assert reward_of(run).terms["r_phase"][1:] == pytest.approx(torch.full((N - 1,), far * per_metre), rel=1e-5)
    # The first hit more than approach_time (0.8 s) ahead: still idle; half at 0.75 s; then approach.
    run = Run([(3000, 0)]).play({}, 10)
    assert idle_of(run, left=[0.13, -0.04, 0.10], right=[0.08, -0.04, 0.10]) == pytest.approx(0.16 * per_metre)  # left 21 cm away, 16 cm out
    run.play({}, 2250)
    assert reward_of(run).stats["idle_steps_left"][0].item() == pytest.approx(0.5, abs=1e-5)
    run.play({}, 2300)
    stats = reward_of(run).stats
    assert stats["idle_steps_left"][0] == 0 and stats["idle_steps_right"][0] == 1


def test_swing_of_a_stroke():
    """The window of a stroke: 0.3 s before its hit, sampled at every policy step."""
    run = Run([(1000, 0), (1600, 0)])
    reward = Reward(RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, SNARE_ANGLE, HAND_JOINTS, 0, WAIST_POS, DT, POLICY_DT)
    zero = torch.zeros(N, 9)
    recorded = {}

    def step(tick, height, angle_deg, hits=()):
        run.play({run.tick + 1: list(hits)} if hits else {}, tick)
        run.score.future(torch.full((N,), run.tick), run.matcher.resolved())
        tips = torch.tensor(FAR).repeat(N, 2, 1)
        tips[0, LEFT] = torch.tensor([0.0, 0.0, height])
        a = math.radians(angle_deg)
        wrists = tips - 0.3 * torch.tensor([math.cos(a), 0.0, math.sin(a)])  # the stick angle_deg up from the surface
        velocity = torch.tensor([0.5, 0.0, -2.0]).repeat(N, 2, 1)
        reward.compute(tips, torch.zeros(N), torch.zeros(N), zero, torch.zeros(D, N, 2, dtype=torch.bool), zero, zero, zero, zero,
                       torch.zeros(N, 3), torch.zeros(D, N, 2), velocity, wrists)
        for name, value in reward.stats.items():
            if name.startswith("swing"):
                recorded[name] = recorded.get(name, 0.0) + value[0].item()

    for tick in range(10, 1000, 10):  # high early, outside the window; then a backswing to 0.18 m at 0.1 s and 40 deg at 0.08 s
        height = 0.5 if tick < 700 else 0.18 if tick == 900 else 0.1
        step(tick, height, 60.0 if tick < 700 else 40.0 if tick == 920 else 0.0)
    assert recorded["swing_hits"] == 0
    step(1000, 0.0, -20.0, [hit(LEFT, 0)])  # the hit
    assert recorded["swing_hits"] == 1
    assert recorded["swing_height"] == pytest.approx(0.18) and recorded["swing_height_time"] == pytest.approx(0.1)
    assert math.degrees(recorded["swing_angle"]) == pytest.approx(40.0, abs=1e-3) and recorded["swing_angle_time"] == pytest.approx(0.08)
    assert recorded["swing_normal_speed"] == pytest.approx(2.0) and recorded["swing_tangent_speed"] == pytest.approx(0.5)
    # The second target is missed: nothing recorded for it, and its window does not carry on.
    for tick in range(1010, 1700, 10):
        step(tick, 0.3, 0.0)
    assert recorded["swing_hits"] == 1 and reward.stroke_shape.steps[0, LEFT] == 0


def test_total_is_the_sum_of_the_terms():
    run = Run([(1000, 0), (1500, 3)]).play({1010: [hit(LEFT, 0, speed=2.0), hit(RIGHT, 6)]}, 1015)
    resting = torch.ones(D, N, 2, dtype=torch.bool)
    # single_hand_idle_scale 1: the right hand rests while the left plays and pays idle (r_phase).
    cfg = RewardCfg(phase=ScheduleCfg(single_hand_idle_scale=1.0))
    reward = reward_of(run, cfg=cfg, left=[3.1, 0.0, 0.1], resting=resting, actions=torch.full((N, 9), 0.2))
    assert all(reward.terms[name][0] != 0 for name in ("hit", "wrong", "r_phase", "resting", "action_rate"))
    assert torch.allclose(reward.total, sum(reward.terms.values()))


def test_task_and_shaping():
    from drum_robot.rewards.reward import SHAPING, TASK
    assert sorted(SHAPING) == ["r_phase", "stroke_quality", "waist", "waist_face"] and len(TASK) == 11

    def play(scale):
        run = Run([(950, None, 5), (1000, 0), (1500, 3)])  # the right hand misses its hit in this step
        run.play({1010: [hit(LEFT, 0, speed=2.0, swing=1.5), hit(RIGHT, 6)]}, 1015)
        cfg = RewardCfg(phase=ScheduleCfg(single_hand_idle_scale=1.0))  # the resting right hand pays idle
        reward = Reward(cfg, run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, SNARE_ANGLE, HAND_JOINTS, 0, WAIST_POS, DT, POLICY_DT)
        reward.shaping_scale = scale
        run.score.future(torch.full((N,), run.tick), run.matcher.resolved())
        tips = torch.tensor(FAR).repeat(N, 2, 1)
        tips[0, 0] = torch.tensor([3.1, 0.0, 0.1])
        reward.compute(tips, torch.full((N,), -0.2), torch.full((N,), 0.5), torch.full((N, 9), 0.99),
                       torch.ones(D, N, 2, dtype=torch.bool), torch.full((N, 9), 0.2), torch.zeros(N, 9), torch.full((N, 9), 0.3), torch.zeros(N, 9),
                       torch.ones(N, 3), torch.ones(D, N, 2), torch.zeros(N, 2, 3), tips)
        return reward

    full, half, none = play(1.0), play(0.5), play(0.0)
    # Every term takes part (r_phase: the right hand is idle, far from the snare); the waist's two
    # in the environments with no score, where both hands rest (in environment 0 the left plays).
    # arm_comfort needs the joint names, not given here.
    assert [name for name in TASK + SHAPING if full.terms[name][0] == 0] == ["arm_comfort", "waist_motion", "waist", "waist_face"]
    assert full.terms["waist"][1] != 0 and full.terms["waist_motion"][1] != 0
    task, shaping = sum(full.terms[name] for name in TASK), sum(full.terms[name] for name in SHAPING)
    for reward, scale in ((full, 1.0), (half, 0.5), (none, 0.0)):
        assert all(torch.equal(reward.terms[name], full.terms[name]) for name in TASK + SHAPING)  # the terms without the scale
        assert torch.allclose(reward.task, task) and torch.allclose(reward.shaping, shaping)
        assert torch.allclose(reward.total, task + scale * shaping)
    assert torch.allclose(full.total, sum(full.terms.values())) and torch.allclose(none.total, task)
    assert not torch.allclose(none.total, full.total)


def test_what_is_counted():
    reward = one_hit(1020, 2.1)  # 20 ms late, the edge of a full success in time; 0.25 m/s too fast
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert (stats["correct_hits"], stats["wrong_hits"], stats["missed_targets"], stats["full_success"]) == (1, 0, 0, 1)
    assert stats["timing_abs"] == pytest.approx(0.02) and stats["speed_abs"] == pytest.approx(0.25, abs=1e-5)
    assert stats["speed_signed"] == pytest.approx(0.25, abs=1e-5) and (stats["left_hits"], stats["right_hits"]) == (1, 0)
    assert stats["timing_signed"] == pytest.approx(0.02) and one_hit(985, 1.85).stats["timing_signed"][0].item() == pytest.approx(-0.015)
    assert stats["drum_correct"] == [1, 0, 0, 0, 0, 0, 0, 0] and stats["drum_targets"] == [1, 0, 0, 0, 0, 0, 0, 0]
    assert stats["timing_quality"] == pytest.approx(math.exp(-0.5)) and stats["speed_quality"] == pytest.approx(0.8, abs=1e-5)
    assert one_hit(1021, 1.85).stats["full_success"][0] == 0  # too late
    assert one_hit(1000, 1.45).stats["full_success"][0] == 0 and one_hit(1000, 2.25).stats["full_success"][0] == 0  # too soft, too hard
    assert one_hit(1000, 1.45).stats["speed_signed"][0].item() == pytest.approx(-0.4)
    # A missed target counts for its drum; a wrong hit for none.
    reward = reward_of(Run([(1000, 3)]).play({1000: [hit(RIGHT, 5)]}, 1050))
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert (stats["correct_hits"], stats["wrong_hits"], stats["missed_targets"]) == (0, 1, 1)
    assert stats["drum_targets"] == [0, 0, 0, 1, 0, 0, 0, 0] and sum(stats["drum_correct"]) == 0


# Waist: a target only while both hands rest, the snare's angle (SNARE_ANGLE above).


def test_snare_angle_comes_from_the_drums():
    # The drums of drum_cfg.py, seen from above (tests/test_env.py checks the environment's own).
    drums = {"snare": (-0.125, 0.361), "floor": (0.257, 0.359), "mid": (0.216, 0.597), "high": (-0.069, 0.607),
             "hihat": (-0.380, 0.430), "ride": (0.400, 0.680), "crash_r": (0.550, 0.400), "crash_l": (-0.260, 0.700)}
    names, xy = list(drums), torch.tensor(list(drums.values()))
    assert math.degrees(snare_angle(names, xy)) == pytest.approx(19.10, abs=0.02)  # left is positive


def waist_reward(run, off_deg):
    """The reward with the waist joint `off_deg` from the snare's angle."""
    return reward_of(run, waist=SNARE_ANGLE + math.radians(off_deg))


def test_waist_holds_the_snare_while_both_hands_rest():
    cfg = RewardCfg().waist
    assert (cfg.rest, cfg.angle_allow, cfg.angle_scale, cfg.motion) == (-2.0, math.radians(3), math.radians(15), -0.2)
    with pytest.raises(ValueError):
        WaistCfg(angle_scale=0.0)
    step = 2.0 * POLICY_DT
    # Nothing to play for 3 s, and nothing at all: both hands rest, w = 1.
    for run in (Run([(3000, 0)]).play({}, 10), Run([(3000, 0)]).play({}, 3100)):
        # Nothing within 3 degrees, then (excess / 15)^2 of the whole, the whole from 18 on.
        for off, part in ((0, 0.0), (2, 0.0), (-2.9, 0.0), (9, 0.16), (-9, 0.16), (18, 1.0), (-40, 1.0)):
            reward = waist_reward(run, off)
            assert reward.stats["waist_weight"][0].item() == pytest.approx(1.0)
            assert reward.terms["waist"][0].item() == pytest.approx(-step * part, abs=1e-6), off
            assert reward.stats["waist_error"][0].item() == pytest.approx(math.radians(abs(off)), abs=1e-5)
            assert torch.allclose(reward.total, sum(reward.terms.values()))


@pytest.mark.parametrize("targets, tick", [
    ([(1000, 0)], 400),         # the left approaches (0.6 s ahead), the right rests
    ([(1000, None, 0)], 400),   # the right approaches, the left rests
    ([(1000, 0)], 900),         # the left strokes (0.1 s ahead), the right rests
    ([(1000, 0, 1)], 400),      # both approach
    ([(1000, 0, 1)], 900),      # both stroke
])
def test_waist_is_free_while_a_hand_plays(targets, tick):
    reward = reward_of(Run(targets).play({}, tick), waist=SNARE_ANGLE + math.radians(40), waist_vel=2.0)
    assert reward.stats["waist_weight"][0].item() == 0.0 and reward.terms["waist"][0].item() == 0.0
    assert reward.terms["waist_motion"][0].item() == 0.0  # no speed cost on the waist while a hand plays
    assert (reward.terms["waist"][1:] == -2.0 * POLICY_DT).all()  # the other environments have no score: they rest


def test_waist_weight_is_the_smaller_idle_weight_and_changes_smoothly():
    run = Run([(1000, 0)])
    weights = []
    for tick in range(100, 401, 10):  # the left's hit from 0.9 to 0.6 s ahead: from idle into approach
        reward = waist_reward(run.play({}, tick), 40)
        idle = reward.phase.segments["idle"][0]
        weight = reward.stats["waist_weight"][0].item()
        assert weight == pytest.approx(min(idle.tolist()))
        assert reward.terms["waist"][0].item() == pytest.approx(-2.0 * POLICY_DT * weight)
        weights.append(weight)
    assert weights[0] == pytest.approx(1.0) and weights[-1] == pytest.approx(0.0)
    assert all(a >= b for a, b in zip(weights, weights[1:]))
    assert max(a - b for a, b in zip(weights, weights[1:])) < 0.5  # no jump


# Stroke quality. The left hand's target has intensity 0.3: 1.85 m/s; the right hand's 0.7: 3.65 m/s.
def stroke(speed, swing, elbow=0.0, tick=1000):
    reward = reward_of(Run([(1000, 0)]).play({tick: [hit(LEFT, 0, speed=speed, swing=swing, angle=0.4, elbow=elbow)]}, tick + 5))
    assert all(torch.isfinite(value).all() for value in list(reward.terms.values()) + list(reward.stats.values()))
    assert torch.allclose(reward.total, sum(reward.terms.values()))
    return reward.terms["stroke_quality"][0].item()


def test_stroke_quality_asks_for_the_wrist_and_the_elbow():
    """`swing` and `elbow` are the parts of the speed that the wrist and the elbow joint made."""
    cfg = RewardCfg()
    assert (cfg.stroke_quality, cfg.stroke_wrist_share, cfg.stroke_elbow_share) == (0.50, 0.3, 0.3)
    assert stroke(1.85, 0.0) == 0  # pushed down by the shoulders
    assert stroke(1.85, 1.85) == pytest.approx(0.25, rel=1e-5)  # the wrist alone: half
    assert stroke(1.85, 0.0, elbow=1.85) == pytest.approx(0.25, rel=1e-5)  # the elbow alone: half
    assert stroke(1.85, 0.925, elbow=0.925) == pytest.approx(0.50, rel=1e-5)  # both
    assert stroke(1.85, 0.555, elbow=0.555) == pytest.approx(0.50, rel=1e-5)  # 30 % each, the rest from the shoulders
    assert stroke(1.85, 0.2775, elbow=0.555) == pytest.approx(0.50 * 0.5 * 1.5, rel=1e-5)  # the wrist 15 %: half its part
    assert stroke(1.85, -0.5, elbow=1.85) == pytest.approx(0.25, rel=1e-5)  # the wrist turning the stick away: no part
    # The rest going up against the wrist (-2 and +3): the share is 3 of 5, not 3 of 1.
    assert stroke(1.0, 3.0) == pytest.approx(0.25 / (1 + (0.85 / 0.5) ** 2), rel=1e-5)
    # Too soft or too hard: little, however it was made.
    assert stroke(0.6, 0.3, elbow=0.3) == pytest.approx(0.50 / (1 + (1.25 / 0.5) ** 2), rel=1e-5)
    # The timing does not count here: `hit` pays for it.
    assert stroke(1.85, 0.925, elbow=0.925, tick=1030) == pytest.approx(0.50, rel=1e-5)


def test_stroke_quality_of_correct_hits_only():
    # A hit that answers no target: nothing, however it was made.
    reward = reward_of(Run([(1000, 0)]).play({500: [hit(LEFT, 3, speed=1.85, swing=0.925, elbow=0.925)]}, 505))
    assert reward.terms["stroke_quality"][0] == 0 and reward.stats["stroke_q"][0] == 0 and reward.terms["wrong"][0] < 0
    # Two correct hits and a wrong one in a policy step: each correct one with its own numbers.
    run = Run([(1000, 0, 3)])
    run.play({1000: [hit(LEFT, 0, speed=1.85, swing=0.925, angle=0.4, elbow=0.925)], 1002: [hit(RIGHT, 5, speed=3.65, swing=3.65)],
              1003: [hit(RIGHT, 3, speed=3.65, swing=1.825, angle=0.6, elbow=1.2)]}, 1010)
    reward = reward_of(run)
    assert reward.terms["stroke_quality"][0].item() == pytest.approx(0.50 + 0.50, rel=1e-5)
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert stats["correct_hits"] == 2 and stats["stroke_q"] == pytest.approx(2.0)
    assert stats["stroke_ratio"] == pytest.approx(0.5 + 0.5, abs=1e-4) and stats["stroke_elbow_ratio"] == pytest.approx(0.5 + 1.2 / 3.65, abs=1e-4)
    assert stats["stroke_wrist_speed"] == pytest.approx(0.925 + 1.825) and stats["stroke_elbow_speed"] == pytest.approx(2.125)
    assert stats["stroke_other_speed"] == pytest.approx(0.625, abs=1e-5)
    assert stats["stroke_angle"] == pytest.approx(1.0)
    # The policy step after: the hits are not paid again.
    run.play({}, 1020)
    reward = reward_of(run)
    assert reward.terms["stroke_quality"][0] == 0 and reward.stats["stroke_angle"][0] == 0
    # A new score for the environment (a reset): what the old hits left is not read.
    run.give(0, [(2000, 0)])
    run.matcher.reset(torch.tensor([0]))
    run.play({2000: [hit(LEFT, 0, speed=1.85)]}, 2005)
    reward = reward_of(run)
    assert reward.stats["correct_hits"][0] == 1 and reward.terms["stroke_quality"][0] == 0 and reward.stats["stroke_wrist_speed"][0] == 0


def test_joint_limit():
    cfg = RewardCfg().background.joint_limit
    assert (cfg.weight, cfg.ratio, cfg.idle) == (-0.50, 0.95, 9.0)
    joints = torch.zeros(N, 9)
    joints[0] = torch.tensor([0.0, 0.5, -0.95, 0.95, 0.975, -0.975, 1.0, -1.0, 1.001])  # 0.975: half way into the last 5 %
    each = -0.50 * POLICY_DT * (0.25 + 0.25 + 1 + 1 + 1.02 ** 2)
    # Both hands play (0.1 s ahead): nothing up to 95 % of the range; at the limit -0.5 per second and joint.
    playing = reward_of(Run([(1000, 0, 1)]).play({}, 900), joints=joints)
    assert playing.terms["joint_limit"][0].item() == pytest.approx(each, rel=1e-3)
    # Both rest: (1 + idle) times that.
    run = Run([(1000, 0)]).play({}, 10)
    reward = reward_of(run, joints=joints)
    assert reward.terms["joint_limit"][0].item() == pytest.approx(10.0 * each, rel=1e-3)
    assert reward.terms["joint_limit"][1:].abs().sum() == 0
    assert reward.stats["joint_near_limit"][0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1] and not reward.stats["joint_near_limit"][1:].any()
    assert torch.allclose(reward.total, sum(reward.terms.values()))
    with pytest.raises(ValueError):
        JointLimitCfg(ratio=1.0)


def test_waist_metrics_per_hand_and_drum():
    # The left stick hits drum 0 with the waist 10 degrees left of the snare.
    tick = 1000
    reward = reward_of(Run([(1000, 0)]).play({tick: [hit(LEFT, 0, speed=1.85)]}, tick + 5),
                       waist=SNARE_ANGLE + math.radians(10.0), waist_vel=0.25)
    m = DRUM_POS.shape[1]
    stats = reward.stats
    assert stats["hand_drum_correct"][0].tolist() == [1.0] + [0.0] * (2 * m - 1)
    assert stats["hand_drum_targets"][0].tolist() == [1.0] + [0.0] * (2 * m - 1)
    assert stats["hit_waist"][0, 0].item() == pytest.approx(math.radians(10.0), abs=1e-5)
    assert stats["hit_waist"][0, 1:].abs().sum() == 0 and stats["hit_waist"][1:].abs().sum() == 0
    assert stats["hit_waist_sq"][0, 0].item() == pytest.approx(math.radians(10.0) ** 2, abs=1e-6)
    # Speed 0.25 rad/s falls into bin 2; at rest or in play by the waist weight w.
    w = stats["waist_weight"][0].item()
    hist = stats["waist_rest_hist"][0] + stats["waist_play_hist"][0]
    assert hist.sum().item() == pytest.approx(1.0) and hist[2].item() == pytest.approx(1.0)
    assert stats["waist_rest_hist"][0, 2].item() == pytest.approx(w)
    assert stats["waist_speed_sq"][0].item() == pytest.approx(0.0625)
    assert stats["waist_play_speed_sq"][0].item() == pytest.approx((1 - w) * 0.0625)


def test_waist_motion():
    run = Run([(1000, 0)]).play({}, 10)
    assert reward_of(run, cfg=RewardCfg(waist=WaistCfg(motion=0.0)), waist_vel=2.0).terms["waist_motion"].abs().max() == 0
    cfg = RewardCfg(waist=WaistCfg(motion=-0.2))
    still, slow, fast = (reward_of(run, cfg=cfg, waist_vel=v).terms["waist_motion"][0].item() for v in (0.0, 1.0, -2.0))
    assert still == 0
    assert slow == pytest.approx(-0.2 * POLICY_DT * 1.0)
    assert fast == pytest.approx(-0.2 * POLICY_DT * 4.0)  # squared, either direction
    # The weight of the waist term: half of it, half the cost.
    half = Run([(1000, 0)]).play({}, 250)  # 0.75 s ahead: halfway from idle into approach
    reward = reward_of(half, cfg=cfg, waist_vel=1.0)
    w = reward.stats["waist_weight"][0].item()
    assert 0.0 < w < 1.0 and reward.terms["waist_motion"][0].item() == pytest.approx(-0.2 * POLICY_DT * w)


# -- phase weights (rewards/phase/schedule.py) -------------------------------------------

def phase_weights(interval, tau, rest=math.inf):
    from drum_robot.rewards.phase.schedule import Schedule, ScheduleCfg
    tau = torch.as_tensor(tau, dtype=torch.float32)
    return Schedule(ScheduleCfg(), 0.5, 5.0, 1, "cpu").weigh(torch.full_like(tau, interval), tau, torch.ones_like(tau),
                                                              torch.full_like(tau, rest))


def test_phase_weights():
    """Idle only after a rest of 8 quarter notes or more, whatever the time; the four
    stroke-side weights add up to 1; the shortest blend is two policy steps."""
    tau = torch.linspace(1.0, -0.03, 1031)
    for T in (8.0, 1.0, 0.5, 0.25, 0.125, 0.0625, math.inf):
        w = phase_weights(T, tau)
        total = w["idle"] + w["approach"] + w["backswing"] + w["downstroke"]
        assert torch.allclose(total, torch.ones_like(total)), T
    w = phase_weights(8.0, [0.9, 0.75, 0.7, 0.24, 0.2, 0.16, 0.12, 0.1, 0.08, 0.0])
    assert w["idle"].tolist()[:3] == pytest.approx([1.0, 0.5, 0.0])
    assert w["approach"].tolist()[3:6] == pytest.approx([1.0, 0.5, 0.0])
    assert w["backswing"][6].item() == pytest.approx(1.0) and w["downstroke"][7].item() == pytest.approx(0.5)
    assert w["downstroke"][9].item() == pytest.approx(1.0)
    # A rest under 8 quarter notes: no idle in between, however long in seconds; the approach
    # from the previous hit on.
    for T, rest in ((1.0, 0.0), (8.0, 7.5)):
        w = phase_weights(T, [0.95, 0.5], rest)
        assert w["idle"].tolist() == [0.0, 0.0] and w["approach"].tolist() == [1.0, 1.0]
    assert phase_weights(4.0, [0.95], 8.0)["idle"].item() == 1.0
    # 62.5 ms apart: T_S = T, blends of 25 ms and 20 ms (min_blend), not shorter.
    w = phase_weights(0.0625, [0.0625, 0.05, 0.0375, 0.0275, 0.0175])
    assert w["approach"][0].item() == pytest.approx(1.0)
    assert w["approach"][1].item() == pytest.approx(0.5) and w["approach"][2].item() == pytest.approx(0.0, abs=1e-6)
    assert w["downstroke"][2].item() == pytest.approx(0.0, abs=1e-6) and w["downstroke"][3].item() == pytest.approx(0.5)
    assert w["downstroke"][4].item() == pytest.approx(1.0)
    # Without a hit: idle only.
    from drum_robot.rewards.phase.schedule import Schedule, ScheduleCfg
    w = Schedule(ScheduleCfg(), 0.5, 5.0, 1, "cpu").weigh(torch.tensor([0.5]), torch.tensor([0.1]), torch.tensor([0.0]), torch.tensor([math.inf]))
    assert (w["idle"].item(), w["approach"].item(), w["backswing"].item(), w["downstroke"].item()) == (1.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("w_idle, effective", [
    ((1.0, 1.0), (1.0, 1.0)),    # both rest
    ((1.0, 0.0), (0.3, 0.0)),    # the left rests, the right plays
    ((0.0, 1.0), (0.0, 0.3)),    # the right rests, the left plays
    ((0.0, 0.0), (0.0, 0.0)),    # both play
    ((1.0, 0.5), (0.65, 0.5)),   # the right on its way from idle to approach
])
def test_effective_idle(w_idle, effective):
    from drum_robot.rewards.phase.schedule import effective_idle
    assert effective_idle(torch.tensor([w_idle]), 0.3)[0].tolist() == pytest.approx(effective)


def test_effective_idle_scale_bounds():
    from drum_robot.rewards.phase.schedule import effective_idle
    w = torch.tensor([[1.0, 0.0], [1.0, 0.5], [0.4, 0.7]])
    assert torch.equal(effective_idle(w, 1.0), w)  # k = 1: as before
    assert effective_idle(w, 0.0)[0].tolist() == [0.0, 0.0]  # k = 0: free while the other plays
    assert ScheduleCfg().single_hand_idle_scale == 0.0
    for k in (-0.1, 1.1):
        with pytest.raises(ValueError):
            ScheduleCfg(single_hand_idle_scale=k)


def test_single_hand_idle_leaves_the_phase_weights_and_the_waist():
    """The left approaches, the right rests (0.6 s ahead): the right's idle penalty is 0.3 of the
    whole, with k = 0 none, with k = 1 the whole; the phase weights and the waist do not change."""
    run = Run([(1000, 0)]).play({}, 400)
    tip = [0.15, -0.04, 0.10]  # the right 2 cm outside its free sphere
    out = {}
    for k in (0.0, 0.3, 1.0):
        cfg = RewardCfg(phase=ScheduleCfg(single_hand_idle_scale=k))
        reward = reward_of(run, cfg=cfg, right=tip, waist=SNARE_ANGLE + 1.0)
        seg = reward.phase.segments
        assert seg["idle"][0].tolist() == [0.0, 1.0] and seg["idle_effective"][0].tolist() == pytest.approx([0.0, k])
        assert reward.stats["idle_steps_right"][0].item() == 1.0  # the metrics keep the phase weight
        assert reward.terms["waist"][0].item() == 0.0  # a hand plays: the waist is free
        out[k] = reward.stats["phase_idle"][0].item()
    assert out[0.0] == pytest.approx(0.0, abs=1e-9)
    assert out[0.3] == pytest.approx(0.3 * out[1.0]) and out[1.0] == pytest.approx(-0.5 * 10.0 * POLICY_DT * 0.02)


def test_phase_weights_apply_to_idle_approach_and_strike():
    """w_strike = a * the 60 to 10 ms weight; the metrics log all five."""
    steps = Steps([(1000, 0)])
    stats = steps.step(965, left=over(0))
    assert stats["phase_strike"] == pytest.approx(HAND) and stats["weight_strike"] == pytest.approx(1.0)
    assert stats["weight_downstroke"] == pytest.approx(1.0) and stats["weight_idle"] == pytest.approx(1.0)  # the right hand idles


def test_interval_and_the_stroke_window_start():
    """T from the previous hit's scheduled tick (Score.interval); tracked from T_S, or at once when
    T <= stroke_time, also after an early hit."""
    steps = Steps([(1000, 0), (1500, 0), (1625, 0)])
    window, interval = steps.reward.phase.window, steps.run.score.interval
    steps.step(900)
    assert interval[0, 0].item() == math.inf and window.start[0, 0].item() == pytest.approx(0.24)  # the first hit: T infinite
    steps.step(1010, hits={1000: [hit(LEFT, 0)]})
    assert interval[0, 0].item() == pytest.approx(0.5) and window.start[0, 0].item() == pytest.approx(0.24)
    steps.step(1480, hits={1470: [hit(LEFT, 0)]})  # 30 ms early: the next hit 145 ms ahead, T 125 ms
    assert interval[0, 0].item() == pytest.approx(0.125)
    assert window.start[0, 0].item() == math.inf and window.tick[0, 0] == 1625


def test_approach_round_trips_pay_nothing():
    """Potential-based: going out and coming back pays about nothing, whenever it happens (only the
    gamma of each step is left), and reaching the drum pays the same early or late."""
    r = 0.5 * 10.0

    def total(path):
        steps = Steps([(2000, 0)])
        return sum(steps.step(tick, left=sphere(0, up))["phase_approach"] for tick, up in path)

    ticks = range(1210, 1400, 10)
    inside = [(t, 0.0) for t in ticks]
    out_low_back_high = [(t, 0.0 if t < 1220 or t >= 1300 else 0.36) for t in ticks]
    in_low_out_high = [(t, 0.36 if t < 1220 or t >= 1300 else 0.0) for t in ticks]
    early = [(t, 0.36 if t < 1220 else 0.0) for t in ticks]
    late = [(t, 0.36 if t < 1300 else 0.0) for t in ticks]
    assert total(inside) == 0
    small = 0.05 * r * 0.3  # the gamma terms of 8 steps 0.3 m out
    assert abs(total(out_low_back_high)) < small
    # In, then out to 0.3 m for the last steps (a = 1): that end costs r * 0.3, whenever the trip.
    assert total(in_low_out_high) == pytest.approx(-r * 0.3, abs=2 * small)
    assert total(early) == pytest.approx(total(late), abs=small)


# -- backswing and downstroke (rewards/phase/backswing.py, downstroke.py) -------------

def stroke_window(intensity=0.5, time=0.15, active=False, start=0.2):
    """A window for the left hand of environment 0 on drum 0 (flat, at the origin, R 0.2 m),
    its hit `time` ahead at the start of the step, tracked from `start` before it. The other
    hands have no window."""
    from drum_robot.rewards.common import StrokeWindow
    win = StrokeWindow(N, "cpu")
    win.drum[0, 0], win.tick[0, 0], win.pad[0, 0] = 0, 1000, True
    win.intensity[0, 0], win.time[0, 0], win.active[0, 0] = intensity, time, active
    win.start.fill_(start)
    return win


def stroke_samples(win, heights, x=0.0, down=None, onset=None):
    """The window's samples of one policy step: the left tip of environment 0 at these tip-centre
    heights above the contact height [m], at x over the drum, moving down at `down` [m/s]."""
    from drum_robot.rewards.common import CONTACT_HEIGHT
    pos = torch.tensor(FAR).repeat(D, N, 2, 1)
    vel = torch.zeros(D, N, 2, 3)
    pos[:, 0, 0] = torch.tensor([[x, 0.0, h + CONTACT_HEIGHT] for h in heights])
    if down is not None:
        vel[:, 0, 0, 2] = -torch.tensor(down)
    touch = torch.zeros(D, N, 2, dtype=torch.bool)
    if onset is not None:
        touch[onset, 0, 0] = True
    return win.samples(DT, pos, vel, touch, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS)


def test_backswing_height_range():
    """h_low = 0.1 I, h_high = 0.05 + 0.1 I [m]; Q rises to h_low, is 1 in the range and falls above it."""
    from drum_robot.rewards.phase.backswing import Backswing, BackswingCfg
    back = Backswing(BackswingCfg(), 1, "cpu")
    low, high = back.bounds(torch.tensor([0.5, 0.625, 0.75, 0.875, 1.0]))
    assert torch.allclose(low, torch.tensor([0.05, 0.0625, 0.075, 0.0875, 0.10]))
    assert torch.allclose(high, torch.tensor([0.10, 0.1125, 0.125, 0.1375, 0.15]))
    h = torch.tensor([-0.02, 0.0, 0.025, 0.05, 0.08, 0.10, 0.15, 0.20])
    q = back.quality(h, torch.tensor(0.5))
    assert torch.allclose(q, torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 0.5, 0.2]))
    # Intensity 0: h_low is 0, so 1 from the head up to h_high, and still falling above it.
    q0 = back.quality(torch.tensor([-0.01, 0.0, 0.05, 0.10]), torch.tensor(0.0))
    assert torch.allclose(q0, torch.tensor([1.0, 1.0, 1.0, 0.5]))
    for bad in (dict(sigma_h=0.0), dict(high_at_zero=0.0), dict(low_per_intensity=0.2)):
        with pytest.raises(ValueError):
            BackswingCfg(**bad)
    cfg = RewardCfg()
    assert (cfg.phase.r_backswing, cfg.phase.r_downstroke) == (0.15, 0.3) and cfg.phase.downstroke.eta_ref == 0.95


def test_backswing_pays_progress_of_the_highest_point():
    from drum_robot.rewards.phase.backswing import Backswing, BackswingCfg
    win, back = stroke_window(0.5), Backswing(BackswingCfg(), N, "cpu")
    # Up from 2 cm to 8 cm: Q from 0.4 to 1.
    s = stroke_samples(win, torch.linspace(0.02, 0.08, D).tolist())
    step = back.progress(s, win.intensity)
    assert step[0, 0].item() == pytest.approx(0.6) and step[1:].abs().sum() == 0 and step[0, 1] == 0
    assert back.start_height[0, 0].item() == pytest.approx(0.02) and not back.start_in_range[0, 0]
    # Down and up again below the highest point: nothing.
    s = stroke_samples(win, [0.06, 0.04, 0.03, 0.04, 0.05, 0.06, 0.07, 0.07, 0.06, 0.05])
    assert back.progress(s, win.intensity)[0, 0] == 0
    # Past h_high (10 cm) to 15 cm: Q from 1 to 0.5.
    s = stroke_samples(win, [0.10, 0.12, 0.15, 0.15, 0.14, 0.10, 0.08, 0.06, 0.04, 0.02])
    assert back.progress(s, win.intensity)[0, 0].item() == pytest.approx(-0.5)
    assert back.paid[0, 0].item() == pytest.approx(0.1) and back.q[0, 0].item() == pytest.approx(0.5)
    assert back.apex_time[0, 0].item() == pytest.approx(0.15 - 3 * DT)  # the step's samples start at 0.15 s


def test_backswing_start_above_or_within_the_range():
    from drum_robot.rewards.phase.backswing import Backswing, BackswingCfg
    # Starting at 15 cm (above 10 cm): Q(0.15) - 1 at once.
    win, back = stroke_window(0.5), Backswing(BackswingCfg(), N, "cpu")
    step = back.progress(stroke_samples(win, [0.15] * D), win.intensity)
    assert step[0, 0].item() == pytest.approx(-0.5)
    # Starting within the range: nothing to pay, and the metric says so.
    win, back = stroke_window(0.5), Backswing(BackswingCfg(), N, "cpu")
    step = back.progress(stroke_samples(win, [0.07] * D), win.intensity)
    assert step[0, 0] == 0 and back.start_in_range[0, 0]


def test_stroke_window_tracks_over_the_pad_in_time_before_contact():
    from drum_robot.rewards.common import CONTACT_HEIGHT
    # Not over the pad (x 0.3 m, R 0.2 m): not tracked, whatever the height.
    win = stroke_window()
    s = stroke_samples(win, [0.3] * D, x=0.3)
    assert not s.use.any() and not win.active.any()
    # Over it from the 4th sample: tracking starts there, at that height.
    win = stroke_window()
    pos_x = [0.3, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    heights = [0.3, 0.3, 0.3, 0.05, 0.06, 0.07, 0.08, 0.08, 0.08, 0.08]
    pos = torch.tensor(FAR).repeat(D, N, 2, 1)
    pos[:, 0, 0] = torch.tensor([[x, 0.0, h + CONTACT_HEIGHT] for x, h in zip(pos_x, heights)])
    s = win.samples(DT, pos, torch.zeros(D, N, 2, 3), torch.zeros(D, N, 2, dtype=torch.bool), DRUM_POS, DRUM_NORMAL, DRUM_RADIUS)
    assert s.use[:, 0, 0].tolist() == [False] * 3 + [True] * 7 and s.started[0, 0] and s.first[0, 0] == 3
    assert win.height_max[0, 0].item() == pytest.approx(0.08) and win.active[0, 0]
    # Too early: the hit 0.3 s ahead, before the window's start (0.2 s).
    win = stroke_window(time=0.3)
    assert not stroke_samples(win, [0.05] * D).use.any()
    # After a tip contact in the step: the contact sample and the later ones do not count.
    win = stroke_window()
    s = stroke_samples(win, [0.05] * D, onset=6)
    assert s.use[:, 0, 0].tolist() == [True] * 6 + [False] * 4


def test_downstroke_keeps_the_speed_to_the_contact():
    """eta = v_contact / v_peak; Q_down = clip(eta / 0.95, 0, 1)."""
    from drum_robot.rewards.phase.downstroke import Downstroke, DownstrokeCfg
    win, down = stroke_window(active=True), Downstroke(DownstrokeCfg(), N, "cpu")
    win.height_max[0, 0] = 0.12
    # Coming down from 12 cm, up to 6 m/s and back to 5 m/s before the contact.
    s = stroke_samples(win, [0.11, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02],
                       down=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.8, 5.5, 5.2, 5.0])
    down.track(s)
    assert down.peak[0, 0].item() == pytest.approx(6.0) and down.peak_time[0, 0].item() == pytest.approx(0.15 - 6 * DT)
    q, eta, peak, peak_time = down.quality(torch.tensor([[5.0, 0.0]]).repeat(N, 1))
    assert eta[0, 0].item() == pytest.approx(5.0 / 6.001) and q[0, 0].item() == pytest.approx(5.0 / 6.001 / 0.95)
    assert peak[0, 0].item() == pytest.approx(6.0) and peak_time[0, 0].item() == pytest.approx(0.15 - 6 * DT)  # the tracked peak
    assert down.faster[0, 0] == 5 and down.slower[0, 0] == 4 and down.moving[0, 0] == 9
    # The table of the design: contact 5 m/s against a peak of 5.0, 5.2, 6.0 and 8.0 m/s.
    for top, expected in ((5.0, 1.0), (5.2, 1.0), (6.0, 0.877), (8.0, 0.658)):
        down.peak[0, 0] = top
        assert down.quality(torch.full((N, 2), 5.0))[0][0, 0].item() == pytest.approx(expected, abs=2e-3)
    # The contact speed counts as a peak: faster at the contact than seen before is eta 1, and
    # the peak is then at the last sample before the contact (the 10th: 0.15 s - 10 physics steps).
    down.peak[0, 0] = 3.0
    q, _, peak, peak_time = down.quality(torch.full((N, 2), 5.0))
    assert q[0, 0].item() == pytest.approx(1.0) and peak[0, 0].item() == pytest.approx(5.0)
    assert peak_time[0, 0].item() == pytest.approx(0.15 - 10 * DT)


def test_downstroke_peak_time_at_the_contact_sample():
    """Tracked up to 4.7 m/s 5 physics steps before the contact, then 5.0 m/s read at the contact:
    the peak time is that of the last sample before the contact, also when the contact is in
    the first physics step of the next policy step."""
    from drum_robot.rewards.phase.downstroke import Downstroke, DownstrokeCfg
    win, down = stroke_window(active=True), Downstroke(DownstrokeCfg(), N, "cpu")
    win.height_max[0, 0] = 0.12
    s = stroke_samples(win, [0.11, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02],
                       down=[3.0, 3.5, 4.0, 4.5, 4.7, 4.6, 4.6, 4.6, 4.6, 4.6])
    down.track(s)
    assert down.peak_time[0, 0].item() == pytest.approx(0.15 - 5 * DT)
    win.time[0, 0] = 0.15 - 10 * DT  # next policy step: the contact at its first physics step
    down.track(stroke_samples(win, [0.01] + [0.0] * 9, down=[9.0] * D, onset=0))
    _, _, peak, peak_time = down.quality(torch.full((N, 2), 5.0))
    assert peak[0, 0].item() == pytest.approx(5.0) and peak_time[0, 0].item() == pytest.approx(0.15 - 10 * DT)


def test_downstroke_starts_again_at_a_new_apex_and_ignores_the_impact():
    from drum_robot.rewards.phase.downstroke import Downstroke, DownstrokeCfg
    win, down = stroke_window(active=True), Downstroke(DownstrokeCfg(), N, "cpu")
    win.height_max[0, 0] = 0.10
    # Down fast, then up past the old highest point (a new apex at the 8th sample), then down slowly.
    s = stroke_samples(win, [0.09, 0.07, 0.05, 0.06, 0.08, 0.10, 0.11, 0.12, 0.11, 0.10],
                       down=[3.0, 4.0, 4.0, -1.0, -2.0, -2.0, -1.0, 0.0, 1.0, 1.5])
    down.track(s)
    assert down.peak[0, 0].item() == pytest.approx(1.5)  # the 4 m/s before the new apex does not count
    # A contact at the 3rd sample: the bounce after it (8 m/s) does not count.
    win, down = stroke_window(active=True), Downstroke(DownstrokeCfg(), N, "cpu")
    win.height_max[0, 0] = 0.10
    s = stroke_samples(win, [0.05, 0.02, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
                       down=[2.0, 3.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0], onset=2)
    down.track(s)
    assert down.peak[0, 0].item() == pytest.approx(3.0)


def test_new_hit_starts_a_new_stroke_window():
    from drum_robot.rewards.phase.backswing import Backswing, BackswingCfg
    from drum_robot.rewards.common import Aim
    win, back = stroke_window(0.5), Backswing(BackswingCfg(), N, "cpu")
    back.progress(stroke_samples(win, torch.linspace(0.02, 0.08, D).tolist()), win.intensity)
    assert win.active[0, 0]
    zeros = torch.zeros(N, 2)
    aim = Aim(drum=torch.zeros(N, 2, dtype=torch.long), has_hit=torch.ones(N, 2, dtype=torch.bool), time=torch.full((N, 2), 0.3),
              radius=zeros, cymbal=torch.zeros(N, 2, dtype=torch.bool), side=torch.zeros(N, 2, 3),
              to_centre=torch.zeros(N, 2, 3), normal=torch.zeros(N, 2, 3), toward=torch.zeros(N, 2, 3),
              tick=torch.full((N, 2), 1000, dtype=torch.long), interval=torch.full((N, 2), math.inf),
              rest=torch.full((N, 2), math.inf))
    new = win.advance(aim, torch.full((N, 2), 0.5), torch.full((N, 2), 0.2))
    assert not new[0, 0] and win.active[0, 0]  # the same hit: the window goes on
    aim.tick[0, 0] = 1100
    new = win.advance(aim, torch.full((N, 2), 0.5), torch.full((N, 2), 0.2))
    back.clear(new)
    assert new[0, 0] and not win.active[0, 0] and back.paid[0, 0] == 0 and back.q[0, 0] == 0


def test_stroke_terms_are_in_the_reward():
    """r_phase holds both, and the metrics are there, zero without a correct hit on a pad."""
    reward = reward_of(Run([(1000, 0)]).play({}, 900), left=over(0))
    for name in ("phase_backswing", "phase_downstroke", "stroke_hits", "stroke_back_h", "stroke_down_eta"):
        assert reward.stats[name].shape == (N,) and reward.stats[name].abs().sum() == 0, name
    assert reward.stats["stroke_hits_bin"].shape == (N, 5)


def test_waist_face_turns_the_waist_to_the_next_drum_or_between_the_hands():
    from types import SimpleNamespace
    from drum_robot.rewards.waist import Waist, WaistCfg, face_angles
    # Drums straight ahead, 40 deg to the right (-) and 40 deg to the left (+).
    xy = torch.tensor([[0.0, 1.0], [math.sin(math.radians(40.0)), math.cos(math.radians(40.0))],
                       [-math.sin(math.radians(40.0)), math.cos(math.radians(40.0))]])
    angles = face_angles(xy)
    assert angles.tolist() == pytest.approx([0.0, math.radians(-40.0), math.radians(40.0)], abs=1e-6)
    w = Waist(WaistCfg(face=-2.0), 0.0, angles)

    def face(drums, times, waist_deg, has=(True, True)):
        n = len(waist_deg)
        aim = SimpleNamespace(drum=torch.tensor([drums] * n), has_hit=torch.tensor([has] * n), time=torch.tensor([times] * n))
        terms, stats = {}, {"waist_rest_hist": torch.zeros(n, 51), "waist_play_hist": torch.zeros(n, 51),
                            "hit_waist": torch.zeros(n, 6), "hit_waist_sq": torch.zeros(n, 6)}
        w.compute(torch.zeros(n, 2), torch.tensor(waist_deg).deg2rad(), torch.zeros(n), 0.02, terms, stats, aim=aim)
        return terms["waist_face"].tolist(), stats["waist_face_weight"].tolist()

    def g(deg):  # growing cost, scale 15 deg
        return math.sqrt(1.0 + (deg / 15.0) ** 2) - 1.0

    # Only the right hand plays (0.5 s, drum at -40): target -40, 3 deg allowed.
    cost, strength = face([2, 1], [0.9, 0.5], [-40.0, -38.0, -20.0, 0.0, 40.0], has=(False, True))
    assert cost[0] == 0 and cost[1] == 0 and strength[0] == pytest.approx(1.0)
    assert cost[2] == pytest.approx(-2.0 * 0.02 * g(17.0), rel=1e-4)
    assert cost[3] == pytest.approx(-2.0 * 0.02 * g(37.0), rel=1e-4)
    assert cost[4] < cost[3] < cost[2]  # keeps growing
    # The other hand's next hit beyond face_pair (2.5 s): the first hit's drum alone. The left first: +40.
    cost, _ = face([2, 1], [0.3, 3.0], [40.0, 0.0])
    assert cost[0] == 0 and cost[1] == pytest.approx(-2.0 * 0.02 * g(37.0), rel=1e-4)
    # Both hands play (next hits 0.3 s and 2.0 s): between their drums, (+40 - 40) / 2 = 0; (0 + 40) / 2 = +20.
    cost, _ = face([2, 1], [0.3, 2.0], [0.0, 2.0, 30.0])
    assert cost[0] == 0 and cost[1] == 0 and cost[2] == pytest.approx(-2.0 * 0.02 * g(27.0), rel=1e-4)
    cost, _ = face([2, 0], [1.0, 0.25], [20.0, -10.0])
    assert cost[0] == 0 and cost[1] == pytest.approx(-2.0 * 0.02 * g(27.0), rel=1e-4)
    # A hand without a hit does not count; the hit 1.35 s ahead: not yet (window 1.3 s, blend 0.1 s); 1.25 s: half way.
    cost, _ = face([2, 1], [0.1, 0.5], [0.0], has=(False, True))
    assert cost[0] == pytest.approx(-2.0 * 0.02 * g(37.0), rel=1e-4)
    cost, strength = face([0, 1], [5.0, 1.35], [0.0], has=(False, True))
    assert cost[0] == 0 and strength[0] == 0
    _, strength = face([0, 1], [5.0, 1.25], [0.0], has=(False, True))
    assert strength[0] == pytest.approx(0.5, abs=1e-5)
    # No hit at all, or no drum angles: no guide.
    cost, _ = face([1, 2], [0.5, 0.5], [0.0], has=(False, False))
    assert cost[0] == 0
    n = 1
    aim = SimpleNamespace(drum=torch.tensor([[1, 1]]), has_hit=torch.ones(1, 2, dtype=torch.bool), time=torch.full((1, 2), 0.5))
    terms, stats = {}, {"waist_rest_hist": torch.zeros(n, 51), "waist_play_hist": torch.zeros(n, 51),
                        "hit_waist": torch.zeros(n, 6), "hit_waist_sq": torch.zeros(n, 6)}
    Waist(WaistCfg(face=-2.0), 0.0).compute(torch.zeros(n, 2), torch.zeros(n), torch.zeros(n), 0.02, terms, stats, aim=aim)
    assert torch.all(terms["waist_face"] == 0)
    with pytest.raises(ValueError):
        WaistCfg(face=1.0)


def test_arm_comfort_is_a_faint_cost_outside_the_shoulder_ranges():
    import math
    from drum_robot.rewards.background import ArmComfortCfg, Background, BackgroundCfg
    from drum_robot.rewards.background.arm_comfort import COMFORT_DEG
    names = ["waist_joint", "left_shoulder_1", "left_shoulder_2", "right_shoulder_1", "right_shoulder_2"]
    limits = torch.tensor([[-90.0, 90.0], [-180.0, -30.0], [-60.0, 90.0], [-150.0, 0.0], [-90.0, 60.0]]).deg2rad()
    hands = torch.tensor([[False, True, True, False, False], [False, False, False, True, True]])
    background = Background(BackgroundCfg(), hands, names, limits)

    def cost(degrees):
        angle = torch.tensor([degrees]).deg2rad()
        pos = 2.0 * (angle - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.0
        terms, stats = {}, {}
        background.arm_comfort.compute(pos, 0.1, terms, stats)
        return terms["arm_comfort"][0].item(), stats["comfort_inside"][0].tolist()

    assert ArmComfortCfg().weight == -0.01 and COMFORT_DEG["left_shoulder_2"] == (-15.0, 50.0)
    # The start pose and the edges of every range: nothing; the waist is not counted.
    assert cost([80.0, -90.0, 0.0, -90.0, 0.0]) == (0.0, [0.0, 1.0, 1.0, 1.0, 1.0])
    assert cost([0.0, -50.0, 50.0, -130.0, -50.0])[0] == pytest.approx(0.0, abs=1e-9)
    # Left shoulder_2 15 deg past its range (scale 15): half of the most, -0.01 * 0.1 * 0.5.
    value, inside = cost([0.0, -90.0, 65.0, -90.0, 0.0])
    assert value == pytest.approx(-0.0005, rel=1e-4) and inside == [0.0, 1.0, 0.0, 1.0, 1.0]
    # All four at their joint limits: never beyond |weight| * dt per joint.
    value, _ = cost([0.0, -180.0, 90.0, 0.0, 60.0])
    assert -0.004 < value < -0.002
    # Without joint names: no cost.
    terms, stats = {}, {}
    Background(BackgroundCfg(), hands).arm_comfort.compute(torch.zeros(2, 5), 0.1, terms, stats)
    assert terms["arm_comfort"].abs().sum() == 0 and math.isclose(stats["comfort_inside"].sum().item(), 0.0)
    with pytest.raises(ValueError):
        ArmComfortCfg(weight=0.01)


def test_energy_prices_follow_the_wanted_shares():
    from drum_robot.rewards.background import Background, BackgroundCfg, EnergyCfg
    names = ["waist_joint", "left_shoulder_1", "left_shoulder_2", "left_elbow", "left_wrist",
             "right_shoulder_1", "right_shoulder_2", "right_elbow", "right_wrist"]
    hands = torch.tensor([[False, True, True, True, True, False, False, False, False],
                          [False, False, False, False, False, True, True, True, True]])
    segments = {s: torch.zeros(1, 2) for s in ("idle", "approach", "stroke")}

    def energy(cfg, work):
        terms, stats = {}, {}
        Background(BackgroundCfg(energy=cfg), hands, names).energy.compute(
            torch.tensor([work]), torch.zeros(1, 9), segments, hands, 0.01, terms, stats)
        return terms["energy"].item()

    work = [1.0] * 9
    assert energy(EnergyCfg(), work) == pytest.approx(-0.015 * 9)  # no shares: all cost 1
    cfg = EnergyCfg(share_waist=0.4, share_shoulder=0.05, share_elbow=0.15, share_wrist=0.1)
    raw = [1 / 0.4] + [1 / 0.025, 1 / 0.025, 1 / 0.15, 1 / 0.1] * 2
    price = [r / (sum(raw) / 9) for r in raw]  # mean 1
    assert energy(cfg, work) == pytest.approx(-0.015 * 9)
    assert energy(cfg, [1.0] + [0.0] * 8) == pytest.approx(-0.015 * price[0])
    assert price[0] < price[3] < price[4] < price[1]  # waist cheapest, shoulder dearest
    # Work split as wanted costs less than the same work all in the shoulders.
    wanted = [0.4, 0.025, 0.025, 0.15, 0.1, 0.025, 0.025, 0.15, 0.1]
    shoulders = [0.0, 0.25, 0.25, 0.0, 0.0, 0.25, 0.25, 0.0, 0.0]
    assert energy(cfg, wanted) > energy(cfg, shoulders)
    with pytest.raises(ValueError):
        EnergyCfg(share_waist=0.4, share_shoulder=0.1, share_elbow=0.15, share_wrist=0.1)  # sums to 1.1
    with pytest.raises(ValueError):
        EnergyCfg(share_waist=1.0)  # the others 0


def test_waist_lead_says_whether_the_waist_turned_before_the_tip_came_half_way():
    import math
    from types import SimpleNamespace
    from drum_robot.rewards.waist_lead import WaistLead
    lead = WaistLead(1, 8, "cpu")

    def step(theta_deg, distance, tick, drum, struck=False):
        aim = SimpleNamespace(has_hit=torch.tensor([[tick >= 0, False]]), tick=torch.tensor([[tick, -1]]),
                              drum=torch.tensor([[drum, 0]]), to_centre=torch.tensor([[[distance, 0.0, 0.0], [1.0, 0.0, 0.0]]]))
        hit = torch.zeros(1, 1, 2, dtype=torch.bool)
        hit[0, 0, 0] = struck
        stats = {}
        lead.compute(aim, hit, torch.tensor([math.radians(theta_deg)]), stats)
        return stats

    # Target tick 100 on drum 5: the waist turns 20 of its 40 deg by the time the tip is half way.
    step(0.0, 0.6, 100, 5)
    step(10.0, 0.4, 100, 5)
    step(20.0, 0.3, 100, 5)  # half way (0.3 of 0.6)
    step(35.0, 0.1, 100, 5)
    stats = step(40.0, 0.5, 200, 2, struck=True)  # hit on tick 100; the next target is tick 200
    assert stats["waist_lead_hits"][0, 5].item() == 1 and stats["waist_lead"][0, 5].item() == pytest.approx(0.5)
    assert stats["waist_lead_turn"][0, 5].item() == pytest.approx(math.radians(40.0))
    # Next hit with the waist turning less than 5 deg: not counted.
    step(41.0, 0.2, 200, 2)
    stats = step(42.0, 0.5, 300, 2, struck=True)
    assert stats["waist_lead_hits"].sum() == 0


def test_shoulder_weights_give_a_growing_cost_to_their_joints_only():
    import math
    from drum_robot.rewards.background import ArmComfortCfg, Background, BackgroundCfg
    names = ["waist_joint", "left_shoulder_1", "left_shoulder_2", "right_shoulder_1", "right_shoulder_2"]
    limits = torch.tensor([[-90.0, 90.0], [-180.0, -30.0], [-60.0, 90.0], [-150.0, 0.0], [-90.0, 60.0]]).deg2rad()
    hands = torch.tensor([[False, True, True, False, False], [False, False, False, True, True]])

    def cost(cfg, degrees):
        angle = torch.tensor([degrees]).deg2rad()
        pos = 2.0 * (angle - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.0
        terms, stats = {}, {}
        Background(BackgroundCfg(arm_comfort=cfg), hands, names, limits).arm_comfort.compute(pos, 0.1, terms, stats)
        return terms["arm_comfort"][0].item()

    strong = ArmComfortCfg(shoulder_1_weight=-0.1)
    growing = lambda e: math.sqrt(1.0 + (e / 15.0) ** 2) - 1.0
    # Left shoulder_1 30 and 60 deg out (range -105 .. -50): -0.1 * 0.1 * Q(e), still growing.
    assert cost(strong, [0.0, -20.0, 0.0, -90.0, 0.0]) == pytest.approx(-0.01 * growing(30.0), rel=1e-4)
    assert cost(strong, [0.0, 10.0, 0.0, -90.0, 0.0]) == pytest.approx(-0.01 * growing(60.0), rel=1e-4)
    # shoulder_2 keeps the faint saturating cost: 15 deg out, -0.01 * 0.1 * 0.5.
    assert cost(strong, [0.0, -90.0, 65.0, -90.0, 0.0]) == pytest.approx(-0.0005, rel=1e-4)
    # Both: shoulder_2 grows too.
    both = ArmComfortCfg(shoulder_1_weight=-0.1, shoulder_2_weight=-0.05)
    assert cost(both, [0.0, -90.0, 80.0, -90.0, 0.0]) == pytest.approx(-0.005 * growing(30.0), rel=1e-4)
    with pytest.raises(ValueError):
        ArmComfortCfg(shoulder_2_weight=0.1)


def test_elbow_weight_gives_a_growing_cost_outside_60_to_110_deg():
    import math
    from drum_robot.rewards.background import ArmComfortCfg, Background, BackgroundCfg
    names = ["waist_joint", "left_elbow", "right_elbow"]
    limits = torch.tensor([[-90.0, 90.0], [10.0, 140.0], [-140.0, -10.0]]).deg2rad()
    hands = torch.tensor([[False, True, False], [False, False, True]])

    def cost(cfg, degrees):
        angle = torch.tensor([degrees]).deg2rad()
        pos = 2.0 * (angle - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.0
        terms, stats = {}, {}
        Background(BackgroundCfg(arm_comfort=cfg), hands, names, limits).arm_comfort.compute(pos, 0.1, terms, stats)
        return terms["arm_comfort"][0].item(), stats["comfort_inside"][0].tolist()

    growing = lambda e: math.sqrt(1.0 + (e / 15.0) ** 2) - 1.0
    elbows = ArmComfortCfg(elbow_weight=-0.5)
    c, inside = cost(elbows, [0.0, 90.0, -90.0])
    assert c == 0 and inside == [0.0, 1.0, 1.0]
    # Left 20 deg (40 deg too straight), right -125 (15 deg too bent).
    c, inside = cost(elbows, [0.0, 20.0, -125.0])
    assert c == pytest.approx(-0.05 * (growing(40.0) + growing(15.0)), rel=1e-4) and inside == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        ArmComfortCfg(elbow_weight=0.5)
