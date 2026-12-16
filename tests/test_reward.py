"""Tests of the reward, with made-up hits and tip positions. They do not need the simulator.

    pytest tests/test_reward.py
"""

import math

import pytest
import torch

from drum_robot.rewards.reward import Reward
from drum_robot.rewards.waist import waist_modes
from drum_robot.rewards.reward_cfg import RewardCfg
from test_hit_matcher import DT, LEFT, N, RIGHT, Run, hit

POLICY_DT = 0.01
D = 10  # physics steps per policy step
# Made-up drums: drum m lies flat with its centre at x = m [m].
DRUM_POS = torch.zeros(N, 8, 3)
DRUM_POS[:, :, 0] = torch.arange(8.0)
DRUM_NORMAL = torch.tensor([0.0, 0.0, 1.0]).repeat(8, 1)
DRUM_RADIUS = torch.full((8,), 0.2)  # the ready cylinder: 0.15 m around the axis, 0.05 to 0.20 m up
FAR = [500.0, 0.0, 0.0]
# Made-up waist modes: angle of the waist joint per mode, and the drums that ask for 1 and 2.
ANGLES = torch.tensor([0.3, -0.1, -0.3])
MODES = torch.zeros(2, 8, dtype=torch.long)
MODES[0, 3], MODES[0, 4], MODES[1, 5], MODES[1, 6] = 1, 2, 1, 2
# Joints of the action: the waist, then left and right in turn, as in the robot.
# The waist 1 m behind drum 0 (the snare here): the idle zones lie at x = -/+0.08 m, 0.06 m wide, 0.08 to 0.20 m up.
WAIST_POS = torch.tensor([0.0, -1.0, 0.0]).repeat(N, 1)
HAND_JOINTS = torch.tensor([[j % 2 == 1 for j in range(9)], [j > 0 and j % 2 == 0 for j in range(9)]])


def reward_of(run, left=FAR, right=FAR, resting=None, actions=None, last_actions=None, cfg=None, waist=0.3, joints=None, waist_vel=0.0, work=None, limited=None, stick_near=None, bad_contact=None,
              drum_names=None):
    """Reward for the policy step `run` just played; tips of environment 0 at left and right.
    waist: angle of the waist joint [rad]; 0.3 is the angle of mode 0."""
    reward = Reward(cfg or RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, ANGLES, MODES, HAND_JOINTS, 0, WAIST_POS, DT, POLICY_DT,
                    drum_names=drum_names)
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
    assert reward.terms["hit"][1:].abs().sum() == 0 and reward.total[0].item() == pytest.approx(2.0)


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
    assert reward.terms["missed"][0].item() == pytest.approx(-2.0) and reward.total[0].item() == pytest.approx(-2.0)


HAND = 0.5 * 2.0 * POLICY_DT  # the most one hand can earn in a policy step: 0.01


def proximity(run, **tips):
    return reward_of(run, **tips).terms["proximity"][0].item()


def over(drum, x=0.0, y=0.0, z=0.1):
    """A tip position relative to the centre of a drum's surface."""
    return [drum + x, y, z]


def test_proximity_is_full_anywhere_in_the_ready_cylinder():
    assert RewardCfg().proximity == 2.0
    run = Run([(1000, 0)]).play({}, 10)  # the left hand's hit on drum 0, 0.99 s ahead
    for tip in (over(0), over(0, z=0.05), over(0, z=0.20), over(0, x=0.15), over(0, x=0.09, y=-0.12, z=0.13)):
        assert proximity(run, left=tip) == pytest.approx(HAND)
    assert proximity(run, right=over(0)) < HAND / 100  # the right hand has no hit: nothing for it
    reward = reward_of(run, left=over(0))
    assert reward.terms["proximity"][1:].abs().sum() == 0  # environments without a score
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert (stats["ready_steps_left"], stats["ready_left"], stats["ready_steps_right"], stats["ready_right"]) == (1, 1, 0, 0)
    assert stats["proximity_left"] == pytest.approx(1.0) and stats["proximity_right"] == 0
    assert stats["ready_height_error"] == 0 and stats["ready_radius_error"] == 0


def test_proximity_falls_off_outside_the_cylinder():
    run = Run([(1000, 0)]).play({}, 10)
    # One sigma out, in height (0.08 m) or in radius (0.10 m): half.
    assert proximity(run, left=over(0, z=0.28)) == pytest.approx(HAND / 2)
    assert proximity(run, left=over(0, x=0.25)) == pytest.approx(HAND / 2)
    assert proximity(run, left=over(0, x=0.25, z=0.28)) == pytest.approx(HAND / 3)
    # On the surface: 0.05 m below the cylinder.
    assert proximity(run, left=over(0, z=0.0)) == pytest.approx(HAND / (1 + (0.05 / 0.08) ** 2))
    stats = {name: value[0].tolist() for name, value in reward_of(run, left=over(0, x=0.25, z=0.0)).stats.items()}
    assert stats["ready_left"] == 0 and stats["ready_steps_left"] == 1
    assert stats["ready_height_error"] == pytest.approx(0.05) and stats["ready_radius_error"] == pytest.approx(0.10)
    # Long tails: as far off as the start pose is from the snare (0.63 m up, 0.21 m aside)
    # the reward is 3 % of the full one, and it grows all the way in.
    far = proximity(run, left=over(0, x=0.21, z=0.63))
    assert far == pytest.approx(HAND / (1 + (0.43 / 0.08) ** 2 + (0.06 / 0.10) ** 2)) and far > 0.03 * HAND
    way = [proximity(run, left=over(0, x=0.21 * k, z=0.1 + 0.53 * k)) for k in (1.0, 0.75, 0.5, 0.25, 0.0)]
    assert all(a < b for a, b in zip(way, way[1:])) and way[-1] == pytest.approx(HAND)


def test_proximity_fades_before_the_hit():
    run = Run([(1000, 0)])
    # Over the centre: ready up to 0.2 s before the hit, gone from 0.12 s; nothing from 0.12
    # to 0.06 s (the backswing); the centre zone from 0.06 s, at any height, gone at 0.01 s.
    for tick, weight in ((500, 1.0), (800, 1.0), (840, 0.5), (880, 0.0), (900, 0.0), (940, 0.0),
                         (950, 0.5), (960, 1.0), (965, 1.0), (970, 1.0), (980, 0.5), (990, 0.0), (1000, 0.0)):
        run.play({}, tick)
        assert proximity(run, left=over(0)) == pytest.approx(HAND * weight, abs=1e-6), tick
        assert proximity(run, left=over(0, x=0.06)) == pytest.approx(HAND * weight, abs=1e-6)  # 0.30 of the radius
        if tick >= 880:
            assert proximity(run, left=over(0, z=0.0)) == pytest.approx(HAND * weight, abs=1e-6)
            assert proximity(run, left=over(0, z=0.5)) == pytest.approx(HAND * weight, abs=1e-6)
    # At the edge of the ready cylinder, 0.09 m outside the centre zone: a tenth of that part.
    for tick, weight in ((800, 1.0), (840, 0.5), (900, 0.0), (965, 0.1)):
        edge = Run([(1000, 0)]).play({}, tick)
        assert proximity(edge, left=over(0, x=0.15)) == pytest.approx(HAND * weight, abs=1e-6)
    assert proximity(Run([(1000, 0)]).play({}, 965), left=over(0, x=0.09)) == pytest.approx(HAND / 2)  # one sigma out
    # The steps in which the hand is to be ready end 0.2 s before the hit: after that being
    # outside the cylinder is the stroke, and is not counted.
    for tick, counted in ((700, 1), (800, 1), (810, 0), (950, 0)):
        early = Run([(1000, 0)]).play({}, tick)
        stats = {name: value[0].tolist() for name, value in reward_of(early, left=over(0, z=0.0)).stats.items()}
        assert stats["ready_steps_left"] == counted and stats["ready_left"] == 0
        assert stats["ready_height_error"] == pytest.approx(0.05 * counted)
        assert reward_of(early, left=over(0)).stats["ready_left"][0] == counted
    # Late, and still to be hit: the observation shows it with a negative time, and it pays nothing.
    run.play({}, 1030)
    assert proximity(run, left=over(0)) == 0
    assert run.score.next_drum[0, 0, LEFT] == 0 and run.score.time_to_hit[0, 0, LEFT].item() == pytest.approx(-0.03)


def test_each_hand_has_its_own_next_hit():
    # The left on drum 0 at 1 s, the right on drum 3 at 2 s: both are to be ready from the start.
    run = Run([(1000, 0), (2000, None, 3)]).play({}, 10)
    assert proximity(run, left=over(0), right=over(3)) == pytest.approx(2 * HAND)  # 0.02, the most per policy step
    assert proximity(run, left=over(0)) == pytest.approx(HAND, rel=1e-3)
    assert proximity(run, right=over(3)) == pytest.approx(HAND, rel=1e-3)
    assert proximity(run, left=over(3), right=over(0)) < HAND / 10  # each hand over the other's drum
    # Two drums at once.
    run = Run([(1000, 0, 1)]).play({}, 10)
    assert proximity(run, left=over(0), right=over(1)) == pytest.approx(2 * HAND)
    assert proximity(run, left=over(1), right=over(0)) < HAND / 2


def test_proximity_moves_on_when_the_hit_is_resolved():
    run = Run([(1000, 0), (1500, 3)]).play({}, 900)
    assert proximity(run, left=over(0, x=0.15)) == 0  # 0.1 s before the hit: the backswing, nothing asked
    # Answered ahead of its time: the next hit at once.
    run.play({960: [hit(LEFT, 0)]}, 965)
    assert proximity(run, left=over(3)) == pytest.approx(HAND) and proximity(run, left=over(0)) < HAND / 10
    assert run.score.next_drum[0, 0, LEFT] == 3
    # Not answered: the first hit stays the next one until it is missed.
    run = Run([(1000, 0), (1500, 3)]).play({}, 1040)
    assert proximity(run, left=over(3)) == 0 and run.score.next_drum[0, 0, LEFT] == 0  # read after the reward chose the hits
    run.play({}, 1050)
    assert proximity(run, left=over(3)) == pytest.approx(HAND) and run.score.next_drum[0, 0, LEFT] == 3
    # Nothing open after the score.
    run.play({}, 1550)
    assert proximity(run, left=over(3)) == 0


def test_reward_and_observation_have_the_same_next_hit():
    run = Run([(1000, 0), (1200, None, 5), (1500, 3)]).play({960: [hit(LEFT, 0)]}, 965)
    reward = reward_of(run, left=over(3), right=over(5))
    goal, time, _ = run.score.goal_drum, run.score.time_to_hit, run.score.target_intensity  # what the observation is given
    assert goal[0, 0].argmax(dim=-1).tolist() == [3, 5] and time[0, 0].tolist() == pytest.approx([0.535, 0.235])
    assert reward.terms["proximity"][0].item() == pytest.approx(2 * HAND)  # and those are the drums that pay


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
    assert reward.terms["action_rate"][0].item() == pytest.approx(-0.01 * (0.01 + 0.04))


def test_energy():
    assert RewardCfg().energy == -0.005
    run = Run([(1000, 0), (1100, None, 3)]).play({}, 850)  # left: 0.15 s to its hit, right: 0.25 s
    work, limited = torch.zeros(N, 9), torch.zeros(N, 9)
    work[0] = torch.tensor([4.0, 1.0, 0.1, 2.0, 0.2, 3.0, 0.3, 0.5, 0.4])  # waist, then left and right in turn [J]
    limited[0, 3] = 7.0
    reward = reward_of(run, work=work, limited=limited)
    assert reward.terms["energy"][0].item() == pytest.approx(-0.005 * 11.5)  # the work holds the time already
    assert reward.terms["energy"][1:].abs().sum() == 0
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert stats["joint_work"] == pytest.approx(work[0].tolist()) and stats["torque_limited"][3] == 7.0
    # The arms without the waist, each by what its hand has ahead.
    assert stats["arm_work_strike"] == pytest.approx(6.5) and stats["arm_work_waiting"] == pytest.approx(1.0)
    assert (stats["arm_time_strike"], stats["arm_time_waiting"], stats["arm_time_idle"]) == pytest.approx((0.01, 0.01, 0.0))
    assert stats["arm_work_idle"] == 0
    # An environment without a score: both arms idle.
    idle = {name: value[1].tolist() for name, value in reward.stats.items()}
    assert idle["arm_time_idle"] == pytest.approx(0.02) and idle["arm_time_strike"] == 0


def test_stick_collision_and_bad_contact():
    cfg = RewardCfg()
    assert (cfg.stick_collision, cfg.stick_distance, cfg.bad_contact) == (-5.0, 0.01, -0.5)
    run = Run([(1000, 0)]).play({}, 10)
    near = torch.zeros(N, 3)
    near[0] = torch.tensor([2.5, 4.0, 1.0])  # closeness squared added up, 4 ms within 1 cm, 1 ms touching
    bad = torch.zeros(D, N, 2)
    bad[2, 0, LEFT], bad[7, 0, RIGHT] = 1.0, 2.0  # body or tip of the left; both of the right in one step
    reward = reward_of(run, stick_near=near, bad_contact=bad)
    assert reward.terms["stick_collision"][0].item() == pytest.approx(-5.0 * DT * 2.5)
    assert reward.terms["bad_contact"][0].item() == pytest.approx(-1.5)
    assert reward.terms["stick_collision"][1:].abs().sum() == 0 and reward.terms["bad_contact"][1:].abs().sum() == 0
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert stats["stick_close_time"] == pytest.approx(0.004) and stats["stick_touch_time"] == pytest.approx(0.001) and stats["bad_contacts"] == 3
    # Touching for a whole second: the weight.
    near[0, 0] = D
    assert reward_of(run, stick_near=near).terms["stick_collision"][0].item() == pytest.approx(-5.0 * POLICY_DT)


def test_idle_pose_right_hand_moves_out_of_the_left_arms_way():
    """While the left hand's next hit is on the mid or the floor tom, the right hand waits over the
    floor tom (drum 3 here, at x = 3), on its far side from the snare (drum 0)."""
    names = ["snare", "high", "mid", "floor", "hihat", "ride", "crash_l", "crash_r"]
    idle_hand = HAND / 2

    def idle_of(run, right):
        reward = reward_of(run, right=right, drum_names=names)
        return reward.terms["idle_pose"][0].item(), reward.stats["idle_outer_right"][0].item()

    r0, r1 = [0.08, 0.0, 0.14], [3.0 + 0.4 * 0.2, 0.0, 0.14]
    for drum, outer in ((2, True), (3, True), (1, False), (0, False)):
        run = Run([(1000, drum)]).play({}, 10)
        assert idle_of(run, r1 if outer else r0)[0] == pytest.approx(idle_hand)
        assert idle_of(run, r0 if outer else r1)[0] < idle_hand / 10
        assert idle_of(run, r0)[1] == outer
    # Nothing left for the left hand: back over the snare.
    run = Run([(1000, 3)]).play({1000: [hit(LEFT, 3)]}, 1010)
    assert idle_of(run, r0)[0] == pytest.approx(idle_hand) and idle_of(run, r0)[1] == 0


def test_idle_pose():
    cfg = RewardCfg()
    assert (cfg.idle_pose, cfg.idle_offset_ratio, cfg.idle_radius_ratio, cfg.idle_height_min, cfg.idle_height_max) == (1.0, 0.4, 0.3, 0.08, 0.20)
    idle_hand = HAND / 2  # half the weight of proximity

    def idle_of(run, **tips):
        return reward_of(run, **tips).terms["idle_pose"][0].item()

    run = Run([(1000, 0)]).play({}, 10)  # the left hand has a hit, the right nothing
    assert idle_of(run, right=[0.08, 0.0, 0.14]) == pytest.approx(idle_hand)
    for tip in ([0.08, 0.0, 0.08], [0.08, 0.0, 0.20], [0.14, 0.0, 0.14], [0.08, 0.06, 0.10]):  # anywhere in its zone
        assert idle_of(run, right=tip) == pytest.approx(idle_hand)
    assert idle_of(run, right=[-0.08, 0.0, 0.14]) == pytest.approx(idle_hand / (1 + (0.10 / 0.05) ** 2))  # the other half: 0.1 m out
    assert idle_of(run, right=[0.08, 0.0, 0.28]) == pytest.approx(idle_hand / 2)  # one sigma above
    assert idle_of(run, left=[-0.08, 0.0, 0.14]) < 1e-6  # the left hand has a hit to play: nothing for it here
    assert reward_of(run, right=[0.08, 0.0, 0.14]).terms["proximity"][0] < 1e-6  # nor proximity for the right (the left is far)
    stats = {name: value[0].tolist() for name, value in reward_of(run, right=[0.08, 0.0, 0.14]).stats.items()}
    assert (stats["idle_steps_left"], stats["idle_steps_right"], stats["idle_inside_right"]) == (0, 1, 1)
    assert stats["idle_q_right"] == pytest.approx(1.0) and stats["idle_q_left"] == 0
    # After the last hit both wait, each on its own side.
    run.play({1000: [hit(LEFT, 0)]}, 1010)
    assert idle_of(run, left=[-0.08, 0.0, 0.14], right=[0.08, 0.0, 0.14]) == pytest.approx(2 * idle_hand)
    assert idle_of(run, left=[0.08, 0.0, 0.14], right=[-0.08, 0.0, 0.14]) < idle_hand / 2  # crossed
    # Environments without a score: both hands idle, far away.
    assert reward_of(run).terms["idle_pose"][1:].abs().max() < 1e-6


def test_swing_of_a_stroke():
    """The window of a stroke: 0.3 s before its hit, sampled at every policy step."""
    run = Run([(1000, 0), (1600, 0)])
    reward = Reward(RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, ANGLES, MODES, HAND_JOINTS, 0, WAIST_POS, DT, POLICY_DT)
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
    assert recorded["swing_hits"] == 1 and reward.swing.steps[0, LEFT] == 0


def test_total_is_the_sum_of_the_terms():
    run = Run([(1000, 0), (1500, 3)]).play({1010: [hit(LEFT, 0, speed=2.0), hit(RIGHT, 6)]}, 1015)
    resting = torch.ones(D, N, 2, dtype=torch.bool)
    reward = reward_of(run, left=[3.1, 0.0, 0.1], resting=resting, actions=torch.full((N, 9), 0.2))
    assert all(reward.terms[name][0] != 0 for name in ("hit", "wrong", "proximity", "resting", "action_rate"))
    assert torch.allclose(reward.total, sum(reward.terms.values()))


def test_task_and_shaping():
    from drum_robot.rewards.reward import SHAPING, TASK
    assert sorted(SHAPING) == ["idle_pose", "proximity", "stroke_quality", "waist"] and len(TASK) == 10

    def play(scale):
        run = Run([(950, None, 5), (1000, 0), (1500, 3)])  # the right hand misses its hit in this step
        run.play({1010: [hit(LEFT, 0, speed=2.0, swing=1.5), hit(RIGHT, 6)]}, 1015)
        reward = Reward(RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, ANGLES, MODES, HAND_JOINTS, 0, WAIST_POS, DT, POLICY_DT)
        reward.shaping_scale = scale
        run.score.future(torch.full((N,), run.tick), run.matcher.resolved())
        tips = torch.tensor(FAR).repeat(N, 2, 1)
        tips[0, 0] = torch.tensor([3.1, 0.0, 0.1])
        reward.compute(tips, torch.full((N,), -0.2), torch.full((N,), 0.5), torch.full((N, 9), 0.99),
                       torch.ones(D, N, 2, dtype=torch.bool), torch.full((N, 9), 0.2), torch.zeros(N, 9), torch.full((N, 9), 0.3), torch.zeros(N, 9),
                       torch.ones(N, 3), torch.ones(D, N, 2), torch.zeros(N, 2, 3), tips)
        return reward

    full, half, none = play(1.0), play(0.5), play(0.0)
    assert [name for name in TASK + SHAPING if full.terms[name][0] == 0] == []  # every term takes part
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


# Waist: three modes with a fixed angle of the waist joint each (ANGLES, MODES above).


def waist_at(run, mode, off_deg=0.0):
    """The reward with the waist joint `off_deg` from the angle of `mode`."""
    return reward_of(run, waist=ANGLES[mode].item() + math.radians(off_deg))


def test_waist_modes_come_from_the_drums():
    # The drums of drum_cfg.py, seen from above (tests/test_env.py checks the environment's own).
    drums = {"snare": (-0.125, 0.361), "floor": (0.257, 0.359), "mid": (0.216, 0.597), "high": (-0.069, 0.607),
             "hihat": (-0.380, 0.430), "ride": (0.400, 0.680), "crash_r": (0.550, 0.400), "crash_l": (-0.260, 0.700)}
    names, xy = list(drums), torch.tensor(list(drums.values()))
    angles, table, reach = waist_modes(names, xy)
    # Towards the snare, halfway to the floor tom, halfway to the right crash; left is positive.
    assert [math.degrees(a) for a in angles.tolist()] == pytest.approx([19.10, -8.25, -17.44], abs=0.02)
    asked = {(hand, name): table[h, d].item() for h, hand in enumerate(("left", "right")) for d, name in enumerate(names)}
    others = {key: mode for key, mode in asked.items() if mode != 0}
    assert others == {("right", "floor"): 1, ("right", "ride"): 1, ("left", "floor"): 2, ("left", "high"): 1, ("right", "crash_r"): 2,
                      ("right", "mid"): 1, ("left", "mid"): 2}
    mirrored = xy.clone()
    mirrored[:, 0] = -mirrored[:, 0]
    with pytest.raises(ValueError):
        waist_modes(names, mirrored)


def test_waist_holds_the_angle_of_its_mode():
    cfg = RewardCfg()
    assert (cfg.waist, cfg.waist_angle_allow, cfg.waist_angle_scale, cfg.waist_motion) == (-2.0, math.radians(3), math.radians(15), -0.2)
    step = 2.0 * POLICY_DT
    # Left on drum 2: mode 0. Right on drum 5: mode 1. Left on drum 4: mode 2.
    for run, mode in ((Run([(1000, 2)]).play({}, 10), 0), (Run([(1000, None, 5)]).play({}, 10), 1), (Run([(1000, 4)]).play({}, 10), 2)):
        # Nothing within 3 degrees, then (excess / 15)^2 of the whole, the whole from 18 on.
        for off, part in ((0, 0.0), (2, 0.0), (-2.9, 0.0), (9, 0.16), (-9, 0.16), (18, 1.0), (-40, 1.0)):
            reward = waist_at(run, mode, off)
            assert reward.waist.mode[0] == mode and reward.waist.goal[0] == ANGLES[mode]
            assert reward.terms["waist"][0].item() == pytest.approx(-step * part, abs=1e-6), (mode, off)
            assert reward.stats["waist_error"][0].item() == pytest.approx(math.radians(abs(off)), abs=1e-5)
            assert reward.stats["mode_steps"][0].tolist() == [float(k == mode) for k in range(3)]
            assert reward.stats["mode_error"][0, mode].item() == pytest.approx(math.radians(abs(off)), abs=1e-5)
            assert torch.allclose(reward.total, sum(reward.terms.values()))
    # No score: mode 0 as well, and the waist is asked to be there.
    reward = waist_at(Run([(1000, 4)]).play({}, 10), 2)
    assert (reward.waist.mode[1:] == 0).all() and (reward.terms["waist"][1:] == -step).all()


def mode_of(run):
    return reward_of(run).waist.mode[0].item()


def test_waist_mode_is_that_of_the_earlier_hit():
    # The left on drum 4 (mode 2), the right on drum 5 (mode 1), 0.4 s apart: the earlier decides.
    assert mode_of(Run([(1000, 4), (1400, None, 5)]).play({}, 10)) == 2
    assert mode_of(Run([(1000, None, 5), (1400, 4)]).play({}, 10)) == 1
    assert mode_of(Run([(1000, 2), (1400, None, 6)]).play({}, 10)) == 0  # not the larger one
    # At the same time: the larger.
    assert mode_of(Run([(1000, 4, 5)]).play({}, 10)) == 2
    assert mode_of(Run([(1000, 2, 5)]).play({}, 10)) == 1
    assert mode_of(Run([(1000, 2, 0)]).play({}, 10)) == 0
    # The drum asks for a mode from one hand only: drum 5 from the right, not from the left.
    assert mode_of(Run([(1000, 5)]).play({}, 10)) == 0
    # Answered: the other hand's hit is next. Late and still to be hit: it still decides.
    run = Run([(1000, 2), (1400, None, 6)]).play({1000: [hit(LEFT, 2)]}, 1005)
    assert mode_of(run) == 2
    run = Run([(1000, 4), (1400, None, 5)]).play({}, 1040)
    assert mode_of(run) == 2
    run.play({}, 1050)  # missed
    assert mode_of(run) == 1
    run.play({}, 1500)  # nothing left to play
    assert mode_of(run) == 0


def test_waist_takes_the_preferred_mode_then_keeps_one_that_serves_both_hands():
    """The preferred mode of the earlier hit if it lets both hands play their next drums; else
    the mode stays while it does; else the nearest that does."""
    reach = torch.ones(2, D, 3, dtype=torch.bool)
    reach[0, 4] = torch.tensor([False, True, True])  # left drum 4 (preferred 2): modes 1 and 2
    reach[1, 5] = torch.tensor([True, True, False])  # right drum 5 (preferred 1): modes 0 and 1
    reach[1, 6] = torch.tensor([True, False, False])  # right drum 6 (preferred 2, as in MODES): mode 0 only
    reach[1, 6, 2] = True  # keep the preferred one playable; drum 7 below has no shared mode
    reach[1, 7] = torch.tensor([True, False, False])

    def modes(hits, ticks):
        run = Run(hits)
        reward = Reward(RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, ANGLES, MODES, HAND_JOINTS, 0, WAIST_POS,
                        DT, POLICY_DT, waist_reach=reach)
        tips, zero = torch.tensor(FAR).repeat(N, 2, 1), torch.zeros(N, 9)
        out = []
        for tick in ticks:
            run.play({}, tick)
            run.score.future(torch.full((N,), run.tick), run.matcher.resolved())
            reward.compute(tips, torch.zeros(N), torch.zeros(N), zero, torch.zeros(D, N, 2, dtype=torch.bool), zero, zero, zero, zero,
                           torch.zeros(N, 3), torch.zeros(D, N, 2), torch.zeros(N, 2, 3), tips)
            out.append(reward.waist.mode[0].item())
        return out

    # Left 4 then right 5: the first is the preferred 2 of left 4, which right 5 cannot use;
    # mode 1 serves both, and stays.
    assert modes([(1000, 4), (1300, None, 5)], [10, 20]) == [1, 1]
    # Right 5 alone: its preferred mode 1; then left 4 joins in and 1 still serves: kept.
    assert modes([(1000, None, 5), (1300, 4)], [10, 20]) == [1, 1]
    # No mode serves left 4 and right 7: the earlier hit decides (left 4: its preferred 2).
    assert modes([(1000, 4), (1300, None, 7)], [10]) == [2]
    assert modes([(1000, None, 7), (1300, 4)], [10]) == [0]
    # Left 2 (preferred 0), then right 5 (preferred 1), which mode 0 serves as well: the waist
    # turns to 1 once right 5 is next, and does not stay at 0 (as it did before 2026-12-16).
    assert modes([(1000, 2), (1300, None, 5)], [10, 1200]) == [0, 1]


def test_waist_mode_changes_are_counted():
    run = Run([(300, 2), (600, None, 6), (900, 2)])
    # The left plays drum 2 in mode 0 only, the right drum 6 in mode 2 only: no mode serves both.
    reach = torch.ones(2, D, 3, dtype=torch.bool)
    reach[0, 2] = torch.tensor([True, False, False])
    reach[1, 6] = torch.tensor([False, False, True])
    reward = Reward(RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, ANGLES, MODES, HAND_JOINTS, 0, WAIST_POS, DT, POLICY_DT,
                    waist_reach=reach)
    hits = {300: [hit(LEFT, 2)], 600: [hit(RIGHT, 6)], 900: [hit(LEFT, 2)]}
    tips, zero = torch.tensor(FAR).repeat(N, 2, 1), torch.zeros(N, 9)
    changes, modes = 0.0, []

    def step():
        nonlocal changes
        run.play(hits, run.tick + 10)
        run.score.future(torch.full((N,), run.tick), run.matcher.resolved())
        reward.compute(tips, torch.zeros(N), torch.full((N,), -1.5), zero, torch.zeros(D, N, 2, dtype=torch.bool), zero, zero, zero, zero, torch.zeros(N, 3), torch.zeros(D, N, 2),
                       torch.zeros(N, 2, 3), tips)
        changes += reward.stats["waist_switches"][0].item()
        modes.append(reward.waist.mode[0].item())

    for _ in range(100):
        step()
    # Mode 0 for drum 2, mode 2 once it is answered, back to 0 after the right hand's hit:
    # two changes; the first mode of the episode is not one.
    assert modes[0] == 0 and modes[40] == 2 and modes[70] == 0 and changes == 2
    assert reward.stats["waist_speed"][0].item() == pytest.approx(1.5)
    run.give(0, [(run.tick + 500, 4)])
    run.matcher.reset(torch.tensor([0]))
    reward.reset(torch.tensor([0]))
    assert reward.waist.mode[0] == -1 and reward.waist.goal[0] == ANGLES[0]
    step()
    assert modes[-1] == 2 and changes == 2  # a new episode: not a change


def test_targets_are_counted_by_the_mode_they_ask_for():
    # The left hits drum 3 (mode 1); the right's drum 6 (mode 2) is missed.
    run = Run([(1000, 3, 6)]).play({1000: [hit(LEFT, 3)]}, 1005)
    reward = reward_of(run)
    assert reward.stats["mode_correct"][0].tolist() == [0, 1, 0] and reward.stats["mode_targets"][0].tolist() == [0, 1, 0]
    run.play({}, 1055)
    reward = reward_of(run)
    assert reward.stats["mode_correct"][0].tolist() == [0, 0, 0] and reward.stats["mode_targets"][0].tolist() == [0, 0, 1]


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
    assert (RewardCfg().joint_limit, RewardCfg().joint_limit_ratio) == (-0.50, 0.95)
    run = Run([(1000, 0)]).play({}, 10)
    joints = torch.zeros(N, 9)
    joints[0] = torch.tensor([0.0, 0.5, -0.95, 0.95, 0.975, -0.975, 1.0, -1.0, 1.001])  # 0.975: half way into the last 5 %
    reward = reward_of(run, joints=joints)
    # Nothing up to 95 % of the range; at the limit -0.5 per second and joint.
    assert reward.terms["joint_limit"][0].item() == pytest.approx(-0.50 * POLICY_DT * (0.25 + 0.25 + 1 + 1 + 1.02 ** 2), rel=1e-3)
    assert reward.terms["joint_limit"][1:].abs().sum() == 0
    assert reward.stats["joint_near_limit"][0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1] and not reward.stats["joint_near_limit"][1:].any()
    assert torch.allclose(reward.total, sum(reward.terms.values()))
    with pytest.raises(ValueError):
        RewardCfg(joint_limit_ratio=1.0)


def test_waist_motion():
    run = Run([(1000, 0)]).play({}, 10)
    assert reward_of(run, cfg=RewardCfg(waist_motion=0.0), waist_vel=2.0).terms["waist_motion"].abs().max() == 0
    cfg = RewardCfg(waist_motion=-0.2)
    still, slow, fast = (reward_of(run, cfg=cfg, waist_vel=v).terms["waist_motion"][0].item() for v in (0.0, 1.0, -2.0))
    assert still == 0
    assert slow == pytest.approx(-0.2 * POLICY_DT * 1.0)
    assert fast == pytest.approx(-0.2 * POLICY_DT * 4.0)  # squared, either direction
