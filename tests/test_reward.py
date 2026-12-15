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


def reward_of(run, left=FAR, right=FAR, resting=None, actions=None, last_actions=None, cfg=None, waist=0.3, joints=None, waist_vel=0.0):
    """Reward for the policy step `run` just played; tips of environment 0 at left and right.
    waist: angle of the waist joint [rad]; 0.3 is the angle of mode 0."""
    reward = Reward(cfg or RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, ANGLES, MODES, 9, DT, POLICY_DT)
    run.score.future(torch.full((N,), run.tick), run.matcher.resolved())  # the next hits, as the environment does
    tips = torch.tensor(FAR).repeat(N, 2, 1)
    tips[0, 0], tips[0, 1] = torch.tensor(left), torch.tensor(right)
    zero = torch.zeros(N, 9)
    reward.compute(tips, torch.full((N,), waist), torch.full((N,), waist_vel), zero if joints is None else joints,
                   torch.zeros(D, N, 2, dtype=torch.bool) if resting is None else resting,
                   zero if actions is None else actions, zero if last_actions is None else last_actions)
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
    for tick, weight in ((500, 1.0), (800, 1.0), (850, 0.7407), (900, 0.2593), (950, 0.0), (990, 0.0)):
        run.play({}, tick)
        assert proximity(run, left=over(0)) == pytest.approx(HAND * weight, abs=1e-6)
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
    assert proximity(run, left=over(0)) == pytest.approx(HAND * 0.2593, abs=1e-6)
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


def test_total_is_the_sum_of_the_terms():
    run = Run([(1000, 0), (1500, 3)]).play({1010: [hit(LEFT, 0, speed=2.0), hit(RIGHT, 6)]}, 1015)
    resting = torch.ones(D, N, 2, dtype=torch.bool)
    reward = reward_of(run, left=[3.1, 0.0, 0.1], resting=resting, actions=torch.full((N, 9), 0.2))
    assert all(reward.terms[name][0] != 0 for name in ("hit", "wrong", "proximity", "resting", "action_rate"))
    assert torch.allclose(reward.total, sum(reward.terms.values()))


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
    angles, table = waist_modes(names, xy)
    # Towards the snare, halfway to the floor tom, halfway to the right crash; left is positive.
    assert [math.degrees(a) for a in angles.tolist()] == pytest.approx([19.10, -8.25, -17.44], abs=0.02)
    asked = {(hand, name): table[h, d].item() for h, hand in enumerate(("left", "right")) for d, name in enumerate(names)}
    others = {key: mode for key, mode in asked.items() if mode != 0}
    assert others == {("right", "floor"): 1, ("right", "ride"): 1, ("left", "floor"): 1, ("right", "crash_r"): 2, ("left", "mid"): 2}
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


def test_waist_mode_changes_are_counted():
    run = Run([(300, 2), (600, None, 6), (900, 2)])
    reward = Reward(RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DRUM_RADIUS, ANGLES, MODES, 9, DT, POLICY_DT)
    hits = {300: [hit(LEFT, 2)], 600: [hit(RIGHT, 6)], 900: [hit(LEFT, 2)]}
    tips, zero = torch.tensor(FAR).repeat(N, 2, 1), torch.zeros(N, 9)
    changes, modes = 0.0, []

    def step():
        nonlocal changes
        run.play(hits, run.tick + 10)
        run.score.future(torch.full((N,), run.tick), run.matcher.resolved())
        reward.compute(tips, torch.zeros(N), torch.full((N,), -1.5), zero, torch.zeros(D, N, 2, dtype=torch.bool), zero, zero)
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
def stroke(speed, swing, tick=1000):
    reward = reward_of(Run([(1000, 0)]).play({tick: [hit(LEFT, 0, speed=speed, swing=swing, angle=0.4)]}, tick + 5))
    assert all(torch.isfinite(value).all() for value in list(reward.terms.values()) + list(reward.stats.values()))
    assert torch.allclose(reward.total, sum(reward.terms.values()))
    return reward.terms["stroke_quality"][0].item()


def test_stroke_quality_asks_for_the_wrist():
    """`swing` is the part of the speed that the wrist joint made."""
    assert RewardCfg().stroke_quality == 0.50
    assert stroke(1.85, 0.0) == 0  # the wrist held: pushed down, or swung from the elbow
    assert stroke(1.85, 1.85) == pytest.approx(0.50, rel=1e-5)  # all of the speed asked for from the wrist
    assert stroke(1.85, 0.925) == pytest.approx(0.50 * 0.5, rel=1e-5)  # half of it: half the share, half the size
    assert stroke(1.85, -0.5) == 0  # the wrist turning the stick away from the drum
    # The arm going up against the wrist (-2 and +3): the share is 3 of 5, not 3 of 1.
    assert stroke(1.0, 3.0) == pytest.approx(0.50 * 0.8 / (1 + (0.85 / 0.5) ** 2), rel=1e-5)
    # All from the turning, and too soft or too hard: little.
    assert stroke(0.6, 0.6) == pytest.approx(0.50 * 0.5 * (1 + 0.6 / 1.85) / (1 + (1.25 / 0.5) ** 2), rel=1e-5)
    assert stroke(4.0, 4.0) == pytest.approx(0.50 / (1 + (2.15 / 0.5) ** 2), rel=1e-5)
    assert stroke(0.6, 0.6) < 0.05 and stroke(4.0, 4.0) < 0.05
    # The timing does not count here: `hit` pays for it.
    assert stroke(1.85, 1.85, tick=1030) == pytest.approx(0.50, rel=1e-5)


def test_stroke_quality_of_correct_hits_only():
    # A hit that answers no target: nothing, however it was made.
    reward = reward_of(Run([(1000, 0)]).play({500: [hit(LEFT, 3, speed=1.85, swing=1.85)]}, 505))
    assert reward.terms["stroke_quality"][0] == 0 and reward.stats["stroke_q"][0] == 0 and reward.terms["wrong"][0] < 0
    # Two correct hits and a wrong one in a policy step: each correct one with its own numbers.
    run = Run([(1000, 0, 3)])
    run.play({1000: [hit(LEFT, 0, speed=1.85, swing=1.85, angle=0.4)], 1002: [hit(RIGHT, 5, speed=3.65, swing=3.65)],
              1003: [hit(RIGHT, 3, speed=3.65, swing=1.825, angle=0.6)]}, 1010)
    reward = reward_of(run)
    assert reward.terms["stroke_quality"][0].item() == pytest.approx(0.50 + 0.50 * 0.5, rel=1e-5)
    stats = {name: value[0].tolist() for name, value in reward.stats.items()}
    assert stats["correct_hits"] == 2 and stats["stroke_q"] == pytest.approx(1.5) and stats["stroke_ratio"] == pytest.approx(1.5, abs=1e-4)
    assert stats["stroke_wrist_speed"] == pytest.approx(1.85 + 1.825) and stats["stroke_other_speed"] == pytest.approx(1.825, abs=1e-5)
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
