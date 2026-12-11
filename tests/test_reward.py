"""Tests of the reward, with made-up hits and tip positions. They do not need the simulator.

    pytest tests/test_reward.py
"""

import math

import pytest
import torch

from drum_robot.rewards.reward import Reward
from drum_robot.rewards.reward_cfg import RewardCfg
from test_hit_matcher import DT, LEFT, N, RIGHT, Run, hit

POLICY_DT = 0.01
D = 10  # physics steps per policy step
# Made-up drums: drum m lies flat with its centre at x = m [m].
DRUM_POS = torch.zeros(N, 8, 3)
DRUM_POS[:, :, 0] = torch.arange(8.0)
DRUM_NORMAL = torch.tensor([0.0, 0.0, 1.0]).repeat(8, 1)
FAR = [500.0, 0.0, 0.0]


def reward_of(run, left=FAR, right=FAR, resting=None, actions=None, last_actions=None, cfg=None):
    """Reward for the policy step `run` just played; tips of environment 0 at left and right."""
    reward = Reward(cfg or RewardCfg(), run.score, run.matcher, DRUM_POS, DRUM_NORMAL, DT, POLICY_DT)
    tips = torch.tensor(FAR).repeat(N, 2, 1)
    tips[0, 0], tips[0, 1] = torch.tensor(left), torch.tensor(right)
    zero = torch.zeros(N, 9)
    reward.compute(tips, torch.zeros(D, N, 2, dtype=torch.bool) if resting is None else resting,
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
    assert reward.terms["wrong"][0].item() == pytest.approx(-0.5) and reward.terms["missed"][0] == 0
    reward = reward_of(Run([(1000, 0)]).play({}, 1050))
    assert reward.terms["missed"][0].item() == pytest.approx(-1.0) and reward.total[0].item() == pytest.approx(-1.0)


def test_proximity_to_the_pending_target():
    run = Run([(1000, 0)]).play({}, 10)
    full = 0.5 * POLICY_DT  # on the centre
    assert reward_of(run, left=[0.0, 0.0, 0.0]).terms["proximity"][0].item() == pytest.approx(full)
    assert reward_of(run, right=[0.0, 0.0, 0.0]).terms["proximity"][0].item() == pytest.approx(full)  # either stick
    assert reward_of(run, left=[0.3, 0.0, 0.0]).terms["proximity"][0].item() == pytest.approx(full / 2)  # one scale to the side
    assert reward_of(run, left=[0.3, 0.0, 0.0], right=[0.0, 0.3, 0.0]).terms["proximity"][0].item() == pytest.approx(full / 2)
    # Height counts little: 0.3 m over the centre.
    assert reward_of(run, left=[0.0, 0.0, 0.3]).terms["proximity"][0].item() == pytest.approx(full / 1.1)
    side_only = reward_of(run, left=[0.0, 0.0, 0.3], cfg=RewardCfg(proximity_normal_weight=0.0))
    assert side_only.terms["proximity"][0].item() == pytest.approx(full)
    reward = reward_of(run, left=[0.0, 0.0, 0.0])
    assert reward.terms["proximity"][1:].abs().sum() == 0  # environments without a score
    assert 0 < reward_of(run).terms["proximity"][0] < 1e-6  # far away: next to nothing


def test_proximity_follows_the_matcher():
    on_first, on_second = dict(left=[0.0, 0.0, 0.0]), dict(left=[3.0, 0.0, 0.0])
    full = 0.5 * POLICY_DT
    run = Run([(1000, 0), (1500, 3)]).play({}, 900)
    assert reward_of(run, **on_first).terms["proximity"][0].item() == pytest.approx(full)
    # Answered early: the next target pulls at once.
    run.play({960: [hit(LEFT, 0)]}, 965)
    assert reward_of(run, **on_second).terms["proximity"][0].item() == pytest.approx(full)
    assert reward_of(run, **on_first).terms["proximity"][0] < full / 10
    # Not answered: the first target pulls until it is missed.
    run = Run([(1000, 0), (1500, 3)]).play({}, 1040)
    assert reward_of(run, **on_first).terms["proximity"][0].item() == pytest.approx(full)
    run.play({}, 1050)
    assert reward_of(run, **on_second).terms["proximity"][0].item() == pytest.approx(full)
    # Nothing pending after the score.
    run.play({}, 1550)
    assert reward_of(run, **on_second).terms["proximity"][0] == 0


def test_proximity_to_two_drums_at_once():
    run = Run([(1000, 0, 1)]).play({}, 10)  # drums 0 and 1, at x = 0 and x = 1
    full = 0.5 * POLICY_DT
    assert reward_of(run, left=[0.0, 0.0, 0.0], right=[1.0, 0.0, 0.0]).terms["proximity"][0].item() == pytest.approx(full)
    assert reward_of(run, left=[1.0, 0.0, 0.0], right=[0.0, 0.0, 0.0]).terms["proximity"][0].item() == pytest.approx(full)
    # One stick cannot stand for both drums.
    one = reward_of(run, left=[0.0, 0.0, 0.0]).terms["proximity"][0].item()
    assert one == pytest.approx(full / 2, rel=1e-3)
    # One of the two answered: the nearer stick to the other.
    run.play({990: [hit(RIGHT, 1)]}, 995)  # drum 1 is the right hand's
    assert reward_of(run, right=[0.0, 0.0, 0.0]).terms["proximity"][0].item() == pytest.approx(full)
    assert reward_of(run, left=[1.0, 0.0, 0.0]).terms["proximity"][0].item() == pytest.approx(full / (1 + 1 / 0.09))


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
