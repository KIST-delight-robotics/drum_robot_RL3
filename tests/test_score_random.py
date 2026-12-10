"""Tests of the random scores. They do not need the simulator.

    pytest tests/test_score_random.py
"""

import torch

from drum_robot.tasks import score_random
from drum_robot.tasks.score import Score
from drum_robot.tasks.score_cfg import ScoreCfg

N = 6
NAMES = ["snare", "floor", "mid", "high", "hihat", "ride", "crash_r", "crash_l"]
DT = 0.001
ALL = torch.arange(N)


def make(**settings):
    """Random scores, stored. The buffers hold just the 16 hit times of one."""
    score = Score(ScoreCfg(**{"max_hits": 16, **settings}), N, NAMES, DT, "cpu")
    score.generate(ALL)
    return score


def test_what_generate_returns():
    score = make()
    before = score.hit_ticks.clone()
    cfg = ScoreCfg(num_hits=5, double_hit_probability=0.5)
    ticks, drum, intensity, lengths = score_random.generate(
        cfg, 3, score.generator, score.allowed, score.pair_allowed, score.lead_ticks, score.interval_ticks)
    assert ticks.shape == (3, 5) and ticks.dtype == torch.int64
    assert drum.shape == (3, 5, 2) and drum.dtype == torch.int64
    assert intensity.shape == (3, 5, 2) and intensity.dtype == torch.float32
    assert lengths.tolist() == [5, 5, 5] and lengths.dtype == torch.int64
    assert (drum[..., 0] >= 0).all() and (intensity[drum < 0] == 0).all() and (intensity[drum >= 0] == 0.5).all()
    assert torch.equal(score.hit_ticks, before)  # it returns scores and stores nothing


def test_same_seed_same_scores():
    a, b, c = make(seed=3), make(seed=3), make(seed=4)
    assert torch.equal(a.hit_ticks, b.hit_ticks) and torch.equal(a.drum_ids, b.drum_ids)
    assert not torch.equal(a.hit_ticks, c.hit_ticks)


def test_environments_get_different_scores():
    score = make()
    assert len({tuple(row.tolist()) for row in score.hit_ticks}) == N
    assert len({tuple(row.tolist()) for row in score.drum_ids[:, :, 0]}) == N


def test_times_ascend_within_the_interval():
    score = make()
    assert (score.hit_ticks[:, 0] == 500).all()  # lead-in 0.5 s
    gaps = score.hit_ticks[:, 1:] - score.hit_ticks[:, :-1]
    assert (gaps >= 300).all() and (gaps <= 600).all()
    assert (score.score_length == 16).all()
    assert torch.equal(score.end_tick, score.hit_ticks[:, -1] + 500)  # tail 0.5 s


def test_random_mode_uses_several_drums_one_per_hit():
    score = make()
    first, second = score.drum_ids[..., 0], score.drum_ids[..., 1]
    assert (first >= 0).all() and (first < 8).all() and (second == -1).all()  # no double hits by default
    assert all(len(set(row.tolist())) > 1 for row in first)
    assert (score.intensity[..., 0] == 0.5).all() and not score.intensity[..., 1].any()


def test_intensity_range():
    score = make(intensity_range=(0.3, 0.8))
    used = score.intensity[..., 0]
    assert (used >= 0.3).all() and (used <= 0.8).all() and len(set(used.flatten().tolist())) > 10
    assert not score.intensity[..., 1].any()  # empty slots stay 0


def test_repeat_mode_keeps_one_drum():
    score = make(mode="repeat")
    first = score.drum_ids[..., 0]
    assert (first == first[:, :1]).all() and (score.drum_ids[..., 1] == -1).all()
    assert len(set(first[:, 0].tolist())) > 1  # not the same drum in every environment


def test_drums_can_be_left_out():
    score = make(drums=["snare", "mid"])
    assert set(score.drum_ids[..., 0].flatten().tolist()) == {0, 2}


def test_double_hits():
    score = make(double_hit_probability=1.0, excluded_pairs=[("snare", "floor")])
    low, high = score.drum_ids[..., 0], score.drum_ids[..., 1]
    assert (low >= 0).all() and (high > low).all()  # two different drums, the lower index first
    assert not ((low == 0) & (high == 1)).any()  # snare with floor tom was excluded
    assert (score.intensity == 0.5).all()
    goal, _, intensity = score.future(torch.zeros(N, dtype=torch.int64))
    assert (goal.sum(dim=-1) == 1).all() and (intensity == 0.5).all()
    assert torch.equal(goal[:, 0, 1].argmax(dim=-1), high[:, 0])
