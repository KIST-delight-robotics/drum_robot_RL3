"""Tests of the score. They do not need the simulator.

    pytest tests/test_score.py
"""

import pytest
import torch

from drum_robot.tasks.score import NO_TICK, Score
from drum_robot.tasks.score_cfg import ScoreCfg

N = 6
NAMES = ["snare", "floor", "mid", "high", "hihat", "ride", "crash_r", "crash_l"]
DT = 0.001
ALL = torch.arange(N)


def make(**settings):
    score = Score(ScoreCfg(**settings), N, NAMES, DT, "cpu")
    score.generate(ALL)
    return score


def test_shapes_and_types():
    score = make()
    assert score.hit_ticks.shape == (N, 16) and score.hit_ticks.dtype == torch.int64
    assert score.drum_ids.shape == (N, 16, 2) and score.drum_ids.dtype == torch.int64
    assert score.intensity.shape == (N, 16, 2) and score.intensity.dtype == torch.float32
    assert score.score_length.shape == (N,) and score.score_length.dtype == torch.int64
    goal, time, intensity = score.future(torch.zeros(N, dtype=torch.int64))
    assert goal.shape == (N, 4, 2, 8) and time.shape == (N, 4) and intensity.shape == (N, 4, 2)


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
    # Given in the other order, the slots are sorted, the intensities with them.
    score.set(torch.tensor([0]), torch.tensor([[100]]), torch.tensor([[[5, 2]]]), torch.tensor([[[0.9, 0.1]]]))
    assert score.drum_ids[0, 0].tolist() == [2, 5] and torch.allclose(score.intensity[0, 0], torch.tensor([0.1, 0.9]))
    score.set(torch.tensor([0]), torch.tensor([[100]]), torch.tensor([[[-1, 4]]]), torch.tensor([[[0.0, 0.7]]]))
    assert score.drum_ids[0, 0].tolist() == [4, -1] and torch.allclose(score.intensity[0, 0], torch.tensor([0.7, 0.0]))


def explicit():
    """Environment 0: hits at ticks 100, 250, 400, 900, 1000 and 1600 on drums 0 .. 5."""
    score = make()
    ticks = torch.tensor([[100, 250, 400, 900, 1000, 1600]])
    drum = torch.stack([torch.arange(6), torch.full((6,), -1)], dim=-1)[None]
    score.set(torch.tensor([0]), ticks, drum, (drum >= 0).float() * 0.8)
    return score


def at(score, tick):
    goal, time, intensity = score.future(torch.full((N,), tick, dtype=torch.int64))
    return goal[0], time[0], intensity[0]


def test_window_moves_with_time():
    score = explicit()
    assert score.score_length[0] == 6 and (score.hit_ticks[0, 6:] == NO_TICK).all()
    goal, time, intensity = at(score, 0)
    assert goal[:, 0].argmax(dim=-1).tolist() == [0, 1, 2, 3] and not goal[:, 1].any()
    assert torch.allclose(time, torch.tensor([0.1, 0.25, 0.4, 0.9]))
    assert torch.allclose(intensity, torch.tensor([[0.8, 0.0]] * 4))
    goal, time, _ = at(score, 101)  # the first hit time has passed, played or not
    assert goal[:, 0].argmax(dim=-1).tolist() == [1, 2, 3, 4]
    assert torch.allclose(time, torch.tensor([0.149, 0.299, 0.799, 0.899]))
    # The whole score is still there.
    assert score.hit_ticks[0, :6].tolist() == [100, 250, 400, 900, 1000, 1600]


def test_hit_time_equal_to_now_is_still_a_goal():
    score = explicit()
    goal, time, _ = at(score, 100)
    assert goal[0, 0].argmax().item() == 0 and time[0].item() == 0.0 and goal[0, 0].sum() == 1


def test_zero_padding_at_the_end():
    score = explicit()
    goal, time, intensity = at(score, 950)  # two hit times left
    assert goal[:2, 0].argmax(dim=-1).tolist() == [4, 5] and not goal[2:].any()
    assert torch.allclose(time, torch.tensor([0.05, 0.65, 0.0, 0.0])) and not intensity[2:].any()
    goal, time, intensity = at(score, 1601)  # the score has ended
    assert not goal.any() and not time.any() and not intensity.any()
    goal, time, intensity = at(score, 10**7)
    assert not goal.any() and not time.any() and not intensity.any()


def test_new_score_for_some_environments_only():
    score = make()
    ticks, drums = score.hit_ticks.clone(), score.drum_ids.clone()
    score.generate(torch.tensor([1, 4]))
    keep = [0, 2, 3, 5]
    assert torch.equal(score.hit_ticks[keep], ticks[keep]) and torch.equal(score.drum_ids[keep], drums[keep])
    assert not torch.equal(score.hit_ticks[[1, 4]], ticks[[1, 4]])


def test_longest_score():
    # The check against the episode length of the environment is in test_env.py.
    cfg = ScoreCfg()
    assert cfg.max_duration_s() == 0.5 + 15 * 0.6 + 0.5  # 10 s
    score = make()
    assert (score.end_tick * DT <= cfg.max_duration_s() + 1e-9).all()


@pytest.mark.parametrize("settings", [
    {"num_hits": 0}, {"num_hits": 2.5}, {"future_hits": 0}, {"seed": 1.5},
    {"lead_in_s": -0.1}, {"lead_in_s": float("nan")}, {"tail_s": float("inf")},
    {"interval_s": (0.0, 0.5)}, {"interval_s": (0.6, 0.3)}, {"interval_s": (0.3, float("inf"))}, {"interval_s": (0.3,)},
    {"intensity_range": (0.5, 1.2)}, {"intensity_range": (0.8, 0.3)}, {"intensity_range": (float("nan"), 0.5)},
    {"double_hit_probability": 1.5}, {"mode": "loop"},
    {"drums": []}, {"drums": ["snare", "snare"]}, {"excluded_pairs": [("snare", "snare")]},
])
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        ScoreCfg(**settings)


def test_settings_that_do_not_fit_the_drums_or_the_time_step_are_refused():
    for settings, dt in (({"drums": ["snare", "gong"]}, DT), ({"excluded_pairs": [("snare", "gong")]}, DT),
                         ({"interval_s": (0.0001, 0.5)}, DT), ({}, 0.0), ({}, float("nan"))):
        with pytest.raises(ValueError):
            Score(ScoreCfg(**settings), N, NAMES, dt, "cpu")
    with pytest.raises(ValueError):
        Score(ScoreCfg(), N, ["snare", "snare"], DT, "cpu")


def test_bad_score_from_outside_is_refused():
    score = make()
    env = torch.tensor([0])
    ticks, drum, intensity = torch.tensor([[100, 200]]), torch.tensor([[[0, -1], [1, 2]]]), torch.tensor([[[0.5, 0.0], [0.5, 0.5]]])
    score.set(env, ticks, drum, intensity)  # this one is fine
    bad = [
        (torch.tensor([[200, 100]]), drum, intensity),  # not ascending
        (torch.tensor([[100, 100]]), drum, intensity),  # the same time twice
        (torch.tensor([[-1, 100]]), drum, intensity),  # before the start
        (torch.tensor([[100, 2**40]]), drum, intensity),  # too large
        (ticks.float(), drum, intensity),  # not whole ticks
        (ticks[:, :1], drum, intensity),  # shapes differ
        (torch.arange(1, 18)[None], torch.zeros(1, 17, 2, dtype=torch.long), torch.zeros(1, 17, 2)),  # longer than num_hits
        (ticks, torch.tensor([[[0, -1], [1, 8]]]), intensity),  # no such drum
        (ticks, torch.tensor([[[0, -1], [-1, -1]]]), torch.tensor([[[0.5, 0.0], [0.0, 0.0]]])),  # a hit time without a drum
        (ticks, drum, torch.tensor([[[0.5, 0.0], [1.5, 0.5]]])),  # intensity above 1
        (ticks, drum, torch.tensor([[[0.5, 0.0], [float("nan"), 0.5]]])),
        (ticks, drum, torch.tensor([[[0.5, 0.2], [0.5, 0.5]]])),  # intensity in an empty slot
    ]
    for case in bad:
        with pytest.raises(ValueError):
            score.set(env, *case)
    assert score.hit_ticks[0, :2].tolist() == [100, 200]  # a refused score changes nothing

