"""Tests of the score. They do not need the simulator.

    pytest tests/test_score.py
"""

import pytest
import torch

from drum_robot.tasks.score import KINDS, NO_TICK, Score
from drum_robot.tasks.score_cfg import ScoreCfg

N = 6
NAMES = ["snare", "floor", "mid", "high", "hihat", "ride", "crash_r", "crash_l"]
DT = 0.001
ALL = torch.arange(N)


def make(**settings):
    """Random scores. The buffers hold just the 16 hit times of one, unless max_hits is given;
    the padding of larger buffers has its own tests."""
    score = Score(ScoreCfg(**{"max_hits": 16, **settings}), N, NAMES, DT, "cpu")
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
    {"num_hits": 0}, {"num_hits": 2.5}, {"max_hits": 0}, {"max_hits": 8}, {"num_hits": 33}, {"future_hits": 0}, {"seed": 1.5},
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


def test_buffers_larger_than_the_score():
    assert ScoreCfg().max_hits == 32 and ScoreCfg().num_hits == 16
    small, large = make(), make(max_hits=32)
    assert large.hit_ticks.shape == (N, 32) and large.drum_ids.shape == (N, 32, 2) and large.intensity.shape == (N, 32, 2)
    # The same scores, followed by padding.
    assert torch.equal(large.hit_ticks[:, :16], small.hit_ticks) and torch.equal(large.drum_ids[:, :16], small.drum_ids)
    assert torch.equal(large.intensity[:, :16], small.intensity)
    assert (large.hit_ticks[:, 16:] == NO_TICK).all() and (large.drum_ids[:, 16:] == -1).all() and not large.intensity[:, 16:].any()
    assert (large.score_length == 16).all() and torch.equal(large.end_tick, small.end_tick)
    # The window of the next hit times does not see the padding.
    for tick in (0, 3000, 10**6):
        now = torch.full((N,), tick, dtype=torch.int64)
        for a, b in zip(small.future(now), large.future(now)):
            assert torch.equal(a, b)
    # A score from outside may fill the buffers, not more.
    env = torch.tensor([0])
    large.set(env, torch.arange(1, 33)[None] * 300, torch.zeros(1, 32, 2, dtype=torch.long) + torch.tensor([3, -1]),
              torch.zeros(1, 32, 2) + torch.tensor([0.5, 0.0]))
    assert large.score_length[0] == 32 and large.end_tick[0] == 32 * 300 + 500
    with pytest.raises(ValueError):
        large.set(env, torch.arange(1, 34)[None], torch.zeros(1, 33, 2, dtype=torch.long), torch.zeros(1, 33, 2))


def test_scores_of_different_lengths():
    score = make(max_hits=32)
    before = score.hit_ticks.clone()
    envs = torch.tensor([1, 2, 4])
    ticks = (torch.arange(1, 9) * 250).repeat(3, 1)  # 8 hit times offered to each
    drum = torch.tensor([[5, 2]]).repeat(3, 8, 1)
    intensity = torch.full((3, 8, 2), 0.5)
    score._store(envs, ticks, drum, intensity, KINDS.index("given"), lengths=torch.tensor([8, 3, 1]))
    assert score.score_length.tolist() == [16, 8, 3, 16, 1, 16]
    assert score.end_tick[envs].tolist() == [2500, 1250, 750]  # each from its own last hit time
    assert score.hit_ticks[2, :3].tolist() == [250, 500, 750] and (score.hit_ticks[2, 3:] == NO_TICK).all()
    assert score.drum_ids[2, :3].tolist() == [[2, 5]] * 3 and (score.drum_ids[2, 3:] == -1).all()
    assert (score.intensity[2, :3] == 0.5).all() and not score.intensity[2, 3:].any()
    assert (score.hit_ticks[4, 1:] == NO_TICK).all() and (score.drum_ids[4, 1:] == -1).all()
    assert torch.equal(score.hit_ticks[[0, 3, 5]], before[[0, 3, 5]])  # the others are untouched
    # The window ends with the score of each environment.
    goal, time, _ = score.future(torch.full((N,), 600, dtype=torch.int64))
    assert torch.allclose(time[1], torch.tensor([0.15, 0.4, 0.65, 0.9]))
    assert torch.allclose(time[2], torch.tensor([0.15, 0.0, 0.0, 0.0])) and goal[2, 0].sum() == 2 and not goal[2, 1:].any()
    assert not time[4].any() and not goal[4].any()


def test_kind_and_shortest_interval():
    score = make()
    assert score.kind.shape == (N,) and (score.kind == KINDS.index("random")).all()
    score.set(torch.tensor([3]), torch.tensor([[100]]), torch.tensor([[[0, -1]]]), torch.tensor([[[0.5, 0.0]]]))
    assert [KINDS[k] for k in score.kind.tolist()] == ["random"] * 3 + ["given"] + ["random"] * 2
    score.generate(torch.tensor([3]))
    assert (score.kind == KINDS.index("random")).all()
    assert score.min_interval_ticks == 300 and make(interval_s=(0.25, 0.4)).min_interval_ticks == 250


def test_slots_are_sorted_by_drum():
    score = make()
    # Given in the other order, the slots are sorted, the intensities with them.
    score.set(torch.tensor([0]), torch.tensor([[100]]), torch.tensor([[[5, 2]]]), torch.tensor([[[0.9, 0.1]]]))
    assert score.drum_ids[0, 0].tolist() == [2, 5] and torch.allclose(score.intensity[0, 0], torch.tensor([0.1, 0.9]))
    score.set(torch.tensor([0]), torch.tensor([[100]]), torch.tensor([[[-1, 4]]]), torch.tensor([[[0.0, 0.7]]]))
    assert score.drum_ids[0, 0].tolist() == [4, -1] and torch.allclose(score.intensity[0, 0], torch.tensor([0.7, 0.0]))
