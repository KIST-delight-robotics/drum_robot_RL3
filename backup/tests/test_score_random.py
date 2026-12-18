"""Tests of the random scores. They do not need the simulator.

    pytest tests/test_score_random.py
"""

import torch

from drum_robot.tasks.score import score_hands, score_random
from drum_robot.tasks.score.score import Score
from drum_robot.tasks.score.score_cfg import ScoreCfg

N = 6
NAMES = ["snare", "floor", "mid", "high", "hihat", "ride", "crash_r", "crash_l"]
DT = 0.001
ALL = torch.arange(N)
LEFT, RIGHT = 0, 1  # last axis of drum_ids

from test_score import HAND_POS, POS  # noqa: E402


def played(score):
    """(N, S) the drum of every hit time of scores with one drum at a time; checks that one hand plays it."""
    assert ((score.drum_ids >= 0).sum(dim=-1) == 1).all()
    return score.drum_ids.amax(dim=-1)


def make(**settings):
    """Random scores, stored. The buffers hold just the 16 hit times of one."""
    score = Score(ScoreCfg(**{"max_hits": 16, **settings}), N, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(ALL)
    return score


def test_what_generate_returns():
    score = make()
    before = score.hit_ticks.clone()
    cfg = ScoreCfg(num_hits=5, double_hit_probability=0.5)
    ticks, drum, intensity, lengths = score_random.generate(
        cfg, 3, score.generator, score.parts[0].allowed, score.parts[0].pair_allowed, score.hands, score.parts[0].lead_ticks, score.parts[0].interval_ticks)
    assert ticks.shape == (3, 5) and ticks.dtype == torch.int64
    assert drum.shape == (3, 5, 2) and drum.dtype == torch.int64
    assert intensity.shape == (3, 5, 2) and intensity.dtype == torch.float32
    assert lengths.tolist() == [5, 5, 5] and lengths.dtype == torch.int64
    assert (drum >= 0).any(dim=-1).all() and (intensity[drum < 0] == 0).all() and (intensity[drum >= 0] == 0.5).all()
    assert torch.equal(score.hit_ticks, before)  # it returns scores and stores nothing


def test_same_seed_same_scores():
    a, b, c = make(seed=3), make(seed=3), make(seed=4)
    assert torch.equal(a.hit_ticks, b.hit_ticks) and torch.equal(a.drum_ids, b.drum_ids)
    assert not torch.equal(a.hit_ticks, c.hit_ticks)


def test_environments_get_different_scores():
    score = make()
    assert len({tuple(row.tolist()) for row in score.hit_ticks}) == N
    assert len({tuple(row.tolist()) for row in played(score)}) == N


def test_times_ascend_within_the_interval():
    score = make()
    assert (score.hit_ticks[:, 0] == 500).all()  # lead-in 0.5 s
    gaps = score.hit_ticks[:, 1:] - score.hit_ticks[:, :-1]
    assert (gaps >= 300).all() and (gaps <= 600).all()
    assert (score.score_length == 16).all()
    assert torch.equal(score.end_tick, score.hit_ticks[:, -1] + 500)  # tail 0.5 s


def test_random_mode_uses_several_drums_one_per_hit():
    score = make()
    drum = played(score)  # no double hits by default
    assert (drum < 8).all() and all(len(set(row.tolist())) > 1 for row in drum)
    assert ((score.intensity == 0.5) == (score.drum_ids >= 0)).all() and not score.intensity[score.drum_ids < 0].any()


def test_intensity_range():
    score = make(intensity_range=(0.3, 0.8))
    used = score.intensity[score.drum_ids >= 0]
    assert (used >= 0.3).all() and (used <= 0.8).all() and len(set(used.tolist())) > 10
    assert not score.intensity[score.drum_ids < 0].any()  # 0 for the hand that does not play


def test_repeat_mode_keeps_one_drum():
    score = make(mode="repeat")
    drum = played(score)
    assert (drum == drum[:, :1]).all()
    assert len(set(drum[:, 0].tolist())) > 1  # not the same drum in every environment
    for env in range(N):  # both hands in turn, or the one hand that can play the drum
        right = (score.drum_ids[env, :, RIGHT] >= 0).tolist()
        hands = ScoreCfg().drum_hands[NAMES[drum[env, 0]]]
        assert right in ([False] * 16, [True] * 16) if hands != "both" else all(a != b for a, b in zip(right, right[1:]))
        assert hands == "both" or right[0] == (hands == "right")


def test_drums_can_be_left_out():
    score = make(drums=["snare", "mid"])
    assert set(played(score).flatten().tolist()) == {0, 2}


def test_double_hits():
    score = make(double_hit_probability=1.0, excluded_pairs=[("snare", "floor")])
    left, right = score.drum_ids[..., LEFT], score.drum_ids[..., RIGHT]
    assert (left >= 0).all() and (right >= 0).all() and (left != right).all()  # two different drums, one per hand
    assert not (((left == 0) & (right == 1)) | ((left == 1) & (right == 0))).any()  # snare with floor tom was excluded
    assert not torch.isin(left, torch.tensor([4, 5, 6])).any() and not (right == 7).any()  # each drum with a hand that can play it
    assert len(set(left.flatten().tolist())) > 2 and len(set(right.flatten().tolist())) > 4
    assert (score.intensity == 0.5).all()
    goal, _, intensity = score.future(torch.zeros(N, dtype=torch.int64), torch.zeros_like(score.drum_ids, dtype=torch.bool))
    assert (goal.sum(dim=-1) == 1).all() and (intensity == 0.5).all()
    assert torch.equal(goal[:, 0, RIGHT].argmax(dim=-1), right[:, 0])


def give(hits):
    """Hands for one score: hits = [(tick, drum) or (tick, drum, second drum)]. Returns [[left, right]] per hit."""
    hands = score_hands.tables(NAMES, ScoreCfg().drum_hands, POS, HAND_POS)
    ticks = torch.tensor([[hit[0] for hit in hits]])
    first = torch.tensor([[hit[1] for hit in hits]])
    second = torch.tensor([[hit[2] if len(hit) > 2 else -1 for hit in hits]])
    left, right = score_hands.sequential(ticks, first, second, hands)
    return torch.stack([left, right], dim=-1)[0].tolist()


def test_hands_one_after_the_other():
    snare, floor, mid, high, hihat, ride, crash_r, crash_l = range(8)
    # A drum hit again alternates; the left starts, being nearer to the snare.
    assert give([(500, snare), (800, snare), (1100, snare), (1400, snare)]) == [[snare, -1], [-1, snare], [snare, -1], [-1, snare]]
    # A drum that one hand only can play.
    assert give([(500, hihat), (800, hihat), (1100, crash_l), (1400, crash_l), (1700, ride), (2000, crash_r)]) == [
        [-1, hihat], [-1, hihat], [crash_l, -1], [crash_l, -1], [-1, ride], [-1, crash_r]]
    # Another drum: the hand that has to move slower. The left comes from the snare (0.30 m
    # in 0.6 s), the right from the ride (0.51 m in 0.3 s).
    assert give([(500, snare), (800, ride), (1100, high)]) == [[snare, -1], [-1, ride], [high, -1]]
    # Time counts, not the distance alone: the right has just hit the floor tom next to the
    # mid tom, the left has had all the time since the start.
    assert give([(500, floor), (550, mid)]) == [[-1, floor], [mid, -1]]
    # The same two drums with more time in between: the right hand has the time to go on.
    assert give([(500, floor), (2000, mid)]) == [[-1, floor], [-1, mid]]
    # A rest in between (no drum) is skipped.
    assert give([(500, snare), (800, -1), (1100, snare)]) == [[snare, -1], [-1, -1], [-1, snare]]


def test_hands_of_two_drums_at_once():
    snare, floor, mid, high, hihat, ride, crash_r, crash_l = range(8)
    assert give([(500, floor, snare)]) == [[snare, floor]]  # the drum further left to the left hand
    assert give([(500, snare, hihat)]) == [[snare, hihat]]  # the hi-hat is the right hand's, though it is further left
    assert give([(500, ride, crash_l)]) == [[crash_l, ride]]
    # Both hands have just played: the next drum goes to the hand that moves slower.
    assert give([(500, snare, ride), (800, high)]) == [[snare, ride], [high, -1]]
    hands = score_hands.tables(NAMES, ScoreCfg().drum_hands, POS, HAND_POS)
    assert not hands["pair"][4, 5] and not hands["pair"][5, 6] and not hands["pair"][4, 6]  # two drums of the right hand
    assert hands["pair"][0, 4] and hands["pair"][7, 5] and hands["pair"][0, 0]
