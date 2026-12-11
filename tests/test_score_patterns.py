"""Tests of the scores with a beat. They do not need the simulator.

    pytest tests/test_score_patterns.py
"""

import pytest
import torch

from drum_robot.tasks import score_patterns
from drum_robot.tasks.score import KINDS, NO_TICK, Score
from drum_robot.tasks.score_cfg import GRID_STEPS, ScoreCfg
from drum_robot.tasks.score_patterns import BACKBEAT, FILLS, GROOVES, RUDIMENTS, TIMEKEEPERS
from test_score import HAND_POS, POS

N = 300
NAMES = ["snare", "floor", "mid", "high", "hihat", "ride", "crash_r", "crash_l"]
DT = 0.001
ALL = torch.arange(N)
# The mix of the training after the first one.
HANDS = ScoreCfg().drum_hands  # "left", "right" or "both" per drum
MIX = {"repeat": 0.1, "rudiment": 0.1, "groove": 0.3, "groove_fill": 0.1, "syncopation": 0.1, "random": 0.3}


def make(kind=None, n=N, bpm=100, **settings):
    """Scores of one kind (or of the kinds a `kind_weights` setting names) at one tempo."""
    if kind is not None:
        settings["kind_weights"] = {kind: 1.0}
    score = Score(ScoreCfg(**{"bpm_range": (bpm, bpm), **settings}), n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    return score


def grid(score, env, bpm=100):
    """The score of an environment back on the grid: the drums of each of the 32 steps."""
    step = 30000 / bpm  # [ticks]
    out = [[] for _ in range(GRID_STEPS)]
    for i in range(int(score.score_length[env])):
        k = (int(score.hit_ticks[env, i]) - 500) / step
        assert abs(k - round(k)) < 1e-6 and not out[round(k)]
        out[round(k)] = [d for d in score.drum_ids[env, i].tolist() if d >= 0]
    return out


def sticking(score, env):
    """The hands of the hits of an environment, in time: "L", "R", or "B" for both at once."""
    drums = score.drum_ids[env, :int(score.score_length[env])]
    return "".join("B" if l >= 0 and r >= 0 else "L" if l >= 0 else "R" for l, r in drums.tolist())


def mirror(order):
    return order.translate(str.maketrans("LR", "RL"))


def fits_the_hands(score):
    """Every hit of every score is with a hand that can play its drum."""
    left, right = score.drum_ids[..., 0], score.drum_ids[..., 1]
    can_left = torch.tensor([HANDS[name] != "right" for name in NAMES])
    can_right = torch.tensor([HANDS[name] != "left" for name in NAMES])
    return bool((can_left[left.clamp(min=0)] | (left < 0)).all() and (can_right[right.clamp(min=0)] | (right < 0)).all())


def groove_bars():
    """Every groove with every timekeeper, as the drums of the 8 steps of a bar."""
    snare = NAMES.index(BACKBEAT)
    return [[sorted(([NAMES.index(keeper)] if t == "x" else []) + ([snare] if s == "x" else []))
             for t, s in zip(groove["T"], groove["S"])] for groove in GROOVES.values() for keeper in TIMEKEEPERS]


def test_what_generate_returns():
    score = make("groove")
    before = score.hit_ticks.clone()
    kind = torch.tensor([KINDS.index(name) for name in ("repeat", "rudiment", "groove", "groove_fill", "syncopation", "random")])
    ticks, drum, intensity, lengths = score_patterns.generate(
        score.cfg, kind, score.generator, score.pattern_tables, score.allowed, score.hands, score.lead_ticks, DT)
    assert ticks.shape == (6, 32) and ticks.dtype == torch.int64
    assert drum.shape == (6, 32, 2) and drum.dtype == torch.int64
    assert intensity.shape == (6, 32, 2) and intensity.dtype == torch.float32
    assert lengths.shape == (6,) and lengths.dtype == torch.int64 and (lengths >= 1).all() and (lengths <= 32).all()
    for env in range(6):  # within its length every hit time has a drum, and they ascend
        used = int(lengths[env])
        assert (drum[env, :used] >= 0).any(dim=-1).all() and (ticks[env, 1:used] > ticks[env, :used - 1]).all()
    assert (intensity[drum < 0] == 0).all() and (intensity[drum >= 0] == 0.5).all()
    assert torch.equal(score.hit_ticks, before)  # it returns scores and stores nothing


def test_first_training_equals_the_old_stage_a():
    cfg = ScoreCfg(kind_weights={"repeat": 1.0}, bpm_range=(100, 100), quarter_note_probability=1.0)
    new = Score(cfg, N, NAMES, POS, HAND_POS, DT, "cpu")
    old = Score(ScoreCfg(mode="repeat", interval_s=(0.6, 0.6)), N, NAMES, POS, HAND_POS, DT, "cpu")
    new.generate(ALL)
    old.generate(ALL)
    expected = 500 + 600 * torch.arange(16)  # 16 quarter notes at 100 BPM from 0.5 s on
    assert (new.hit_ticks[:, :16] == expected).all() and (new.hit_ticks[:, 16:] == NO_TICK).all()
    assert torch.equal(new.hit_ticks, old.hit_ticks) and torch.equal(new.end_tick, old.end_tick)
    assert (new.score_length == 16).all() and (new.end_tick == 10000).all()
    assert cfg.max_duration_s() == pytest.approx(10.0) and new.min_interval_ticks == 300
    drums = new.drum_ids[:, :16]
    drum = drums.amax(dim=-1)
    assert ((drums >= 0).sum(dim=-1) == 1).all() and (drum == drum[:, :1]).all()  # one drum per score, one hand per hit
    assert set(drum[:, 0].tolist()) == set(range(8))  # every drum, in different environments
    assert ((new.intensity[:, :16] == 0.5) == (drums >= 0)).all() and not new.intensity[new.drum_ids < 0].any()
    assert (new.kind == KINDS.index("repeat")).all()


def test_grid_times_do_not_drift():
    for bpm in (60, 77, 100, 120, 140):
        score = make("repeat", n=4, bpm=bpm, quarter_note_probability=0.0)  # a hit on every step
        assert (score.score_length == 32).all()
        exact = 500 + torch.arange(32, dtype=torch.float64) * 30000 / bpm
        assert ((score.hit_ticks[0] - exact).abs() <= 0.5).all()
        assert (score.hit_ticks == score.hit_ticks[0]).all()
        assert score.end_tick[0] == score.hit_ticks[0, -1] + 500
    assert make("repeat", n=4, bpm=140, quarter_note_probability=0.0).hit_ticks[0, -1] == 500 + 6643  # 31 * 214.2857 ms


def test_tempo_is_drawn_per_score():
    score = make("repeat", bpm_range=(60, 120), quarter_note_probability=0.0)
    steps = score.hit_ticks[:, 1] - score.hit_ticks[:, 0]
    assert (steps >= 250).all() and (steps <= 500).all() and len(set(steps.tolist())) > 20
    assert score.min_interval_ticks == 250 and score.cfg.max_duration_s() == pytest.approx(0.5 + 31 * 0.5 + 0.5)


def test_repeat_in_quarter_and_eighth_notes():
    score = make("repeat")  # half of them in quarter notes
    assert set(score.score_length.tolist()) == {16, 32}
    for env in range(20):
        played = grid(score, env)
        every = 2 if score.score_length[env] == 16 else 1
        drum = played[0]
        assert len(drum) == 1 and all(played[k] == (drum if k % every == 0 else []) for k in range(32))
    # The hands take turns, either one first; a drum of one hand stays with it.
    starts = set()
    for env in range(N):
        order, hands = sticking(score, env), HANDS[NAMES[score.drum_ids[env, 0].max()]]
        if hands == "both":
            assert order in ("LR" * 16, "RL" * 16, "LR" * 8, "RL" * 8)
            starts.add(order[0])
        else:
            assert set(order) == {"L" if hands == "left" else "R"}
    assert starts == {"L", "R"} and fits_the_hands(score)


def test_rudiments():
    score = make("rudiment", quarter_note_probability=0.0)
    orders = list(RUDIMENTS.values()) + [mirror(order) for order in RUDIMENTS.values()]
    seen, drums = set(), set()
    for env in range(N):
        played = grid(score, env)
        assert all(step == played[0] for step in played)  # one drum
        assert HANDS[NAMES[played[0][0]]] == "both"
        drums.add(played[0][0])
        order = sticking(score, env)
        assert order[:8] in orders and order == order[:8] * 4
        seen.add(order[:8])
    assert seen == set(orders)  # every rudiment, starting with either hand
    assert drums == {i for i, name in enumerate(NAMES) if HANDS[name] == "both"}
    # In quarter notes the order takes two bars.
    score = make("rudiment", quarter_note_probability=1.0)
    played = grid(score, 0)
    assert all(played[k] == [] for k in range(1, 32, 2)) and score.score_length[0] == 16
    order = sticking(score, 0)
    assert order[:8] in orders and order == order[:8] * 2


def test_grooves():
    score = make("groove")
    bars = groove_bars()
    seen = set()
    for env in range(N):
        played = [sorted(step) for step in grid(score, env)]
        assert played[:8] in bars and played == played[:8] * 4
        seen.add(bars.index(played[:8]))
    assert seen == set(range(len(bars)))  # every groove on the hi-hat and on the ride
    # The snare with the left hand, the time keeper with the right.
    left, right = score.drum_ids[..., 0], score.drum_ids[..., 1]
    keepers = torch.tensor([NAMES.index(name) for name in TIMEKEEPERS])
    assert ((left == NAMES.index(BACKBEAT)) | (left < 0)).all() and (torch.isin(right, keepers) | (right < 0)).all()
    assert (score.kind == KINDS.index("groove")).all()
    # The steps without a hit are left out: the offbeat groove starts on its second step.
    lengths = set(score.score_length.tolist())
    assert lengths == {32, 24}  # a hit on every step, or the offbeat groove: 6 of the 8 steps of a bar
    assert set(score.hit_ticks[:, 0].tolist()) == {500, 800}


def test_groove_with_a_fill():
    score = make("groove_fill")
    bars = groove_bars()
    fills = [[[] if name is None else [NAMES.index(name)] for name in bar] for bar in FILLS.values()]
    seen = set()
    for env in range(N):
        played = [sorted(step) for step in grid(score, env)]
        assert played[:8] in bars and played[:24] == played[:8] * 3
        assert played[24:] in fills
        seen.add(fills.index(played[24:]))
        hits = sum(bool(step) for step in played[24:])
        assert sticking(score, env)[-hits:] in ("LR" * (hits // 2), "RL" * (hits // 2))  # the hands take turns in the fill
        assert set(sticking(score, env)[:-hits]) <= {"L", "R", "B"}
    assert seen == set(range(len(fills))) and fits_the_hands(score)
    assert {sticking(score, env)[-1] for env in range(N)} == {"L", "R"}


def test_syncopation():
    score = make("syncopation")
    drums_used = set()
    for env in range(N):
        played = grid(score, env)
        bar = played[:8]
        assert played == bar * 4  # one bar, repeated
        assert all(len(step) <= 1 for step in bar)  # one drum at a time
        assert any(bar[k] for k in (1, 3, 5, 7))  # a hit off the beat
        assert not all(bar[k] for k in (0, 2, 4, 6))  # a rest on the beat
        on_beat = {bar[k][0] for k in (0, 2, 4, 6) if bar[k]}
        off_beat = {bar[k][0] for k in (1, 3, 5, 7) if bar[k]}
        assert len(on_beat) <= 1 and len(off_beat) == 1
        drums_used.add(len(on_beat | off_beat))
    assert drums_used == {1, 2}
    assert len({tuple(bool(step) for step in grid(score, env)[:8]) for env in range(N)}) > 30  # many different bars
    assert len(set(score.hit_ticks[:, 0].tolist())) > 1  # the first step is not always played
    # One hand per hit, one that can play the drum; a two-handed drum hit again changes hands.
    assert fits_the_hands(score) and ((score.drum_ids >= 0).sum(dim=-1) <= 1).all()
    both_used = 0
    for env in range(N):
        order = sticking(score, env)
        drums = score.drum_ids[env, :len(order)].amax(dim=-1).tolist()
        for k in range(1, len(order)):
            if drums[k] == drums[k - 1] and HANDS[NAMES[drums[k]]] == "both":
                assert order[k] != order[k - 1]
        both_used += set(order) == {"L", "R"}
    assert both_used > N // 2


def test_mix_of_kinds():
    n = 4000
    score = make(n=n, kind_weights=MIX, bpm_range=(60, 120))
    share = {name: (score.kind == KINDS.index(name)).float().mean().item() for name in KINDS}
    assert share["given"] == 0
    for name, weight in MIX.items():
        assert share[name] == pytest.approx(weight, abs=0.03)
    # Random scores are as they were: 16 hit times, 0.3 to 0.6 s apart, from 0.5 s on.
    random = score.kind == KINDS.index("random")
    ticks = score.hit_ticks[random]
    gaps = ticks[:, 1:16] - ticks[:, :15]
    assert (score.score_length[random] == 16).all() and (ticks[:, 0] == 500).all() and (gaps >= 300).all() and (gaps <= 600).all()
    # Every score: padding after its length, at most two different drums per hit time, the end after its last hit.
    used = torch.arange(32) < score.score_length[:, None]
    assert (score.hit_ticks[~used] == NO_TICK).all() and (score.drum_ids[~used] == -1).all() and not score.intensity[~used].any()
    assert (score.drum_ids[used] >= 0).any(dim=-1).all() and (score.intensity[score.drum_ids >= 0] == 0.5).all()
    assert fits_the_hands(score)
    assert (score.drum_ids[..., 0] != score.drum_ids[..., 1])[used].all()
    last = score.hit_ticks.gather(1, score.score_length[:, None] - 1).squeeze(1)
    assert torch.equal(score.end_tick, last + 500) and (score.end_tick * DT <= score.cfg.max_duration_s() + 1e-9).all()
    assert len(set(score.score_length.tolist())) > 5 and score.min_interval_ticks == 250
    gaps = score.hit_ticks[:, 1:] - score.hit_ticks[:, :-1]
    assert (gaps[used[:, 1:]] >= 250).all()
    # A kind without a share is not made.
    score = make(n=500, kind_weights={"groove": 1.0, "random": 1.0, "repeat": 0.0})
    assert set(score.kind.tolist()) == {KINDS.index("groove"), KINDS.index("random")}


def test_same_seed_and_new_scores_for_some_environments():
    a, b, c = make(kind_weights=MIX, seed=3), make(kind_weights=MIX, seed=3), make(kind_weights=MIX, seed=4)
    assert torch.equal(a.hit_ticks, b.hit_ticks) and torch.equal(a.drum_ids, b.drum_ids) and torch.equal(a.kind, b.kind)
    assert not torch.equal(a.hit_ticks, c.hit_ticks)
    ticks, drums, kind = a.hit_ticks.clone(), a.drum_ids.clone(), a.kind.clone()
    some = torch.arange(0, N, 3)
    a.generate(some)
    keep = torch.ones(N, dtype=torch.bool)
    keep[some] = False
    assert torch.equal(a.hit_ticks[keep], ticks[keep]) and torch.equal(a.drum_ids[keep], drums[keep]) and torch.equal(a.kind[keep], kind[keep])
    assert not torch.equal(a.hit_ticks[some], ticks[some])


def test_drums_to_use():
    score = make("rudiment", drums=["snare", "mid", "hihat"])  # the hi-hat is not for both hands
    assert set(score.drum_ids.flatten().tolist()) == {-1, 0, 2}
    score = make("syncopation", drums=["floor"])  # one drum only: no second one to take
    assert set(score.drum_ids.flatten().tolist()) == {-1, 1}


@pytest.mark.parametrize("settings", [
    {"kind_weights": {}}, {"kind_weights": {"waltz": 1.0}}, {"kind_weights": {"given": 1.0}},
    {"kind_weights": {"groove": -1.0}}, {"kind_weights": {"groove": 0.0}}, {"kind_weights": {"groove": float("nan")}},
    {"bpm_range": (120, 60)}, {"bpm_range": (0, 60)}, {"bpm_range": (60.5, 120)}, {"bpm_range": (60,)},
    {"quarter_note_probability": 1.5},
])
def test_bad_settings_are_refused(settings):
    with pytest.raises(ValueError):
        ScoreCfg(**settings)


@pytest.mark.parametrize("settings", [
    {"kind_weights": {"groove": 1.0}, "max_hits": 16},  # the grid does not fit
    {"kind_weights": {"groove": 1.0}, "excluded_pairs": [("hihat", "snare")]},  # the grooves need this pair
    {"kind_weights": {"groove": 1.0}, "drums": ["snare", "ride", "floor"]},  # no hi-hat
    {"kind_weights": {"groove_fill": 1.0}, "drums": ["snare", "hihat", "ride", "high", "mid"]},  # no floor tom for the fills
    {"kind_weights": {"rudiment": 1.0}, "drums": ["hihat", "crash_l"]},  # needs a drum for both hands
    {"kind_weights": {"groove": 1.0}, "drum_hands": {**HANDS, "snare": "right"}},  # the grooves play the snare with the left
    {"kind_weights": {"groove": 1.0}, "drum_hands": {**HANDS, "ride": "left"}},  # and the ride with the right
    {"kind_weights": {"repeat": 1.0}, "bpm_range": (60, 100000)},  # a step shorter than a physics step
])
def test_settings_that_do_not_fit_are_refused(settings):
    with pytest.raises(ValueError):
        Score(ScoreCfg(**settings), N, NAMES, POS, HAND_POS, DT, "cpu")


def test_what_is_switched_off_is_not_checked():
    # No hi-hat, but no groove either.
    make("repeat", drums=["snare", "floor"])
    make("random", excluded_pairs=[("hihat", "snare")], max_hits=16)
