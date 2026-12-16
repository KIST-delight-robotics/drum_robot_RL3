"""Tests of the scores with a beat. They do not need the simulator.

    pytest tests/test_score_patterns.py
"""

import dataclasses

import pytest
import torch

from drum_robot.tasks.score import score_patterns
from drum_robot.tasks.score.score import KINDS, NO_TICK, Score, max_duration_s
from drum_robot.tasks.score.score_cfg import GRID_STEPS, ScoreCfg
from drum_robot.tasks.score.score_patterns import BACKBEAT, FILLS, GROOVES, RUDIMENTS, TIMEKEEPERS
from drum_robot.tasks.score import stages
from drum_robot.tasks.score.common import natural
from drum_robot.tasks.score.stages import STAGES, mix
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
        score.cfg, kind, score.generator, score.parts[0].pattern_tables, score.parts[0].allowed, score.hands, score.parts[0].lead_ticks, DT)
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


def test_stage_1():
    """Stage 1: one drum, one hand, 16 hits, the 12 pairs (drum, hand) about as often, four
    tempi times quarter, eighth and sixteenth notes, with a rest before and after."""
    cfg = STAGES[1]
    n = 2400
    score = Score(cfg, n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    intervals, pairs = set(), {}
    for env in range(n):
        length = int(score.score_length[env])
        assert length == 16
        ticks = score.hit_ticks[env, :length]
        assert ticks[0] == 2500 and (score.hit_ticks[env, length:] == NO_TICK).all()
        gaps = {int(x) for x in ticks.diff()}
        step = min(gaps)
        assert max(gaps) - step <= 1  # each step rounded by itself
        assert any(abs(60000 / bpm / notes - step) <= 1 for bpm in (60, 80, 100, 120) for notes in (1, 2, 4)), step
        intervals.add(round(step / 5))
        drums = score.drum_ids[env, :length]
        right = bool(drums[0, 1] >= 0)
        played = drums[:, int(right)]
        assert (played == played[0]).all() and (drums[:, 1 - int(right)] == -1).all()  # one drum, one hand
        pair = (NAMES[int(played[0])], "right" if right else "left")
        assert HANDS[pair[0]] in ("both", pair[1])
        pairs[pair] = pairs.get(pair, 0) + 1
        assert int(score.end_tick[env]) == int(ticks[-1]) + 2000
    # 12 kinds less a sixteenth at 120 BPM (natural.py), 9 intervals: a sixteenth at 60 is an
    # eighth at 120, an eighth at 60 a quarter at 120.
    assert len(intervals) == 9 and 25 not in intervals
    # The crashes only in quarter notes (natural.py: CRASH_INTERVAL_S); a score left out is
    # drawn again from all the pairs, so they come up about half as often as the others.
    assert len(pairs) == 12
    crash = {pair: count for pair, count in pairs.items() if pair[0] in natural.CRASHES}
    rest = [count for pair, count in pairs.items() if pair[0] not in natural.CRASHES]
    assert min(rest) > max(rest) * 0.75 and all(0.3 * min(rest) < count < 0.8 * min(rest) for count in crash.values())
    assert score.min_interval_ticks == 125  # a sixteenth at 120 BPM
    assert cfg.max_duration_s() == pytest.approx(2.5 + 15.0 + 2.0)


def test_stage_2():
    """Stage 2: one of the four drums both hands play, the hands taking turns, either first."""
    n = 1200
    score = Score(STAGES[2], n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    drums, first = set(), set()
    for env in range(n):
        length = int(score.score_length[env])
        assert length == 16 and score.hit_ticks[env, 0] == 2500
        hits = score.drum_ids[env, :length]
        right = hits[:, 1] >= 0
        assert ((hits >= 0).sum(dim=1) == 1).all() and (right[1:] != right[:-1]).all()  # one hand at a time, in turns
        played = hits.max(dim=1).values
        assert (played == played[0]).all()
        drums.add(NAMES[int(played[0])])
        first.add(bool(right[0]))
    # Only the drums both hands play in one waist mode (common/waist_reach.py).
    assert drums == {"snare", "floor"} and first == {False, True}
    assert score.min_interval_ticks == 125


def test_a_mix_of_stages():
    """Each new score comes from one stage of the mix, by its weight, with that stage's tail
    and the windows hidden until its reveal_s before the first hit."""
    other = dataclasses.replace(STAGES[2], tail_s=1.0, reveal_s=0.5, lead_in_s=1.5)
    n = 3000
    score = Score(((0.25, STAGES[1]), (0.75, other)), n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    from_2 = score.part == 1
    assert 0.70 < from_2.float().mean() < 0.80
    assert (score.hit_ticks[from_2, 0] == 1500).all() and (score.hit_ticks[~from_2, 0] == 2500).all()
    last = score.hit_ticks.gather(1, score.score_length[:, None] - 1).squeeze(1)
    assert torch.equal(score.end_tick, last + torch.where(from_2, 1000, 2000))
    assert torch.equal(score.reveal_ticks, torch.where(from_2, 500, 1000))
    # Stage 1 pieces use one hand, stage 2 pieces take turns.
    one_hand = ((score.drum_ids[:, :16] >= 0).sum(dim=1) == 0).any(dim=1)
    assert torch.equal(one_hand, ~from_2)
    # A new score for some environments only: they may change stage, the others keep theirs.
    before = score.hit_ticks.clone()
    score.generate(torch.tensor([0, 1, 2]))
    assert torch.equal(score.hit_ticks[3:], before[3:])
    assert stages.mix([1]) is STAGES[1] and stages.mix([1, 2]) == ((1.0, STAGES[1]), (1.0, STAGES[2]))
    assert max_duration_s(stages.mix([1, 2])) == pytest.approx(19.5)
    with pytest.raises(ValueError):
        Score(((1.0, STAGES[1]), (1.0, dataclasses.replace(STAGES[2], max_hits=40))), n, NAMES, POS, HAND_POS, DT, "cpu")
    with pytest.raises(ValueError):
        stages.mix([1, 9])


def test_stage_3():
    """Stage 3: one hand, a new drum it can play every 4 hits, never the same twice in a row."""
    n = 2000
    score = Score(STAGES[3], n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    hands, drums = {}, {"left": set(), "right": set()}
    for env in range(n):
        length = int(score.score_length[env])
        assert length == 16 and score.hit_ticks[env, 0] == 2500
        hits = score.drum_ids[env, :length]
        right = bool(hits[0, 1] >= 0)
        side = "right" if right else "left"
        played = hits[:, int(right)]
        assert (hits[:, 1 - int(right)] == -1).all() and (played >= 0).all()  # one hand
        groups = played.view(4, 4)
        assert (groups == groups[:, :1]).all()  # 4 hits per drum
        assert (groups[1:, 0] != groups[:-1, 0]).all()  # never the same drum twice in a row
        for drum in groups[:, 0].tolist():
            assert HANDS[NAMES[drum]] in ("both", side)
            drums[side].add(NAMES[drum])
        hands[side] = hands.get(side, 0) + 1
    assert 0.45 < hands["left"] / n < 0.55
    assert score.min_interval_ticks == 250  # an eighth at 120 BPM: no sixteenths
    assert drums["left"] == {"snare", "floor", "mid", "high", "crash_l"}
    assert drums["right"] == {"snare", "floor", "mid", "high", "hihat", "ride", "crash_r"}
    with pytest.raises(ValueError):
        ScoreCfg(drum_change_every=(0,))


def test_stage_4():
    """Stage 4: the hands take turns, each moving over its own drums every 1, 2, 4 or 8 of
    its own hits (8: one drum throughout), the period drawn for each hand by itself."""
    n = 3000
    score = Score(STAGES[4], n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    periods, first, met = set(), set(), 0
    for env in range(n):
        length = int(score.score_length[env])
        assert length == 16 and score.hit_ticks[env, 0] == 2500
        hits = score.drum_ids[env, :length]
        right = hits[:, 1] >= 0
        assert ((hits >= 0).sum(dim=1) == 1).all() and (right[1:] != right[:-1]).all()  # one at a time, in turns
        first.add(bool(right[0]))
        own = {}
        for side, hand in (("left", 0), ("right", 1)):
            drums = hits[hits[:, hand] >= 0, hand]
            assert len(drums) == 8
            assert all(HANDS[NAMES[d]] in ("both", side) for d in drums.tolist())
            # The period: the shortest run of one drum that does not end the hand's hits.
            runs, start = [], 0
            for i in range(1, 9):
                if i == 8 or drums[i] != drums[i - 1]:
                    runs.append(i - start)
                    start = i
            k = min(runs[:-1]) if len(runs) > 1 else 8
            assert all(run == k for run in runs[:-1]) and runs[-1] <= k  # never the same drum twice in a row
            periods.add((side, k))
            own[side] = drums
        met += bool((own["left"] == own["right"]).any())  # both hands on one drum at some point
    assert first == {False, True}
    assert {k for side, k in periods if side == "left"} == {1, 2, 4, 8} and {k for side, k in periods if side == "right"} == {1, 2, 4, 8}
    assert met > 0 and score.min_interval_ticks == 125
    # Without the rules of natural.py such scores come up.
    free = Score(dataclasses.replace(STAGES[4], natural=False), n, NAMES, POS, HAND_POS, DT, "cpu")
    free.generate(torch.arange(n))
    assert free.parts[0].unnatural(free.hit_ticks, free.drum_ids, free.score_length).any()


@pytest.mark.parametrize("stage", sorted(STAGES))
def test_stages_leave_out_what_drummers_do_not_play(stage):
    """common/natural.py, checked hit by hit on the scores of every stage."""
    n = 1500
    score = Score(STAGES[stage], n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    assert not score.parts[0].unnatural(score.hit_ticks, score.drum_ids, score.score_length).any()
    for env in range(n):
        length = int(score.score_length[env])
        ticks, hits = score.hit_ticks[env, :length].tolist(), score.drum_ids[env, :length].tolist()
        for a, b in zip(hits[:-1], hits[1:]):  # a hit and the next one by the other hand
            if (a[0] >= 0) != (b[0] >= 0):
                left, right = (a[0], b[1]) if a[0] >= 0 else (b[0], a[1])
                assert natural.pair_ok(NAMES[left], NAMES[right]), (NAMES[left], NAMES[right])
        for hand in range(2):
            mine = [(t, h[hand]) for t, h in zip(ticks, hits) if h[hand] >= 0]
            for (t0, d0), (t1, d1) in zip(mine[:-1], mine[1:]):
                assert t1 - t0 >= 130  # no hand faster than 0.13 s
            crashes = [t for t, d in mine if NAMES[d] in natural.CRASHES]
            assert all(t1 - t0 >= 450 for t0, t1 in zip(crashes[:-1], crashes[1:]))
            # A drum left after fewer than 4 hits: the next one is near.
            runs = []
            for t, d in mine:
                if runs and runs[-1][0] == d:
                    runs[-1][1] += 1
                else:
                    runs.append([d, 1])
            for (d0, count), (d1, _) in zip(runs[:-1], runs[1:]):
                if count < natural.QUICK_MOVE_HITS:
                    assert torch.dist(POS[d0], POS[d1]) <= natural.NEAR_M + 1e-6, (NAMES[d0], NAMES[d1])


def test_stage_0_has_nothing_to_play():
    score = Score(STAGES[0], 200, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(200))
    assert (score.drum_ids < 0).all() and (score.intensity == 0).all() and (score.score_length == 1).all()
    assert (score.kind == KINDS.index("rest")).all()
    lead, tail = round(STAGES[0].lead_in_s / DT), round(STAGES[0].tail_s / DT)
    rest = score.end_tick - tail - lead  # [ticks]
    assert (rest >= round(4.0 / DT)).all() and (rest <= round(8.0 / DT)).all() and rest.unique().numel() > 50
    assert max_duration_s(STAGES[0]) == pytest.approx(STAGES[0].lead_in_s + 8.0 + STAGES[0].tail_s)
    # Mixed with a stage that plays: some of each.
    mixed = Score(mix([0, 1], [1, 3]), 400, NAMES, POS, HAND_POS, DT, "cpu")
    mixed.generate(torch.arange(400))
    rests = mixed.kind == KINDS.index("rest")
    assert 50 < rests.sum() < 150 and (mixed.drum_ids[rests] < 0).all() and (mixed.drum_ids[~rests] >= 0).any(dim=-1).any(dim=-1).all()
