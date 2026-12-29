"""tasks/score.py and tasks/stages: Sheets to hit tensors, the stages, the windows. No simulator needed."""

import math
from fractions import Fraction

import pytest
import torch

from drum_robot.tasks import stages
from drum_robot.tasks.score import NO_TICK, Score, ScoreCfg, sheet2tensor
from drum_robot.tasks.stages import StageCfg
from score.base import DRUMS, EIGHTH, QUARTER, TWO_HAND_RULE, Meter, Note, Rest, Sheet, Tempo, Track

NAMES = list(DRUMS)
DT = 0.001
N = 4


def small(stage_numbers=(1,), weights=None, **changes):
    mix = stages.replace_all(stages.mix(list(stage_numbers), weights), **changes)
    return Score(ScoreCfg(stages=mix, max_hits=16), N, NAMES, 8, DT, "cpu")


def test_sheet2tensor_hands_at_one_start_share_a_hit_time():
    left = Track("l", (Note(QUARTER, "snare", 0.5, "L"), Rest(QUARTER), Note(QUARTER, "floor", 0.7, "L")))
    right = Track("r", (Note(QUARTER, "hihat", 0.9, "R"), Note(QUARTER, "hihat", 0.9, "R")))
    ticks, drum, intensity, lengths, rest, rests = sheet2tensor([Sheet(Tempo(120), Meter(), (left, right))], NAMES, DT, lead_ticks=100)
    assert ticks[0].tolist() == [100, 600, 1100] and lengths.tolist() == [3]
    snare, floor, hihat = NAMES.index("snare"), NAMES.index("floor"), NAMES.index("hihat")
    assert drum[0].tolist() == [[snare, hihat], [-1, hihat], [floor, -1]]
    assert intensity[0, 0].tolist() == pytest.approx([0.5, 0.9]) and intensity[0, 1, 0] == 0
    assert rests[0, :, 0].tolist() == [600] and rests[0, :, 1].tolist() == [NO_TICK]  # the left's rest at beat 2


def test_sheet2tensor_pads_and_refuses():
    one = Sheet(Tempo(60), Meter(), (Track("t", (Note(QUARTER, "snare", 0.5, "R"),)),))
    two = Sheet(Tempo(60), Meter(), (Track("t", (Note(QUARTER, "snare", 0.5, "R"),) * 2),))
    ticks, drum, _, lengths, _, _ = sheet2tensor([one, two], NAMES, DT)
    assert lengths.tolist() == [1, 2] and ticks[0, 1] == NO_TICK and (drum[0, 1] == -1).all()
    with pytest.raises(ValueError):  # two notes of one hand at one start
        sheet2tensor([Sheet(Tempo(60), Meter(), (Track("a", (Note(QUARTER, "snare", 0.5, "R"),)),
                                                  Track("b", (Note(QUARTER, "floor", 0.5, "R"),))))], NAMES, DT)
    with pytest.raises(ValueError):  # no hand
        sheet2tensor([Sheet(Tempo(60), Meter(), (Track("t", (Note(QUARTER, "snare", 0.5),)),))], NAMES, DT)
    with pytest.raises(ValueError):  # no such drum
        sheet2tensor([Sheet(Tempo(60), Meter(), (Track("t", (Note(QUARTER, "gong", 0.5, "R"),)),))], NAMES, DT)
    with pytest.raises(ValueError):  # more hit times than max_hits
        sheet2tensor([two], NAMES, DT, max_hits=1)


def test_sheet_without_a_note_is_one_hit_time_at_its_end():
    rest = Sheet(Tempo(120), Meter(), (Track("t", (Rest(QUARTER),) * 8),))  # 4 s
    ticks, drum, intensity, lengths, _, rests = sheet2tensor([rest], NAMES, DT, lead_ticks=2500)
    assert ticks.tolist() == [[6500]] and drum.tolist() == [[[-1, -1]]] and lengths.tolist() == [1] and intensity.sum() == 0
    assert rests.tolist() == [[[2500, 2500]]]  # 8 rests in a row are one, of both hands (no note in the track)


def test_stage_zero_is_every_rest_sheet_once():
    module = StageCfg("zero").module
    sheets = module.sheets()
    assert len(sheets) == 39  # 13 tempi x 3 rest lengths
    assert all(s.notes() == [] and len(s.tracks[0].events) == 16 for s in sheets)
    assert len({(s.tempo.bpm, s.tracks[0].events[0].length) for s in sheets}) == 39
    assert min(s.seconds for s in sheets) == pytest.approx(2.0) and max(s.seconds for s in sheets) == pytest.approx(16.0)


def test_stage_one_is_every_variation_once():
    module = StageCfg("one").module
    sheets = module.sheets()
    assert len(sheets) == 3744  # 8 drums x 2 hands x 13 tempi x 3 lengths x 6 intensities, none left out
    for sheet in sheets[:50]:
        notes = sheet.notes()
        assert len(notes) == 16 and len({(n.instrument, n.hand) for _, _, n in notes}) == 1
        assert len({n.intensity for _, _, n in notes}) == 1


def test_stage_far_is_stage_one_for_the_far_pairs():
    module = StageCfg("far").module
    sheets = module.sheets()
    assert len(sheets) == 2 * 13 * 3 * 6 and stages.MODULES[9] == "far" and stages.EXTRA == ("far",)
    pairs = {next((n.hand, n.instrument) for _, _, n in s.notes()) for s in sheets}
    assert pairs == {("L", "ride"), ("L", "crash_r")}
    # The same sheets as those of stage 1 for these pairs.
    one = {(n.hand, n.instrument, s.tempo.bpm, s.seconds, n.intensity) for s in StageCfg("one").module.sheets() for _, _, n in s.notes()[:1]}
    assert all((n.hand, n.instrument, s.tempo.bpm, s.seconds, n.intensity) in one for s in sheets for _, _, n in s.notes()[:1])


def test_stage_two_hands_take_turns():
    sheets = StageCfg("two").module.sheets()
    assert len(sheets) == 3744  # 8 drums x 2 starting hands x 13 tempi x 3 lengths x 6 intensities
    for sheet in sheets[:50]:
        notes = sheet.notes()
        assert len(notes) == 16 and len({n.instrument for _, _, n in notes}) == 1
        hands = [n.hand for _, _, n in notes]
        assert hands[::2] == [hands[0]] * 8 and hands[1::2] == [hands[1]] * 8 and hands[0] != hands[1]

@pytest.mark.parametrize("name, base", [("three", "one"), ("four", "two")])
def test_stages_with_rests(name, base):
    module, base_module = StageCfg(name).module, StageCfg(base).module
    assert len(module.VARIATIONS) == 3 * len(base_module.VARIATIONS) == 11232
    assert module.VARIATIONS == StageCfg(name).module.with_rests(base_module.VARIATIONS, 3, 4, module.SEED)  # the same each time
    for k in range(0, 300, 3):
        three = module.VARIATIONS[k:k + 3]
        assert len({v["rests"] for v in three}) == 3 and all(len(v["rests"]) == 4 for v in three)
        assert {key: value for key, value in three[0].items() if key != "rests"} == base_module.VARIATIONS[k // 3]
        notes = module.sheet(three[0]).notes()
        assert len(notes) == 12 and len({n.instrument for _, _, n in notes}) == 1


def test_stage_five_moves_one_hand_between_two_drums():
    module = StageCfg("five").module
    assert len(module.VARIATIONS) == 56 * 2 * 13 * 2 * 6 * 2 == 34944
    for v in module.VARIATIONS[::997]:
        notes = [n for _, _, n in module.sheet(v).notes()]
        a, b = v["drums"]
        k = v["every"]
        assert [n.instrument for n in notes] == ([a] * k + [b] * k) * (8 // k)
        assert {n.hand for n in notes} == {v["hand"]} and v["length"] in (Fraction(1), Fraction(1, 2))


def test_rest_before_each_hit_in_quarter_notes():
    """A hand's rest is counted from the end of its note before, in quarter notes, whatever
    the rests are made of: four sixteenth rests are one quarter."""
    from score.base import SIXTEENTH
    right = Track("r", (Note(EIGHTH, "snare", 0.5, "R"),) + (Rest(SIXTEENTH),) * 4 + (Note(QUARTER, "snare", 0.5, "R"),)
                  + (Rest(EIGHTH),) * 2 + (Note(QUARTER, "snare", 0.5, "R"),))
    left = Track("l", (Rest(Fraction(7, 2)), Note(QUARTER, "mid", 0.5, "L")))
    for tempo in (60, 120):
        _, drum, _, _, rest, _ = sheet2tensor([Sheet(Tempo(tempo), Meter(), (right, left))], NAMES, DT)
        assert rest[0, :, 1].tolist() == [math.inf, 1.0, 1.0]  # hits at 0, 1.5 and 3.5
        assert rest[0, :, 0].tolist() == [0.0, 0.0, math.inf]  # the left's first note, at 3.5


def test_stage_six_plays_both_hands_at_once():
    from drum_robot.tasks.score import sheet2tensor
    module = StageCfg("six").module
    assert len(module.PAIRS) == 29 and all(left != right for left, right in module.PAIRS)
    assert not module.WIDE & set(module.PAIRS) and module.WIDE <= set(TWO_HAND_RULE)
    assert len(module.VARIATIONS) == 29 * 13 * 3 * 6 == 6786
    for v in module.VARIATIONS[::499]:
        ticks, drum, _, lengths, _, _ = sheet2tensor([module.sheet(v)], list(DRUMS), DT)
        assert lengths.item() == 16  # one hit time per note pair
        left, right = (DRUMS.index(d) for d in v["drums"])
        assert drum[0, :, 0].tolist() == [left] * 16 and drum[0, :, 1].tolist() == [right] * 16


def test_stage_seven_takes_turns_on_two_drums():
    module = StageCfg("seven").module
    assert len(module.PAIRS) == 32 and all(left != right for left, right in module.PAIRS)
    assert len(module.VARIATIONS) == 32 * 13 * 3 * 6 == 7488
    for v in module.VARIATIONS[::499]:
        notes = [n for _, _, n in module.sheet(v).notes()]
        left, right = v["drums"]
        assert [(n.hand, n.instrument) for n in notes] == [("R", right), ("L", left)] * 8


def test_stage_eight_fills_and_joins():
    from score.base import LEFT_TO_RIGHT
    module = StageCfg("eight").module
    fills = [v for v in module.VARIATIONS if v["kind"] == "fill"]
    joins = [v for v in module.VARIATIONS if v["kind"] == "join"]
    assert len(fills) == 70 * 2 * 13 * 3 * 6 == 32760 and len(joins) == (32 * 2 - 2) * 2 * 13 * 3 * 6 == 29016
    for v in fills[::997]:
        notes = [n for _, _, n in module.sheet(v).notes()]
        k = v["every"]
        assert len(notes) == 4 * k and [n.hand for n in notes] == ["R", "L"] * (2 * k)
        assert [n.instrument for n in notes] == [d for d in v["drums"] for _ in range(k)]
        assert [LEFT_TO_RIGHT.index(d) for d in v["drums"]] == sorted(LEFT_TO_RIGHT.index(d) for d in v["drums"])
    from score.base import CROSSED
    assert not [v for v in joins if v["mover"] == "L" and v["drums"] in CROSSED]  # the left would pass under the right arm
    for v in joins[::997]:
        notes = [n for _, _, n in module.sheet(v).notes()]
        left, right = v["drums"]
        target = right if v["mover"] == "L" else left
        k = v["every"]
        assert [n.hand for n in notes] == ["R", "L"] * 8
        assert [n.instrument for n in notes[:k]] == [(right, left)[i % 2] for i in range(k)]
        assert {n.instrument for n in notes[k:2 * k]} == {target}


def test_stage_groove_cuts_a_note_into_the_groove():
    from score.base import TWO_HAND_RULE
    module = StageCfg("groove").module
    kinds = {}
    for v in module.VARIATIONS:
        kinds[v["cut"][0]] = kinds.get(v["cut"][0], 0) + 1
    assert kinds["plain"] == 2 * 13 * 6 and kinds["toms"] == 2 * 4 * 13 * 6
    assert kinds["accent"] == 2 * 2 * 7 * 13 * 6  # every other drum, on slot 0 or 8
    assert 0 < kinds["fill"] <= 2 * 28 * 13 * 6
    plain = next(v for v in module.VARIATIONS if v["cut"][0] == "plain" and v["base"] == "hihat")
    notes = sorted(module.sheet(plain).notes(), key=lambda x: (x[0], x[2].hand))
    assert [n.instrument for _, _, n in notes if n.hand == "R"] == ["hihat"] * 16
    assert [n.instrument for _, _, n in notes if n.hand == "L"] == ["snare"] * 4
    accent = next(v for v in module.VARIATIONS if v["cut"] == ("accent", (8, "crash_r")) and v["base"] == "hihat")
    right = [n.instrument for _, _, n in sorted(module.sheet(accent).notes(), key=lambda x: x[0]) if n.hand == "R"]
    assert right[8] == "crash_r" and right[7] == right[9] == "hihat"
    for v in module.VARIATIONS[::97]:
        r, l = module.hands(v["base"], v["cut"])
        assert all((a, b) in TWO_HAND_RULE for a, b in zip(l, r) if a is not None and b is not None)


def test_stage_songs_cuts_the_songs_into_pieces():
    from fractions import Fraction
    from score.base import Meter, Note, Rest, Sheet, Tempo, Track
    module = StageCfg("songs").module
    # cut: a bar from position 4 of a two-bar track, the note across the end shortened.
    track = Track("R", (Note(Fraction(3), "snare", 0.5, "R"), Note(Fraction(2), "floor", 0.5, "R"), Note(Fraction(3), "ride", 0.5, "R")))
    sheet = Sheet(Tempo(100), Meter(), (track,), "t", ((Fraction(6), Tempo(80)),))
    piece = module.cut(sheet, Fraction(4), Fraction(4), 0.5)
    assert [(float(s), n.instrument, float(n.length)) for s, _, n in piece.notes()] == [(1.0, "ride", 3.0)]
    assert isinstance(piece.track("R").events[0], Rest) and piece.tempo == Tempo(50) and piece.tempo_changes == ((Fraction(2), Tempo(40)),)
    assert module.cut(sheet, Fraction(8), Fraction(4)) is None
    if not module.SONGS:
        pytest.skip("no songs in data/songs (not in git)")
    pieces = module.sheets()
    assert len(pieces) > 300 and len(module.SONGS) == 3
    for p in pieces[::7]:
        times = sorted({p.seconds_at(s) for s, _, _ in p.notes()})
        assert len(times) <= 32 and p.bars <= module.BARS
        assert all(b - a > 0.1 for a, b in zip(times, times[1:]))  # the hit matcher's windows do not overlap


def test_tsv_reads_back_a_table_with_its_hands_changed_by_hand(tmp_path):
    from collections import Counter
    from fractions import Fraction
    from score.base import Meter, Note, Rest, Sheet, Tempo, Track, TWO_HAND_RULE
    from score.reader import read_song
    from score.reader.__main__ import table
    from score.reader.midi import Song
    from score.reader.tsv import read
    third = Fraction(1, 3)
    left = Track("L", (Rest(Fraction(1), "L"), Note(Fraction(1), "snare", 0.7, "L"), Rest(Fraction(2), "L"),
                       Note(third, "high", 0.6, "L"), Note(third, "high", 0.6, "L"), Note(third, "high", 0.6, "L")))
    right = Track("R", tuple(Note(Fraction(1, 2), "ride", 0.5, "R") for _ in range(8)) + (Note(Fraction(1), "floor", 0.9, "R"),))
    sheet = Sheet(Tempo(Fraction(60_000_000, 465116)), Meter(4, 4), (left, right), "t", ((Fraction(4), Tempo(90)),))
    path = tmp_path / "t.tsv"
    path.write_text(table(Song(sheet, Counter(), {}, {"notes": {}, "broken": {}})), encoding="utf-8")

    song = read(str(path))
    key = lambda sh: [(s, h, n.instrument, round(n.intensity, 2)) for s, h, n in sh.notes()]
    assert key(song.sheet) == key(sheet)  # triplets included
    assert song.sheet.meter == sheet.meter and song.sheet.tempo_changes[0] == (Fraction(4), Tempo(90))
    assert abs(song.sheet.seconds_at(Fraction(6)) - sheet.seconds_at(Fraction(6))) < 1e-6
    assert song.hands["broken"] == {} and read_song(str(path)).sheet.tracks == song.sheet.tracks

    # The ride on beat 2 moved to the left hand: it leaves the right track, the rests follow.
    lines = path.read_text(encoding="utf-8").splitlines()
    k = next(i for i, l in enumerate(lines) if l.split("\t")[1:5] == ["1", "2", "L", "snare"])
    lines[k] = lines[k].replace("\tL\tsnare\t", "\tR\tsnare\t")
    j = next(i for i, l in enumerate(lines) if l.split("\t")[1:5] == ["1", "2", "R", "ride"])
    lines[j] = lines[j].replace("\tR\tride\t", "\tL\tride\t")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    changed = read(str(path))
    assert [(float(s), n.instrument) for s, n in changed.sheet.track("L").notes()][:1] == [(1.0, "ride")]
    assert (1, "R", "snare") in [(int(s), h, n.instrument) for s, h, n in changed.sheet.notes()]
    # Left on the ride, right on the snare: the arms cross, reported with the line.
    assert ("ride", "snare") not in TWO_HAND_RULE
    assert changed.hands["broken"] and changed.hands["at"][0][0] == min(j, k) + 1

    # Refused: one hand twice at one time; hit times 0.05 s apart.
    twice = lines[:]
    twice[j] = twice[j].replace("\tL\tride\t", "\tR\tride\t")
    path.write_text("\n".join(twice) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one note per hand"):
        read(str(path))
    close = lines + [lines[j].replace("\t1\t2\tL\tride\t", "\t1\t2.05\tL\tride\t")]
    path.write_text("\n".join(close) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="apart"):
        read(str(path))
    with pytest.raises(ValueError, match="kick"):
        read_song(str(path), kick="floor")


def test_generate_draws_from_the_pools_by_weight():
    score = small((0, 1), [1, 3])
    score.generate(torch.arange(N))
    for env in range(N):
        stage = score.stage_names[score.part[env]]
        k = int(score.score_length[env])
        assert k == (1 if stage == "zero" else 16)
        assert score.hit_ticks[env, 0] >= 2500 and score.end_tick[env] == score.hit_ticks[env, k - 1] + 2000
    assert score.min_interval_ticks == 125 and score.tail_ticks == 2000
    one = score.part == 1
    assert ((score.intensity[one].amax(dim=(1, 2)) >= 0.5) & (score.intensity[one].amax(dim=(1, 2)) <= 1.0)).all()


def test_score_without_a_note_shows_nothing():
    score = small((0,))
    score.generate(torch.arange(N))
    goal, time, intensity = score.future(torch.zeros(N, dtype=torch.int64), torch.zeros(N, 16, 2, dtype=torch.bool))
    assert goal.sum() == 0 and intensity.sum() == 0 and (score.next_drum == -1).all()


def test_set_and_future():
    score = small((1,), reveal_s=math.inf)
    ticks = torch.tensor([[100, 200, 300]] * N)
    drum = torch.tensor([[[0, -1], [-1, 4], [1, 4]]] * N)
    score.set(torch.arange(N), ticks, drum, (drum >= 0).float() * 0.5)
    goal, time, intensity = score.future(torch.full((N,), 50), torch.zeros(N, 16, 2, dtype=torch.bool))
    assert score.next_drum[0, :2].tolist() == [[0, 4], [1, 4]] and (score.next_drum[0, 2:] == -1).all()
    assert time[0, :2].flatten().tolist() == pytest.approx([0.05, 0.15, 0.25, 0.25])
    with pytest.raises(ValueError):
        score.set(torch.arange(N), ticks.flip(1), drum, (drum >= 0).float())


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        ScoreCfg(stages=())
    with pytest.raises(ValueError):
        ScoreCfg(max_hits=0)
    with pytest.raises(ValueError):
        StageCfg("ten")
    with pytest.raises(ValueError):
        stages.mix([12])
    with pytest.raises(ValueError):  # the window is larger than the buffers
        Score(ScoreCfg(stages=stages.mix([1]), max_hits=4), N, NAMES, 8, DT, "cpu")


def test_rests_are_shown_among_the_notes_until_they_start():
    """Right: note, rest, rest, note; left: rest only. The policy sees each hand's rests to come
    in time order with its notes: no drum, intensity 0; the hits for the reward are unchanged."""
    right = Track("r", (Note(QUARTER, "snare", 0.8, "R"), Rest(QUARTER), Rest(QUARTER), Note(QUARTER, "floor", 0.6, "R")))
    sheet = Sheet(Tempo(60), Meter(), (right,))  # a quarter is 1 s
    ticks, drum, intensity, lengths, rest, rests = sheet2tensor([sheet], NAMES, DT)
    assert ticks[0].tolist() == [0, 3000] and rests[0, :, 1].tolist() == [1000] and rests[0, :, 0].tolist() == [NO_TICK]
    score = small((1,), reveal_s=math.inf)
    score._store(torch.arange(N), ticks.expand(N, -1), drum.expand(N, -1, -1), intensity.expand(N, -1, -1),
                 rest.expand(N, -1, -1), rest_ticks=rests.expand(N, -1, -1))
    resolved = torch.zeros(N, 16, 2, dtype=torch.bool)
    score.future(torch.full((N,), 500), resolved)
    snare, floor = NAMES.index("snare"), NAMES.index("floor")
    # Right: the open snare hit (late by 0.5 s), the rest in 0.5 s, the floor in 2.5 s.
    assert score.time_to_event[0, :3, 1].tolist() == pytest.approx([-0.5, 0.5, 2.5])
    assert score.event_drum[0, 0, 1, snare] == 1 and score.event_drum[0, 1, 1].sum() == 0 and score.event_drum[0, 2, 1, floor] == 1
    assert score.event_intensity[0, :3, 1].tolist() == pytest.approx([0.8, 0.0, 0.6])
    assert score.event_drum[0, :, 0].sum() == 0 and score.time_to_event[0, :, 0].sum() == 0  # the left has nothing
    # The reward's window has the hits only.
    assert score.next_drum[0, :2, 1].tolist() == [snare, floor]
    # Once the rest has started it is gone.
    resolved[:, 0, 1] = True
    score.future(torch.full((N,), 1500), resolved)
    assert score.time_to_event[0, 0, 1].item() == pytest.approx(1.5) and score.event_drum[0, 0, 1, floor] == 1


def test_rests_can_be_left_out_of_the_window():
    right = Track("r", (Note(QUARTER, "snare", 0.8, "R"), Rest(QUARTER), Note(QUARTER, "floor", 0.6, "R")))
    ticks, drum, intensity, lengths, rest, rests = sheet2tensor([Sheet(Tempo(60), Meter(), (right,))], NAMES, DT)
    score = Score(ScoreCfg(stages=stages.replace_all(stages.mix([1]), reveal_s=math.inf), max_hits=16, show_rests=False), N, NAMES, 8, DT, "cpu")
    score._store(torch.arange(N), ticks.expand(N, -1), drum.expand(N, -1, -1), intensity.expand(N, -1, -1),
                 rest.expand(N, -1, -1), rest_ticks=rests.expand(N, -1, -1))
    score.future(torch.full((N,), 500), torch.zeros(N, 16, 2, dtype=torch.bool))
    floor = NAMES.index("floor")
    assert score.time_to_event[0, :2, 1].tolist() == pytest.approx([-0.5, 1.5]) and score.event_drum[0, 1, 1, floor] == 1


def test_window_by_time_takes_notes_out_by_their_time_not_by_the_hits():
    right = Track("r", (Note(QUARTER, "snare", 0.8, "R"), Rest(QUARTER), Note(QUARTER, "floor", 0.6, "R")))
    ticks, drum, intensity, lengths, rest, rests = sheet2tensor([Sheet(Tempo(60), Meter(), (right,))], NAMES, DT)
    score = Score(ScoreCfg(stages=stages.replace_all(stages.mix([1]), reveal_s=math.inf), max_hits=16, show_rests=False,
                           window_by_time_s=0.05), N, NAMES, 8, DT, "cpu")
    score._store(torch.arange(N), ticks.expand(N, -1), drum.expand(N, -1, -1), intensity.expand(N, -1, -1),
                 rest.expand(N, -1, -1), rest_ticks=rests.expand(N, -1, -1))
    snare, floor = NAMES.index("snare"), NAMES.index("floor")
    answered = torch.zeros(N, 16, 2, dtype=torch.bool)
    answered[:, 0, 1] = True
    score.future(torch.full((N,), 30), answered)  # answered, but its time + 0.05 s is still ahead
    assert score.time_to_event[0, 0, 1].item() == pytest.approx(-0.03) and score.event_drum[0, 0, 1, snare] == 1
    score.future(torch.full((N,), 50), torch.zeros(N, 16, 2, dtype=torch.bool))  # open, but out by time
    assert score.event_drum[0, 0, 1, floor] == 1 and score.time_to_event[0, 0, 1].item() == pytest.approx(1.95)
    assert score.next_drum[0, 0, 1].item() == snare  # the reward still sees the open note
    with pytest.raises(ValueError):
        ScoreCfg(window_by_time_s=-0.01)
