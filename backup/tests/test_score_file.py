"""Scores read from files (tasks/score/score_file.py). No simulator needed."""

import json
import random

import pytest
import torch
from test_score import DT, HAND_POS, NAMES, POS

from drum_robot.tasks.score import score_file, stages
from drum_robot.tasks.score.score import Score
from drum_robot.tasks.score.score_cfg import KINDS


def write(tmp_path, hits, bpm=60, name="song"):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"name": name, "bpm": bpm, "hits": hits}))
    return str(path)


def beats(count, drum="snare", hand="R", step=0.5):
    return [{"beat": k * step, "drum": drum, "hand": hand} for k in range(count)]


def test_reading_a_file(tmp_path):
    path = write(tmp_path, [
        {"beat": 1.0, "drum": "snare", "hand": "L", "intensity": 0.8},
        {"beat": 0.0, "drum": "hihat"},  # right only: the hand may be left out
        {"beat": 1.0, "drum": "hi_hat", "hand": "R"},  # an alias, at once with the snare
        {"beat": 1.5, "drum": "left_crash"},
    ], bpm=120)
    seconds, drums, intensity = score_file.read(path, tuple(NAMES))
    assert seconds == [0.0, 0.5, 0.75]
    assert drums == [[-1, NAMES.index("hihat")], [NAMES.index("snare"), NAMES.index("hihat")], [NAMES.index("crash_l"), -1]]
    assert intensity == [[0.0, 0.5], [0.8, 0.5], [0.5, 0.0]]


@pytest.mark.parametrize("hit, message", [
    ({"beat": 0, "drum": "cowbell", "hand": "R"}, "unknown drum"),
    ({"beat": 0, "drum": "hihat", "hand": "L"}, "right hand only"),
    ({"beat": 0, "drum": "snare"}, "hand has to be"),
    ({"beat": -1, "drum": "snare", "hand": "R"}, "beat"),
    ({"beat": 0, "drum": "snare", "hand": "R", "intensity": 2}, "intensity"),
])
def test_bad_hits_are_refused(tmp_path, hit, message):
    with pytest.raises(ValueError, match=message):
        score_file.read(write(tmp_path, [hit], name=message.replace(" ", "_")), tuple(NAMES))


def test_one_hand_twice_at_a_beat_is_refused(tmp_path):
    path = write(tmp_path, [{"beat": 0, "drum": "snare", "hand": "R"}, {"beat": 0, "drum": "mid", "hand": "R"}])
    with pytest.raises(ValueError, match="already plays"):
        score_file.read(path, tuple(NAMES))


def test_windows_of_a_long_file(tmp_path):
    """Each score is up to max_hits hit times in a row of the file, the first at the lead-in."""
    count = 80
    rng = random.Random(0)
    gaps = [rng.choice((0.5, 0.75, 1.0)) for _ in range(count)]  # no two windows alike
    hits = [{"beat": sum(gaps[:k]), "drum": ("snare", "mid")[k % 2], "hand": "LR"[k % 2]} for k in range(count)]
    path = write(tmp_path, hits)
    cfg = stages.files([path])
    n = 400
    score = Score(cfg, n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    seconds, drums, _ = score_file.read(path, tuple(NAMES))
    file_ticks = torch.tensor([round(s / DT) for s in seconds])
    lead = score.parts[0].lead_ticks
    starts = set()
    assert (score.kind == KINDS.index("file")).all() and (score.score_length == cfg.max_hits).all()
    for env in range(n):
        ticks = score.hit_ticks[env, :cfg.max_hits]
        # Find the window by its drums and gaps.
        found = [s for s in range(count - cfg.max_hits + 1)
                 if torch.equal(file_ticks[s:s + cfg.max_hits] - file_ticks[s] + lead, ticks)
                 and score.drum_ids[env, :cfg.max_hits].tolist() == drums[s:s + cfg.max_hits]]
        assert found, env
        starts.add(found[0])
    assert len(starts) > 30  # windows from all over the file


def test_a_short_file_and_a_whole_file(tmp_path):
    short = write(tmp_path, beats(10), name="short")
    long = write(tmp_path, beats(50, step=0.25), name="long")
    score = Score(stages.files([short]), 8, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(8))
    assert (score.score_length == 10).all()
    whole = stages.files([short, long], whole=True)
    assert whole.max_hits == 50 and not whole.natural
    score = Score(whole, 64, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(64))
    assert set(score.score_length.tolist()) == {10, 50}
    lead = score.parts[0].lead_ticks
    assert (score.hit_ticks[:, 0] == lead).all()
    # The episode lasts the lead-in, the whole long file and the tail.
    assert whole.max_duration_s() == pytest.approx(whole.lead_in_s + 49 * 0.25 + whole.tail_s)


def test_problems_and_windows_without_them(tmp_path):
    """Left mid tom right after the right hand on the hi-hat: no waist mode serves both."""
    hits = beats(80, drum="hihat", step=0.5)  # windows from hit 21 on do not have it
    hits[20] = {"beat": 10.0, "drum": "mid", "hand": "L"}
    path = write(tmp_path, hits)
    # The hi-hat before and after the mid tom: 60 BPM, eighths.
    assert score_file.problems(path, NAMES) == [" 10.00 s  in a row: left mid, right hihat",
                                                 " 10.50 s  in a row: left mid, right hihat"]
    n = 300
    score = Score(stages.files([path]), n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    assert not (score.drum_ids[..., 0] == NAMES.index("mid")).any()  # every window that has it is drawn again
    whole = Score(stages.files([path], whole=True), 4, NAMES, POS, HAND_POS, DT, "cpu")
    whole.generate(torch.arange(4))
    assert (whole.drum_ids[:, 20, 0] == NAMES.index("mid")).all()


def test_files_mixed_with_a_stage(tmp_path):
    path = write(tmp_path, beats(40))
    mix = stages.score_mix(None, [1], None, [path], files_weight=1.0)
    n = 400
    score = Score(mix, n, NAMES, POS, HAND_POS, DT, "cpu")
    score.generate(torch.arange(n))
    kinds = score.kind.tolist()
    assert 120 < kinds.count(KINDS.index("file")) < 280 and 120 < kinds.count(KINDS.index("repeat")) < 280


def test_a_folder(tmp_path):
    write(tmp_path, beats(4), name="a")
    write(tmp_path, beats(4), name="b")
    assert [p.split("/")[-1] for p in score_file.expand([str(tmp_path)])] == ["a.json", "b.json"]
