"""score/generator/repeat.py: one instrument struck over and over, as a Sheet."""

import subprocess
import sys
from fractions import Fraction

import pytest

from score.base import EIGHTH, HALF, QUARTER, SIXTEENTH, Meter, Note, Rest, Tempo, dotted, tuplet
from score.generator.repeat import TRACK, repeat

T120 = Tempo(120)
FOUR = Meter(4, 4)


def hands(sheet):
    """The hand of each event of the sheet's one track, "-" for a rest."""
    return ["-" if isinstance(e, Rest) else e.hand for e in sheet.track(TRACK).events]


def test_one_hand():
    sheet = repeat(T120, FOUR, 1, "snare", EIGHTH)
    assert hands(sheet) == ["R"] * 8
    assert repeat(T120, FOUR, 1, "snare", EIGHTH, ("L",)).track(TRACK).events[0].hand == "L"
    assert [t.name for t in sheet.tracks] == [TRACK]


def test_hands_taking_turns_and_other_patterns():
    assert hands(repeat(T120, FOUR, 1, "snare", EIGHTH, ("R", "L"))) == ["R", "L"] * 4
    assert hands(repeat(T120, FOUR, 1, "snare", EIGHTH, ("R", "R", "L", "L"))) == ["R", "R", "L", "L"] * 2
    assert hands(repeat(T120, FOUR, 1, "snare", EIGHTH, ["R", "L"])) == ["R", "L"] * 4  # a list is taken too


def test_rests_in_the_pattern():
    sheet = repeat(T120, FOUR, 1, "snare", EIGHTH, ("R", "L", "R", None))
    assert hands(sheet) == ["R", "L", "R", "-"] * 2
    assert all(e.length == EIGHTH for e in sheet.track(TRACK).events)


def test_only_rests():
    sheet = repeat(T120, FOUR, 2, "snare", QUARTER, (None,))
    assert hands(sheet) == ["-"] * 8 and sheet.notes() == [] and sheet.length == 8
    with pytest.raises(ValueError):  # the instrument and intensity are checked all the same
        repeat(T120, FOUR, 1, "", QUARTER, (None,))
    with pytest.raises(ValueError):
        repeat(T120, FOUR, 1, "snare", QUARTER, (None,), intensity=1.5)


def test_length_of_several_bars():
    sheet = repeat(T120, FOUR, 3, "snare", SIXTEENTH)
    assert len(sheet.track(TRACK).events) == 48 and sheet.length == 12 and sheet.bars == 3
    assert sheet.seconds == pytest.approx(6.0)


def test_pattern_runs_on_across_bars():
    # 3 entries over 4 quarters a bar: bar 2 starts with the pattern's second entry.
    sheet = repeat(T120, FOUR, 2, "snare", QUARTER, ("R", "L", None))
    assert hands(sheet) == ["R", "L", "-", "R", "L", "-", "R", "L"]


def test_other_meters():
    three = repeat(T120, Meter(3, 4), 2, "snare", QUARTER)
    assert len(three.track(TRACK).events) == 6 and three.length == 6
    six_eight = repeat(T120, Meter(6, 8), 2, "snare", EIGHTH, ("R", "L"))
    assert len(six_eight.track(TRACK).events) == 12 and six_eight.length == 6 and six_eight.bars == 2


def test_dotted_and_triplet_lengths():
    triplets = repeat(T120, FOUR, 1, "snare", tuplet(EIGHTH))  # 12 triplet eighths in 4/4
    assert len(triplets.track(TRACK).events) == 12 and triplets.length == 4
    assert [start for start, _ in triplets.track(TRACK).timed()][:4] == [0, Fraction(1, 3), Fraction(2, 3), 1]
    dotted_quarters = repeat(T120, Meter(6, 8), 1, "snare", dotted(QUARTER))  # 2 in a bar of 6/8
    assert len(dotted_quarters.track(TRACK).events) == 2
    with pytest.raises(ValueError):  # 4/4 does not hold a whole number of dotted quarters
        repeat(T120, FOUR, 1, "snare", dotted(QUARTER))


def test_start_times_and_intensity():
    sheet = repeat(Tempo(60), FOUR, 1, "floor", HALF, ("L", "R"), intensity=0.8)
    notes = sheet.notes()
    assert [start for start, _, _ in notes] == [0, 2]
    assert [sheet.tempo.seconds(start) for start, _, _ in notes] == [0.0, 2.0]
    assert all(n.instrument == "floor" and n.intensity == 0.8 and n.length == HALF for _, _, n in notes)
    assert [n.hand for _, _, n in notes] == ["L", "R"]


@pytest.mark.parametrize("args, kwargs", [
    ((T120, FOUR, 0, "snare", EIGHTH), {}),
    ((T120, FOUR, 1.0, "snare", EIGHTH), {}),
    ((T120, FOUR, True, "snare", EIGHTH), {}),
    ((T120, FOUR, 1, "snare", 0), {}),
    ((T120, FOUR, 1, "snare", -EIGHTH), {}),
    ((T120, FOUR, 1, "  ", EIGHTH), {}),
    ((T120, FOUR, 1, "snare", EIGHTH), {"pattern": ()}),
    ((T120, FOUR, 1, "snare", EIGHTH), {"pattern": "RL"}),
    ((T120, FOUR, 1, "snare", EIGHTH), {"pattern": ("R", "X")}),
    ((T120, FOUR, 1, "snare", EIGHTH), {"intensity": float("nan")}),
    ((T120, FOUR, 1, "snare", EIGHTH), {"intensity": -0.1}),
    ((T120, FOUR, 1, "snare", Fraction(3, 5)), {}),  # 4 quarters do not hold whole events of 3/5
    ((T120, "4/4", 1, "snare", EIGHTH), {}),
    ((120, FOUR, 1, "snare", EIGHTH), {}),
])
def test_bad_input(args, kwargs):
    with pytest.raises(ValueError):
        repeat(*args, **kwargs)


def test_needs_no_torch():
    code = "import sys; from score.generator import repeat; repeat; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
