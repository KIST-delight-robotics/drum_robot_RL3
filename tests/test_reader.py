"""score/reader: a MIDI drum part as a Sheet, and the hands it is given; Sheet tempo changes."""
import struct
from fractions import Fraction

import pytest

from score.base import Note, Sheet, Tempo, Track
from score.reader.hands import HandsCfg, assign
from score.reader.midi import MidiCfg, read, tom_drums

PPQ = 480


def write_midi(path, notes, tempos=((0, 120),), meter=(4, 4)):
    """A one-track MIDI file: notes (tick, pitch, velocity) on channel 10, tempos (tick, bpm)."""
    events = [(t, 0, b"\xff\x51\x03" + round(60_000_000 / bpm).to_bytes(3, "big")) for t, bpm in tempos]
    events.append((0, 0, bytes([0xFF, 0x58, 4, meter[0], meter[1].bit_length() - 1, 24, 8])))
    for tick, pitch, velocity in notes:
        events.append((tick, 1, bytes([0x99, pitch, velocity])))
        events.append((tick + 60, 2, bytes([0x89, pitch, 0])))
    body, now = b"", 0
    for tick, _, data in sorted(events):
        delta, now = tick - now, tick
        out = [delta & 0x7F]
        while delta > 0x7F:
            delta >>= 7
            out.insert(0, (delta & 0x7F) | 0x80)
        body += bytes(out) + data
    body += b"\x00\xff\x2f\x00"
    path.write_bytes(b"MThd" + struct.pack(">IHHH", 6, 1, 1, PPQ) + b"MTrk" + struct.pack(">I", len(body)) + body)
    return str(path)


def test_seconds_at_follows_the_tempo_changes():
    sheet = Sheet(Tempo(120), tracks=[Track("R", [Note(8, "snare", hand="R")])],
                  tempo_changes=((Fraction(4), Tempo(60)),))
    assert sheet.seconds_at(2) == 1.0
    assert sheet.seconds_at(4) == 2.0
    assert sheet.seconds_at(6) == 4.0
    assert sheet.seconds == 6.0
    with pytest.raises(ValueError):
        Sheet(Tempo(120), tempo_changes=((Fraction(0), Tempo(60)),))
    with pytest.raises(ValueError):
        Sheet(Tempo(120), tempo_changes=((Fraction(4), Tempo(60)), (Fraction(2), Tempo(90))))


def test_toms_go_low_to_high_and_merge_a_class_past_three():
    assert tom_drums([41, 45, 47]) == {41: "floor", 45: "mid", 47: "high"}
    assert tom_drums([41, 43, 45, 47]) == {41: "floor", 43: "floor", 45: "mid", 47: "high"}
    assert tom_drums([45, 50]) == {45: "floor", 50: "high"}
    assert tom_drums([48]) == {48: "mid"}


def test_a_groove_becomes_right_hihat_and_left_snare(tmp_path):
    eighth = PPQ // 2
    notes = []
    for k in range(8):  # hi-hat eighths, kick on 1 and 3, snare on 2 and 4
        notes.append((k * eighth, 42, 100))
        if k % 4 == 0:
            notes.append((k * eighth, 36, 100))
        if k % 4 == 2:
            notes.append((k * eighth, 38, 127))
    song = read(write_midi(tmp_path / "groove.mid", notes))
    played = [(start, n.hand, n.instrument) for start, _, n in song.sheet.notes()]
    assert {(h, d) for _, h, d in played} == {("R", "hihat"), ("L", "snare")}
    assert len(played) == 10 and song.dropped == {"kick": 2}
    assert song.hands["broken"] == {}
    assert {n.intensity for _, _, n in song.sheet.notes() if n.instrument == "snare"} == {1.0}
    assert [n.intensity for _, _, n in song.sheet.notes() if n.instrument == "hihat"] == pytest.approx([100 / 127] * 8)

    kicked = read(write_midi(tmp_path / "kick.mid", notes), MidiCfg(kick="floor"))
    assert sum(n.instrument == "floor" for _, _, n in kicked.sheet.notes()) == 2 and not kicked.dropped


def test_tempo_change_and_trim_to_the_first_bar(tmp_path):
    bar = 4 * PPQ
    path = write_midi(tmp_path / "t.mid", [(bar, 38, 40), (2 * bar, 38, 40), (3 * bar, 38, 40)], tempos=((0, 120), (2 * bar, 60)))
    sheet = read(path).sheet
    starts = [start for start, _, _ in sheet.notes()]
    assert starts == [0, 4, 8]  # the empty first bar is cut
    assert [sheet.seconds_at(s) for s in starts] == [0.0, 2.0, 6.0]
    assert sheet.notes()[0][2].intensity == 0.5  # 40 / 127 cut up to 0.5
    assert read(path, MidiCfg(trim=False)).sheet.notes()[0][0] == 4


def test_fast_notes_on_one_drum_alternate_hands():
    groups = [(Fraction(k, 4), k * 0.08, {"snare": 0.7}) for k in range(6)]
    played, report = assign(groups)
    assert [hand for _, hand, _, _ in played] == ["L", "R", "L", "R", "L", "R"]
    assert report["broken"] == {}
    played, report = assign(groups, HandsCfg(min_gap_s=0.05))
    assert report["broken"] == {}


def test_three_drums_at_once_keep_two():
    played, report = assign([(Fraction(0), 0.0, {"crash_r": 1.0, "snare": 0.8, "floor": 0.6})])
    assert sorted(d for _, _, d, _ in played) == ["crash_r", "snare"] and report["dropped"] == {"floor": 1}
