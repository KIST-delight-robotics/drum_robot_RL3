"""Convert a MIDI drum part as play.py --song reads it, and write the result as a table.

    python -m score.reader data/songs/<song>.mid                     # to the screen
    python -m score.reader data/songs/<song>.mid --out data/songs/<song>.tsv
    python -m score.reader data/songs/<song>.mid --kick floor --no_trim
    python -m score.reader data/songs/<song>.tsv                     # a table changed by hand, read back

Change the hand column (L, R) of a table, then play it: play.py --song data/songs/<song>.tsv; a
table next to a MIDI file of the same name is what stage 11 (songs) trains on (score/reader/tsv.py).

One line per note and per rest, in time order, tab-separated: seconds, bar and beat (from 1),
hand, drum ("rest" for a rest), intensity (0 for a rest), length in quarter notes, BPM. Rests
one after the other are one line, as the policy is shown them (tasks/score.py). The head lines
(#) give the tom mapping, the notes left out and the broken hand rules.
"""
import argparse
import sys

from score.base import Note, Rest

from score.reader.midi import MidiCfg, read
from score.reader.tsv import read as read_tsv


def table(song) -> str:
    sheet = song.sheet
    # Tempi with 12 digits: a table read back (tsv.py) keeps the times of the MIDI file.
    lines = [f"# {sheet.title}: {sheet.seconds:.2f} s, meter {sheet.meter}, tempo {float(sheet.tempo.bpm):.12g}"
             + "".join(f", from quarter {float(at):.12g}: {float(t.bpm):.12g}" for at, t in sheet.tempo_changes),
             f"# toms {song.toms}",
             f"# left out {dict(song.dropped)}",
             f"# hands {({k: v for k, v in song.hands.items() if k != 'at'})}",
             "seconds\tbar\tbeat\thand\tdrum\tintensity\tlength\tbpm"]
    rows = []  # (start, hand, drum, intensity, length)
    for track in sheet.tracks:
        run = None  # [start, length, hand] of the rests being joined
        for start, event in track.timed():
            if isinstance(event, Rest):
                hand = event.hand or track.name
                if run is not None and run[2] == hand:
                    run[1] += event.length
                    continue
                if run is not None:
                    rows.append((run[0], run[2], "rest", 0.0, run[1]))
                run = [start, event.length, hand]
                continue
            if run is not None:
                rows.append((run[0], run[2], "rest", 0.0, run[1]))
                run = None
            if isinstance(event, Note):
                rows.append((start, event.hand, event.instrument, event.intensity, event.length))
        if run is not None:
            rows.append((run[0], run[2], "rest", 0.0, run[1]))
    for start, hand, drum, intensity, length in sorted(rows, key=lambda r: (r[0], r[1])):
        bpm = sheet.tempo
        for at, tempo in sheet.tempo_changes:
            if at <= start:
                bpm = tempo
        lines.append(f"{sheet.seconds_at(start):.3f}\t{sheet.meter.bar_of(start) + 1}\t{float(sheet.meter.beat_of(start)) + 1:g}"
                     f"\t{hand}\t{drum}\t{intensity:.2f}\t{float(length):g}\t{float(bpm.bpm):g}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("midi", help="A .mid file, or a .tsv table to read back.")
    parser.add_argument("--out", default=None, help="Write the table here; default: the screen.")
    parser.add_argument("--kick", default=None, help="Play the kick on this drum; default: left out.")
    parser.add_argument("--no_trim", action="store_true", help="Keep the empty bars before the first note.")
    args = parser.parse_args(argv)
    if args.midi.lower().endswith(".tsv"):
        song = read_tsv(args.midi)
        for line, seconds, why in song.hands["at"]:
            print(f"line {line} ({seconds} s): {', '.join(why)}", file=sys.stderr)
    else:
        song = read(args.midi, MidiCfg(kick=args.kick, trim=not args.no_trim))
    text = table(song)
    if args.out is None:
        sys.stdout.write(text)
    else:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
