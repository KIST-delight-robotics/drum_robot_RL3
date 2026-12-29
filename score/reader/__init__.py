"""Scores from files: midi.py reads a drum part of a Standard MIDI File, hands.py gives it hands,
tsv.py reads back the table of a song (python -m score.reader) after it has been changed by hand."""


def read_song(path: str, kick: str | None = None):
    """The Song of a MIDI file (.mid, .midi; the kick on the drum `kick` or left out) or of a
    table (.tsv, as it is: `kick` must be None)."""
    if path.lower().endswith(".tsv"):
        if kick is not None:
            raise ValueError(f"{path}: kick goes with a MIDI file; a table has its notes as they are")
        from score.reader.tsv import read
        return read(path)
    if path.lower().endswith((".mid", ".midi")):
        from score.reader.midi import MidiCfg, read
        return read(path, MidiCfg(kick=kick))
    raise ValueError(f"{path}: expected a .mid, .midi or .tsv file")
