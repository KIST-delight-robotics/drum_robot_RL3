"""The plain elements of a score, in pure Python: no torch, no simulator, nothing of the robot.

    tempo     how fast: BPM, quarter notes to seconds
    meter     how beats are grouped: time signature, bar and beat of a position
    duration  musical lengths, in quarter notes as exact fractions
    instrument  the drums a note can name
    moves     which drum one hand may play right after another (a table)
    note      a note on an instrument with its intensity and hand, or a rest
    track     notes and rests one after another
    sheet     tempo, meter and tracks: the whole piece

What a robot can play (fastest interval, which hand reaches which drum) is checked elsewhere
(score/validator.py), not here.
"""

from score.base.duration import (EIGHTH, HALF, QUARTER, SIXTEENTH, THIRTY_SECOND, WHOLE, Duration, dotted,
                                 duration, tuplet)
from score.base.instrument import DRUMS
from score.base.moves import MOVES
from score.base.meter import Meter
from score.base.note import HANDS, Event, Note, Rest
from score.base.sheet import Sheet
from score.base.tempo import Tempo
from score.base.track import Track

__all__ = ["Duration", "WHOLE", "HALF", "QUARTER", "EIGHTH", "SIXTEENTH", "THIRTY_SECOND", "duration", "dotted",
           "tuplet", "Tempo", "Meter", "DRUMS", "MOVES", "HANDS", "Note", "Rest", "Event", "Track", "Sheet"]
