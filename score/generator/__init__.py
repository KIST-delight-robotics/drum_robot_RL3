"""Scores for training, as Sheets in pure Python.

    repeat    one instrument struck over and over, with the hands of a pattern
    move      instruments in turn, each struck a number of times before the next
    sequence  written out event by event: (hand, instrument) or a rest
"""

from score.generator.move import move
from score.generator.repeat import repeat
from score.generator.sequence import sequence

__all__ = ["move", "repeat", "sequence"]
