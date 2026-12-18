"""How a drummer plays the instruments, as tables.

    one_hand  which drum one hand may play right after another
    two_hand  where the two hands may be at once
"""

from score.base.rule.one_hand import ONE_HAND_RULE
from score.base.rule.two_hand import CROSSED, LEFT_TO_RIGHT, TWO_HAND_RULE

__all__ = ["CROSSED", "LEFT_TO_RIGHT", "ONE_HAND_RULE", "TWO_HAND_RULE"]
