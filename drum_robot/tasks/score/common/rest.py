"""The rest around the hits of a score [s]: after the reset the windows stay empty for
LEAD_IN_S - REVEAL_S, then show the hits REVEAL_S before the first one; after the last hit
TAIL_S of nothing. The hands wait over the snare while their windows are empty
(rewards/shaping/phase/idle.py)."""

LEAD_IN_S = 2.5
REVEAL_S = 1.0
TAIL_S = 2.0
