"""The hands that can play each drum: "left", "right" or "both" (ScoreCfg.drum_hands).

From the reach inside the joint limits, one arm at a time (docs, 2026-12-10): the left arm
reaches the hi-hat only at the end of its elbow and wrist range, and the mid tom, the ride
and the right crash only with the waist turned; the right arm does not reach the left
crash. Ride and right crash as "right" are a choice, not a limit.
"""

DRUM_HANDS = {
    "snare": "both", "floor": "both", "mid": "both", "high": "both",
    "hihat": "right", "ride": "right", "crash_r": "right", "crash_l": "left",
}
# The drums both hands play.
TWO_HANDED = [name for name, hands in DRUM_HANDS.items() if hands == "both"]
