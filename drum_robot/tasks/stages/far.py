"""Stage 9 (far): stage 1 for the hand-drum pairs the policy has not learned yet, the left hand on
the ride and the right crash: the drums at the far side of the kit for that hand, which need
the waist turned. A mix weights it up to practise them more often; the other stages keep their
own scores, and recall_hand_core leaves this stage out, so the judgement stays on them.

Its variations: a pair of PAIRS times a tempo of one.TEMPI (13) times a note length of LENGTHS
(3) times an intensity of one.INTENSITIES (6): 234 sheets per pair.
"""

from drum_robot.tasks.stages import LENGTHS, variations
from drum_robot.tasks.stages import one
from score.base import Sheet

KIND = "repeat"
# (hand, drum); a pair learned since is taken out here.
PAIRS = (("L", "ride"), ("L", "crash_r"))
AXES = {"pair": PAIRS, "tempo": one.TEMPI, "length": LENGTHS, "intensity": one.INTENSITIES}
VARIATIONS = variations(AXES)


def sheet(v: dict) -> Sheet:
    hand, drum = v["pair"]
    return one.sheet({"drum": drum, "hand": hand, "tempo": v["tempo"], "length": v["length"], "intensity": v["intensity"]})


def sheets() -> list[Sheet]:
    return [sheet(v) for v in VARIATIONS]
