"""Scores of the training stages, one ScoreCfg each: `train.py --stage N` plays the scores of
stage N, `--stage 1 2 --stage_weights 0.3 0.7` a mix (`mix`). Each stage changes what is
played, not how it is rewarded. The stages take their tempi, note values, hands and rests
from common/, so that they differ only where they are meant to.

Every episode starts and ends with a rest: the windows are empty for lead_in_s - reveal_s
after the reset and for tail_s after the last hit, and the hands then wait over the snare
(rewards/shaping/phase/idle.py).
"""

import dataclasses

from drum_robot.tasks.score import score_file
from drum_robot.tasks.score.common.drum_hands import TWO_HANDED
from drum_robot.tasks.score.common.waist_reach import reachable_pair
from drum_robot.tasks.score.common.notes import EIGHTH, NOTES, QUARTER
from drum_robot.tasks.score.common.rest import LEAD_IN_S, REVEAL_S, TAIL_S
from drum_robot.tasks.score.common.tempo import TEMPI
from drum_robot.tasks.score.score import ScoreMix, parts_of
from drum_robot.tasks.score.score_cfg import ScoreCfg

# A repeat of 16 hits at intensity 0.5, at every tempo and note value, with the rests.
# What drummers do not play is left out (common/natural.py).
_REPEAT = dict(kind_weights={"repeat": 1.0}, bpm_values=TEMPI, note_values=NOTES, num_hits=16, intensity_range=(0.5, 1.0),
               lead_in_s=LEAD_IN_S, reveal_s=REVEAL_S, tail_s=TAIL_S, natural=True)

STAGES = {
    # 0. Nothing to play: both hands wait over the snare (rewards/shaping/phase/idle.py), still and without
    # touching a drum, 4 to 8 s after the lead-in; with the rests 8.5 to 12.5 s. Meant to be
    # mixed in with a small weight, not trained alone.
    0: ScoreCfg(rest_s=(4.0, 8.0), lead_in_s=LEAD_IN_S, reveal_s=REVEAL_S, tail_s=TAIL_S),
    # 1. One drum, one hand: basic strokes and repeats. The 12 pairs (drum, hand) of
    # common/drum_hands.py (snare and the three toms with either hand, hi-hat, ride and the
    # right crash with the right, the left crash with the left), each as often: 144 kinds,
    # 1.0 to 0.125 s apart. A score lasts 6.4 to 19.5 s.
    1: ScoreCfg(**_REPEAT, repeat_hands="one"),
    # 2. One drum, the hands taking turns: two hands together, sticks kept apart. The drums
    # both hands play, either hand first: 96 kinds. A hand plays every other note; the
    # sticks meet over one drum, 0.125 s apart at the fastest.
    # The drums both hands play in one waist mode: the snare and the floor tom.
    2: ScoreCfg(**_REPEAT, repeat_hands="turns", drums=[d for d in TWO_HANDED if reachable_pair(d, d)]),
    # 3. Several drums, one hand: moving between drums, turning the waist. The left or the
    # right hand, each as often, 4 hits on a drum it can play (common/drum_hands.py: 5 for
    # the left, 7 for the right), then 4 on another, never the same twice in a row: 4 drums
    # per score. No sixteenth notes: a hand would have 0.125 s to move, maybe far and with
    # the waist turning. At the fastest, an eighth at 120 BPM, it has 0.25 s.
    3: ScoreCfg(**{**_REPEAT, "note_values": (QUARTER, EIGHTH)}, repeat_hands="one", drum_change_every=(4,)),
    # 4. Several drums, the hands taking turns (either first): moving and two hands together.
    # Each hand moves over the drums it can play, every 1, 2, 4 or 8 of its own hits (8: it
    # stays on one drum), k drawn for each hand by itself: the hands keep their own drums,
    # change together, change at different times, or meet on one drum and part; or one keeps
    # its drum while the other moves, as in a groove. 8 hits per hand; a hand plays every
    # 0.25 s at the fastest (a sixteenth at 120 BPM), as fast as in stage 3, but with the
    # other arm near and one waist for both. No two hits at once.
    4: ScoreCfg(**_REPEAT, repeat_hands="turns", drum_change_every=(1, 2, 4, 8)),
}


def files(paths, whole: bool = False) -> ScoreCfg:
    """Score files and folders of them (score_file.py), with the rests of the stages. whole:
    each episode the whole of a file, from its first hit, and nothing left out (to watch a
    song); else windows of max_hits hit times, without what common/natural.py leaves out."""
    found = score_file.expand(paths)
    cfg = ScoreCfg(lead_in_s=LEAD_IN_S, reveal_s=REVEAL_S, tail_s=TAIL_S, files=found, natural=not whole)
    if whole:
        cfg = dataclasses.replace(cfg, max_hits=max(cfg.max_hits, max(len(score_file.hit_seconds(f)) for f in found)))
    return cfg


def mix(stages: list[int], weights: list[float] | None = None) -> ScoreMix:
    """The scores of these stages, each new score from one of them by its weight (default:
    the same for all)."""
    weights = weights or [1.0] * len(stages)
    if len(weights) != len(stages):
        raise ValueError(f"{len(stages)} stages and {len(weights)} weights")
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise ValueError(f"No stages {unknown}; there are {sorted(STAGES)}")
    if len(stages) == 1:
        return STAGES[stages[0]]
    return tuple((weight, STAGES[stage]) for stage, weight in zip(stages, weights))


def score_mix(base: ScoreMix, stage: list[int] | None, stage_weights: list[float] | None, score_files: list[str] | None,
              files_weight: float = 1.0, whole: bool = False) -> ScoreMix:
    """The score of the options of train.py and play.py: stages and score files mixed by
    weight; neither: `base`."""
    parts = list(parts_of(mix(stage, stage_weights))) if stage else []
    if score_files:
        parts.append((files_weight, files(score_files, whole=whole)))
    if not parts:
        return base
    return parts[0][1] if len(parts) == 1 else tuple(parts)
