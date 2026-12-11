"""Settings of the score. A plain dataclass, so that the score and its tests do not need
the simulator. The values are first settings for experiments, not tuned ones."""

import math
from dataclasses import dataclass, field


# Where a score comes from. "given": put in with Score.set. "random": score_random.py.
# The others: score_patterns.py.
KINDS = ["given", "random", "repeat", "rudiment", "groove", "groove_fill", "syncopation"]
# The grid of the patterns: eighth notes, 4 bars of 4/4.
STEPS_PER_BAR = 8
GRID_STEPS = 4 * STEPS_PER_BAR


@dataclass
class ScoreCfg:
    # Share of every kind of score among the scores that are generated; they need not add
    # up to 1. A kind left out is not generated.
    kind_weights: dict[str, float] = field(default_factory=lambda: {"random": 1.0})

    # -- for the patterns (score_patterns.py) --
    # Tempo, drawn uniformly in whole beats per minute (lowest, highest). A step of the
    # grid, an eighth note, lasts 30 / BPM seconds.
    bpm_range: tuple[int, int] = (60, 120)
    # Chance that a repeat or a rudiment is played in quarter notes, on every other step.
    quarter_note_probability: float = 0.5

    # -- for the random scores (score_random.py), where not said otherwise --
    # Hit times a score can hold: the size of the buffers. A score may use fewer; the
    # rest is padding.
    max_hits: int = 32
    # Hit times of a random score.
    num_hits: int = 16
    # Time before the first hit of a random score, or the first step of the grid [s].
    lead_in_s: float = 0.5
    # Time between two hit times of a random score, drawn uniformly (lowest, highest) [s].
    interval_s: tuple[float, float] = (0.3, 0.6)
    # Target intensity of a hit, of every kind of score, drawn uniformly (lowest, highest). The same two values =
    # fixed. The reward turns it into a tip speed (RewardCfg.min_speed, max_speed).
    intensity_range: tuple[float, float] = (0.5, 0.5)
    # Chance that a hit time of a random score asks for two drums at once.
    double_hit_probability: float = 0.0
    # Time after the last hit that still belongs to the score, of every kind [s]; the episode ends then.
    tail_s: float = 0.5
    # Hits of each hand given to the policy ahead; has to equal ObservationCfg.future_hits.
    future_hits: int = 4

    # "random": every hit on a drum drawn anew. "repeat": one drum per score, hit every time.
    mode: str = "random"
    # Drums to draw from (names of DRUMS in drum_cfg.py); None = all. For drums that turn
    # out to be out of reach. The grooves and fills name their drums themselves.
    drums: list[str] | None = None
    # Pairs of drums never asked for at the same time.
    excluded_pairs: list[tuple[str, str]] = field(default_factory=list)
    # The hands that can play each drum: "left", "right" or "both". Every drum has to be
    # listed. From the reach inside the joint limits, one arm at a time (docs, 2026-12-10):
    # the left arm reaches the hi-hat only at the end of its elbow and wrist range, and the
    # mid tom, the ride and the right crash only with the waist turned; the right arm does
    # not reach the left crash. Ride and right crash as "right" are a choice, not a limit.
    drum_hands: dict[str, str] = field(default_factory=lambda: {
        "snare": "both", "floor": "both", "mid": "both", "high": "both",
        "hihat": "right", "ride": "right", "crash_r": "right", "crash_l": "left"})

    seed: int = 0

    def __post_init__(self):
        def number(name, value, low=0.0, high=math.inf):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"ScoreCfg.{name} = {value!r}: expected a number from {low} to {high}")

        for name in ("max_hits", "num_hits", "future_hits"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"ScoreCfg.{name} = {getattr(self, name)!r}: expected a whole number of at least 1")
        if self.num_hits > self.max_hits:
            raise ValueError(f"ScoreCfg.num_hits = {self.num_hits} does not fit in max_hits = {self.max_hits}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"ScoreCfg.seed = {self.seed!r}: expected a whole number")
        number("lead_in_s", self.lead_in_s)
        number("tail_s", self.tail_s)
        number("double_hit_probability", self.double_hit_probability, high=1.0)
        for name, high in (("interval_s", math.inf), ("intensity_range", 1.0)):
            pair = getattr(self, name)
            if len(pair) != 2:
                raise ValueError(f"ScoreCfg.{name} = {pair!r}: expected (lowest, highest)")
            number(f"{name}[0]", pair[0], high=high)
            number(f"{name}[1]", pair[1], low=pair[0], high=high)
        if self.interval_s[0] <= 0:
            raise ValueError(f"ScoreCfg.interval_s = {self.interval_s!r}: the lowest interval has to be above 0")
        number("quarter_note_probability", self.quarter_note_probability, high=1.0)
        if not isinstance(self.kind_weights, dict) or len(self.kind_weights) == 0:
            raise ValueError(f"ScoreCfg.kind_weights = {self.kind_weights!r}: expected kinds with their shares")
        for kind, weight in self.kind_weights.items():
            if kind not in KINDS or kind == "given":
                raise ValueError(f"ScoreCfg.kind_weights: {kind!r} is not a kind that is generated ({KINDS[1:]})")
            number(f"kind_weights[{kind!r}]", weight)
        if sum(self.kind_weights.values()) <= 0:
            raise ValueError("ScoreCfg.kind_weights: at least one share has to be above 0")
        bpm = self.bpm_range
        if len(bpm) != 2 or any(isinstance(value, bool) or not isinstance(value, int) for value in bpm) or not 0 < bpm[0] <= bpm[1]:
            raise ValueError(f"ScoreCfg.bpm_range = {bpm!r}: expected whole numbers (lowest, highest) above 0")
        if self.mode not in ("random", "repeat"):
            raise ValueError(f"ScoreCfg.mode = {self.mode!r}: expected 'random' or 'repeat'")
        if self.drums is not None and (len(self.drums) == 0 or len(set(self.drums)) != len(self.drums)):
            raise ValueError(f"ScoreCfg.drums = {self.drums!r}: expected None or drum names, each once")
        for pair in self.excluded_pairs:
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError(f"ScoreCfg.excluded_pairs: {pair!r} is not a pair of two different drums")

        if not isinstance(self.drum_hands, dict) or any(hands not in ("left", "right", "both") for hands in self.drum_hands.values()):
            raise ValueError(f"ScoreCfg.drum_hands = {self.drum_hands!r}: expected 'left', 'right' or 'both' for every drum")

    def kinds_in_use(self) -> list[str]:
        return [kind for kind in KINDS if self.kind_weights.get(kind, 0) > 0]

    def max_duration_s(self) -> float:
        """Longest a generated score can last, the lead-in and the tail included [s]."""
        kinds = self.kinds_in_use()
        longest = (self.num_hits - 1) * self.interval_s[1] if "random" in kinds else 0.0
        if kinds != ["random"]:  # a pattern: the last step it can use, at the lowest tempo
            # Quarter notes throughout leave the last eighth of the grid empty.
            quarters_only = set(kinds) <= {"random", "repeat", "rudiment"} and self.quarter_note_probability >= 1.0
            longest = max(longest, (GRID_STEPS - (2 if quarters_only else 1)) * 30.0 / self.bpm_range[0])
        return self.lead_in_s + longest + self.tail_s
