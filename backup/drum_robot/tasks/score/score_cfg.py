"""Settings of the score. A plain dataclass, so that the score and its tests do not need
the simulator. The values are first settings for experiments, not tuned ones."""

import math
from dataclasses import dataclass, field

from drum_robot.tasks.score.common.drum_hands import DRUM_HANDS


# Where a score comes from. "given": put in with Score.set. "random": score_random.py.
# The others: score_patterns.py.
KINDS = ["given", "random", "repeat", "rudiment", "groove", "groove_fill", "syncopation", "file", "rest"]
# The grid of the patterns: eighth notes, 4 bars of 4/4.
STEPS_PER_BAR = 8
GRID_STEPS = 4 * STEPS_PER_BAR
# Stage modules of drum_robot/tasks/stage that ScoreCfg.sheets can name.
SHEET_STAGES = ("zero", "one")


@dataclass
class ScoreCfg:
    # Share of every kind of score among the scores that are generated; they need not add
    # up to 1. A kind left out is not generated.
    kind_weights: dict[str, float] = field(default_factory=lambda: {"random": 1.0})

    # -- for the patterns (score_patterns.py) --
    # Tempo, drawn uniformly in whole beats per minute (lowest, highest). A step of the
    # grid, an eighth note, lasts 30 / BPM seconds.
    bpm_range: tuple[int, int] = (60, 120)
    # If given, the tempo is one of these, drawn uniformly, and bpm_range is not used.
    bpm_values: tuple[int, ...] = ()
    # Chance that a repeat or a rudiment is played in quarter notes, on every other step.
    quarter_note_probability: float = 0.5
    # If given, a repeat or a rudiment is num_hits notes of one of these values, drawn per
    # score, in notes per beat (1 quarter, 2 eighth, 4 sixteenth notes), and not on the grid:
    # quarter_note_probability is then not used.
    note_values: tuple[int, ...] = ()
    # Hands of a repeat. "turns": a drum is drawn, the hands take turns on it (one that a
    # single hand can play, by that hand). "one": a pair (drum, hand) is drawn among those
    # drum_hands allows, each as often, and that hand plays every hit.
    repeat_hands: str = "turns"
    # Drums that move. Empty: one drum for the whole score. Otherwise each hand plays k of
    # its own hits on a drum it can play, then k on another one, never the same twice in a
    # row; k is drawn from these, for each hand by itself. With "one" the hand is then the
    # left or the right, each as often; with "turns" each hand has its own drums.
    drum_change_every: tuple[int, ...] = ()
    # Leave out what drummers do not play (common/natural.py): drums that move after a few
    # hits go to a near one, and a score with two hands on drums one waist mode cannot serve
    # or crossed the wrong way, a hand faster than a sixteenth at 120 BPM, or a crash hit
    # again soon after is drawn again.
    natural: bool = False
    # Score files (score_file.py) to play instead of generated scores: per episode a window
    # of up to max_hits hit times of one of them. The settings of the generators are then
    # not used; lead_in_s, reveal_s, tail_s and natural are.
    files: tuple[str, ...] = ()
    # If given, scores without a hit (lowest, highest) [s] long after the lead-in, drawn per
    # score: the hands only wait (stages.py, stage 0). The generators are then not used.
    rest_s: tuple[float, float] | None = None
    # If given, the scores are Sheets of this stage module (drum_robot/tasks/stage/<name>.py),
    # pool_size of them made at the start and drawn per episode. The other generators are then
    # not used; lead_in_s, reveal_s and tail_s are.
    sheets: str | None = None
    pool_size: int = 4096

    # -- for the random scores (score_random.py), where not said otherwise --
    # Hit times a score can hold: the size of the buffers. A score may use fewer; the
    # rest is padding.
    max_hits: int = 32
    # Hit times of a random score.
    num_hits: int = 16
    # Time before the first hit of a random score, or the first step of the grid [s].
    lead_in_s: float = 0.5
    # The windows (`Score.future`) show the hits of a score from this long before its first
    # hit on, and are empty before [s]: with a lead-in longer than this, every episode starts
    # with a rest. inf: from the start.
    reveal_s: float = math.inf
    # Time between two hit times of a random score, drawn uniformly (lowest, highest) [s].
    interval_s: tuple[float, float] = (0.3, 0.6)
    # Target intensity of a hit, of every kind of score, drawn uniformly (lowest, highest). The same two values =
    # fixed. The reward turns it into a tip speed (RewardCfg.min_speed, max_speed).
    intensity_range: tuple[float, float] = (0.5, 0.5)
    # Chance that a hit time of a random score asks for two drums at once.
    double_hit_probability: float = 0.0
    # Time after the last hit that still belongs to the score, of every kind [s]; the episode ends then.
    tail_s: float = 0.5
    # Hits of each hand given to the policy ahead; has to equal ObservationCfg.future_events.
    future_hits: int = 8

    # "random": every hit on a drum drawn anew. "repeat": one drum per score, hit every time.
    mode: str = "random"
    # Drums to draw from (names of DRUMS in drum_cfg.py); None = all. For drums that turn
    # out to be out of reach. The grooves and fills name their drums themselves.
    drums: list[str] | None = None
    # Pairs of drums never asked for at the same time.
    excluded_pairs: list[tuple[str, str]] = field(default_factory=list)
    # The hands that can play each drum: "left", "right" or "both". Every drum has to be
    # listed. Default: common/drum_hands.py.
    drum_hands: dict[str, str] = field(default_factory=lambda: dict(DRUM_HANDS))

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
        if not self.reveal_s > 0:
            raise ValueError(f"ScoreCfg.reveal_s = {self.reveal_s!r}: expected a time above 0")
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
            if kind not in KINDS or kind in ("given", "file", "rest"):
                raise ValueError(f"ScoreCfg.kind_weights: {kind!r} is not a kind that is generated ({KINDS[1:]})")
            number(f"kind_weights[{kind!r}]", weight)
        if self.rest_s is not None:
            if len(self.rest_s) != 2:
                raise ValueError(f"ScoreCfg.rest_s = {self.rest_s!r}: expected (lowest, highest)")
            number("rest_s[0]", self.rest_s[0])
            number("rest_s[1]", self.rest_s[1], low=self.rest_s[0])
            if self.files:
                raise ValueError("ScoreCfg: rest_s and files do not go together")
        if self.sheets is not None:
            if self.sheets not in SHEET_STAGES:
                raise ValueError(f"ScoreCfg.sheets = {self.sheets!r}: expected one of {SHEET_STAGES}")
            if self.rest_s is not None or self.files:
                raise ValueError("ScoreCfg: sheets goes with neither rest_s nor files")
        if isinstance(self.pool_size, bool) or not isinstance(self.pool_size, int) or self.pool_size < 1:
            raise ValueError(f"ScoreCfg.pool_size = {self.pool_size!r}: expected a whole number of at least 1")
        if sum(self.kind_weights.values()) <= 0:
            raise ValueError("ScoreCfg.kind_weights: at least one share has to be above 0")
        bpm = self.bpm_range
        if len(bpm) != 2 or any(isinstance(value, bool) or not isinstance(value, int) for value in bpm) or not 0 < bpm[0] <= bpm[1]:
            raise ValueError(f"ScoreCfg.bpm_range = {bpm!r}: expected whole numbers (lowest, highest) above 0")
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in self.bpm_values):
            raise ValueError(f"ScoreCfg.bpm_values = {self.bpm_values!r}: expected whole numbers above 0")
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in self.note_values):
            raise ValueError(f"ScoreCfg.note_values = {self.note_values!r}: expected whole numbers of notes per beat above 0")
        if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in self.drum_change_every):
            raise ValueError(f"ScoreCfg.drum_change_every = {self.drum_change_every!r}: expected whole numbers of hits above 0")
        if self.repeat_hands not in ("turns", "one"):
            raise ValueError(f"ScoreCfg.repeat_hands = {self.repeat_hands!r}: expected 'turns' or 'one'")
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

    def lowest_bpm(self) -> int:
        return min(self.bpm_values) if self.bpm_values else self.bpm_range[0]

    def highest_bpm(self) -> int:
        return max(self.bpm_values) if self.bpm_values else self.bpm_range[1]

    def shortest_step_s(self) -> float:
        """Shortest time between two hits of a pattern [s]: an eighth note of the grid, or the
        shortest of note_values, at the highest tempo."""
        step = 30.0 / self.highest_bpm()
        return min(step, 60.0 / self.highest_bpm() / max(self.note_values)) if self.note_values else step

    def max_duration_s(self) -> float:
        """Longest a generated score can last, the lead-in and the tail included [s]."""
        if self.rest_s is not None:
            return self.lead_in_s + self.rest_s[1] + self.tail_s
        if self.sheets is not None:
            import importlib
            return self.lead_in_s + importlib.import_module(f"drum_robot.tasks.stage.{self.sheets}").longest_s() + self.tail_s
        if self.files:
            raise NotImplementedError("Score files are in backup/ until they are read as Sheets")
        kinds = self.kinds_in_use()
        longest = (self.num_hits - 1) * self.interval_s[1] if "random" in kinds else 0.0
        # With note_values, repeats and rudiments are num_hits notes off the grid.
        off_grid = {"repeat", "rudiment"} & set(kinds) if self.note_values else set()
        if off_grid:
            longest = max(longest, (self.num_hits - 1) * 60.0 / self.lowest_bpm() / min(self.note_values))
        on_grid = set(kinds) - off_grid - {"random"}
        if on_grid:  # a pattern on the grid: the last step it can use, at the lowest tempo
            # Quarter notes throughout leave the last eighth of the grid empty.
            quarters_only = on_grid <= {"repeat", "rudiment"} and self.quarter_note_probability >= 1.0
            longest = max(longest, (GRID_STEPS - (2 if quarters_only else 1)) * 30.0 / self.lowest_bpm())
        return self.lead_in_s + longest + self.tail_s
