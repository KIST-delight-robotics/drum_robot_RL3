"""Settings of the score. A plain dataclass, so that the score and its tests do not need
the simulator. The values are first settings for experiments, not tuned ones."""

from dataclasses import dataclass, field


@dataclass
class ScoreCfg:
    # Hit times of one score.
    num_hits: int = 16
    # Time before the first hit [s].
    lead_in_s: float = 0.5
    # Time between two hit times, drawn uniformly (lowest, highest) [s].
    interval_s: tuple[float, float] = (0.3, 0.6)
    # Target intensity of a hit, drawn uniformly (lowest, highest). The same two values =
    # fixed. What an intensity means physically is not defined yet.
    intensity_range: tuple[float, float] = (0.5, 0.5)
    # Chance that a hit time asks for two drums at once.
    double_hit_probability: float = 0.0
    # Time after the last hit that still belongs to the score [s]; the episode ends then.
    tail_s: float = 0.5
    # Hit times given to the policy ahead; has to equal ObservationCfg.future_hits.
    future_hits: int = 4

    # "random": every hit on a drum drawn anew. "repeat": one drum per score, hit every time.
    mode: str = "random"
    # Drums to draw from (names of DRUMS in drum_cfg.py); None = all. For drums that turn
    # out to be out of reach.
    drums: list[str] | None = None
    # Pairs of drums never asked for at the same time.
    excluded_pairs: list[tuple[str, str]] = field(default_factory=list)

    seed: int = 0

    def max_duration_s(self) -> float:
        """Longest a score can last, the lead-in and the tail included [s]."""
        return self.lead_in_s + (self.num_hits - 1) * self.interval_s[1] + self.tail_s
