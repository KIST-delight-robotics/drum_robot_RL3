"""Hit matching: which hits of the sticks answer which targets of the score.

Call `step` once per physics step, after the hit detector, with its result of that step.
It sorts what happened into three kinds of event and gives no reward:

    correct   a hit on the drum of a target by the hand the score gives the target to,
              within the timing tolerance of it, the target not answered before
    wrong     a hit that answers no target: another drum, the other hand, too early, too
              late, a second hit on a target already answered, a hit after the score
    missed    a target whose time, tolerance included, went by without a hit, or whose drum
              was hit too early by its hand: such a wrong hit within
              HitMatcherCfg.early_fail_s before the target ends it, and a hit in time after
              that is a wrong hit as well

A hit is what the hit detector calls `hit`, the tip coming down on a played zone, at no
less than HitMatcherCfg.min_hit_speed. A slower contact is neither correct nor wrong and
leaves its target pending: laying the stick on the drum does not answer a target. The
detector's other events (off_center, tip_bad_zone, body_touch) are neither correct nor
wrong either. Beyond the lowest speed it does not matter how hard the hit was: the speed
and the place of a correct hit are kept for the reward. The stick is kept as well; for a
correct hit it is the hand of the target.

A stick that hits several zones of one drum in the same physics step hits once. Two sticks
on one drum in the same step are two hits.

A target is the hit of one hand at a hit time of the score: (hit time index, hand), S x 2
per environment, hand 0 the left stick and 1 the right. Everything kept per target has the shape (N, S, 2) and reads together with the
score, which is not copied: `score.hit_ticks`, `score.drum_ids`, `score.intensity`. Read
it before the environment is reset; the reset replaces the score.
"""

import math

import torch

from drum_robot.tasks.hit_matcher_cfg import HitMatcherCfg
from drum_robot.tasks.score.score import NO_TICK, Score

_NEVER = torch.iinfo(torch.int64).max  # rank of a target that a hit cannot answer


class HitMatcher:
    def __init__(self, cfg: HitMatcherCfg, score: Score, drum_of_zone: torch.Tensor, num_drums: int, physics_dt: float):
        """drum_of_zone: (Z,) drum index of every zone of the hit detector."""
        if not math.isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError(f"physics_dt = {physics_dt!r}: expected a time step above 0")
        self.cfg, self.score = cfg, score
        device = drum_of_zone.device
        num_envs, size = score.hit_ticks.shape
        self.num_targets = size * 2
        self.tolerance_ticks = round(cfg.timing_tolerance_s / physics_dt)
        self.early_ticks = round(cfg.early_fail_s / physics_dt)
        self.zone_in_drum = drum_of_zone[None, :] == torch.arange(num_drums, device=device)[:, None]  # (M, Z)
        self._target_order = torch.arange(self.num_targets, device=device)  # earlier hit time, then the left hand
        self._hand = self._target_order % 2  # (T,) hand of every target: 0 left, 1 right
        self._best = torch.zeros(num_envs, num_drums, dtype=torch.int64, device=device)

        shape = (num_envs, size, 2)
        # State of every target. Neither set: pending.
        self.target_matched = torch.zeros(shape, dtype=torch.bool, device=device)
        self.target_missed = torch.zeros(shape, dtype=torch.bool, device=device)
        # The hit that answered a target; meaningful where target_matched.
        self.actual_tick = torch.zeros(shape, dtype=torch.int64, device=device)  # physics tick of the hit
        self.stick = torch.zeros(shape, dtype=torch.int64, device=device)  # 0 left, 1 right
        self.zone = torch.zeros(shape, dtype=torch.int64, device=device)  # zone of the hit detector
        self.hit_speed = torch.zeros(shape, device=device)  # tip speed towards the surface before the hit [m/s]
        self.hit_distance = torch.zeros(shape, device=device)  # distance from the drum axis / playing radius
        self.hit_swing_speed = torch.zeros(shape, device=device)  # the part of hit_speed that the wrist joint made [m/s]
        self.hit_elbow_speed = torch.zeros(shape, device=device)  # the part of hit_speed that the elbow joint made [m/s]
        self.hit_angle = torch.zeros(shape, device=device)  # angle of the stick to the surface before the hit [rad]

        # What happened since `begin`: new events only, not totals of the episode.
        self.matched_now = torch.zeros(shape, dtype=torch.bool, device=device)
        self.missed_now = torch.zeros(shape, dtype=torch.bool, device=device)
        self.correct_count = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.wrong_count = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.missed_count = torch.zeros(num_envs, dtype=torch.int64, device=device)

    def reset(self, env_ids: torch.Tensor):
        """Make every target of the given environments pending again. What `begin` clears is
        left: it still describes the policy step that ended the episode."""
        self.target_matched[env_ids] = False
        self.target_missed[env_ids] = False

    def begin(self):
        """Start a policy step: clear the events of the last one."""
        self.matched_now.zero_()
        self.missed_now.zero_()
        self.correct_count.zero_()
        self.wrong_count.zero_()
        self.missed_count.zero_()

    def resolved(self) -> torch.Tensor:
        """(N, S, 2) bool: the targets that are over, answered or missed."""
        return self.target_matched | self.target_missed

    def timing_error(self) -> torch.Tensor:
        """(N, S, 2) physics ticks the hit came after its target (negative: before it); 0
        where the target is not matched. For a reward, take it where `matched_now`: a
        target stays matched for the rest of the episode."""
        return torch.where(self.target_matched, self.actual_tick - self.score.hit_ticks[:, :, None], 0)

    def step(self, tick: torch.Tensor, hit: torch.Tensor, speed: torch.Tensor, distance: torch.Tensor,
             swing_speed: torch.Tensor, angle: torch.Tensor, elbow_speed: torch.Tensor | None = None):
        """Process one physics step.

        tick: (N,) physics ticks since the reset, this step included. hit, speed, distance,
        swing_speed, angle, elbow_speed: (N, 2, Z) of the hit detector's result for this step
        (elbow_speed None: 0).
        """
        num_envs, targets = tick.shape[0], self.num_targets
        hit = hit & (speed >= self.cfg.min_hit_speed)  # speed: towards the surface, as the detector gives it
        # Hits per stick and drum. The detector measures speed and distance per drum and
        # writes them to every zone of it that the tip started to touch, so the zones of one
        # hit carry the same two numbers; the lowest zone that was hit stands for the hit.
        on_drum = hit[:, :, None, :] & self.zone_in_drum  # (N, 2, M, Z)
        struck = on_drum.any(dim=-1)  # (N, 2, M)
        zone = on_drum.to(torch.uint8).argmax(dim=-1)  # (N, 2, M)
        speed, distance = speed.gather(2, zone), distance.gather(2, zone)  # (N, 2, M)
        swing_speed, angle = swing_speed.gather(2, zone), angle.gather(2, zone)
        elbow_speed = torch.zeros_like(swing_speed) if elbow_speed is None else elbow_speed.gather(2, zone)

        # Targets, flat: (N, T).
        drum = self.score.drum_ids.view(num_envs, targets)
        exists = drum >= 0
        drum = drum.clamp(min=0)
        # Ticks after the target. Unused hit times (NO_TICK) count as now, so that nothing
        # below overflows; they have no drum and are left out by `exists`.
        hit_ticks = torch.where(self.score.hit_ticks != NO_TICK, self.score.hit_ticks, tick[:, None])
        late = (tick[:, None] - hit_ticks)[:, :, None].expand(-1, -1, 2).reshape(num_envs, targets)
        in_time = late.abs() <= self.tolerance_ticks
        matched, missed = self.target_matched.view(num_envs, targets), self.target_missed.view(num_envs, targets)
        matched_now, missed_now = self.matched_now.view(num_envs, targets), self.missed_now.view(num_envs, targets)
        # Among the targets a hit could answer, the nearest in time wins; then the earlier
        # hit time. A stick answers the targets of its own hand only.
        rank = late.abs() * targets + self._target_order

        # One stick after the other.
        for stick in range(2):
            own = self._hand == stick  # (T,) the targets of this hand
            open_targets = exists & own & in_time & ~matched & ~missed & struck[:, stick].gather(1, drum)
            key = torch.where(open_targets, rank, _NEVER)
            best = self._best.fill_(_NEVER).scatter_reduce_(1, drum, key, "amin")  # (N, M) per drum
            chosen = open_targets & (key == best.gather(1, drum))  # at most one target per drum
            matched |= chosen
            matched_now |= chosen
            self.correct_count += chosen.sum(dim=1)
            wrong = struck[:, stick] & (best == _NEVER)  # (N, M) hits that answer no target
            self.wrong_count += wrong.sum(dim=1)
            # A wrong hit of a hand shortly before a target of that hand on the drum was the try at it.
            too_early = (exists & own & ~matched & ~missed & (late < -self.tolerance_ticks) & (late >= -self.early_ticks)
                         & wrong.gather(1, drum))
            missed |= too_early
            missed_now |= too_early
            self.missed_count += too_early.sum(dim=1)
            for buffer, value in ((self.actual_tick, tick[:, None]), (self.stick, stick),
                                  (self.zone, zone[:, stick].gather(1, drum)),
                                  (self.hit_speed, speed[:, stick].gather(1, drum)),
                                  (self.hit_distance, distance[:, stick].gather(1, drum)),
                                  (self.hit_swing_speed, swing_speed[:, stick].gather(1, drum)),
                                  (self.hit_elbow_speed, elbow_speed[:, stick].gather(1, drum)),
                                  (self.hit_angle, angle[:, stick].gather(1, drum))):
                flat = buffer.view(num_envs, targets)
                flat.copy_(torch.where(chosen, value, flat))

        # A target is missed once its last tick has gone by, the hits of that tick included.
        gone = exists & ~matched & ~missed & (late >= self.tolerance_ticks)
        missed |= gone
        missed_now |= gone
        self.missed_count += gone.sum(dim=1)
