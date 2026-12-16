"""Tests of the hit matcher, with made-up hits. They do not need the simulator.

    pytest tests/test_hit_matcher.py
"""

import pytest
import torch

from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.hit_matcher_cfg import HitMatcherCfg
from drum_robot.tasks.score.score import Score
from drum_robot.tasks.score.score_cfg import ScoreCfg

from test_score import HAND_POS, POS

N = 3
NAMES = ["snare", "floor", "mid", "high", "hihat", "ride", "crash_r", "crash_l"]
# Zones of the made-up detector: drums 0 and 1 have two zones each, the others one.
DRUM_OF_ZONE = torch.tensor([0, 0, 1, 1, 2, 3, 4, 5, 6, 7])
ZONE = {0: 0, 1: 2, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8, 7: 9}  # first zone of every drum
DT = 0.001
LEFT, RIGHT = 0, 1
PLAY_EVERY_TICK = False


class Run:
    """A score for environment 0 (the others have none) and a matcher, stepped tick by tick."""

    def __init__(self, targets, tolerance_s=0.05):
        """targets: list of (tick, left drum) or (tick, left drum, right drum), ascending;
        None for a hand that does not play."""
        self.score = Score(ScoreCfg(), N, NAMES, POS, HAND_POS, DT, "cpu")
        self.all = torch.arange(N)
        self.matcher = HitMatcher(HitMatcherCfg(timing_tolerance_s=tolerance_s), self.score, DRUM_OF_ZONE, 8, DT)
        self.give(0, targets)
        self.tick = 0
        self.correct = torch.zeros(N, dtype=torch.long)
        self.wrong, self.missed = self.correct.clone(), self.correct.clone()

    def give(self, env, targets):
        ticks = torch.tensor([[t[0] for t in targets]])
        drum = torch.tensor([[[-1 if d is None else d for d in (t[1], t[2] if len(t) > 2 else None)] for t in targets]])
        intensity = (drum >= 0).float() * torch.tensor([0.3, 0.7])
        self.score.set(torch.tensor([env]), ticks, drum, intensity)

    def play(self, hits, until):
        """hits: {tick: [(env, stick, zone, speed, distance, swing speed, angle, elbow speed), ...]}. One policy step from the
        current tick to `until`; the events are added to the totals."""
        self.matcher.begin()
        # Only the ticks at which something can happen are stepped: those with a hit, those
        # around the end of a target's time window, and the last one. PLAY_EVERY_TICK = True
        # steps them all, as the environment does; the results are the same (checked 2026-12-15).
        edge = self.matcher.tolerance_ticks
        busy = set(hits) | {until} | {t + k for t in self.score.hit_ticks.flatten().tolist() for k in (edge, edge + 1)}
        while self.tick < until:
            self.tick = self.tick + 1 if PLAY_EVERY_TICK else min(t for t in busy if t > self.tick)
            hit = torch.zeros(N, 2, len(DRUM_OF_ZONE), dtype=torch.bool)
            speed, distance = torch.zeros(N, 2, len(DRUM_OF_ZONE)), torch.zeros(N, 2, len(DRUM_OF_ZONE))
            swing, angle, elbow = torch.zeros_like(speed), torch.zeros_like(speed), torch.zeros_like(speed)
            for env, stick, zone, v, d, w, a, e in ((*h, 0.0)[:8] for h in hits.get(self.tick, [])):
                drum_zones = DRUM_OF_ZONE == DRUM_OF_ZONE[zone]
                hit[env, stick, zone] = True
                speed[env, stick, drum_zones], distance[env, stick, drum_zones] = v, d  # per drum, as the detector gives them
                swing[env, stick, drum_zones], angle[env, stick, drum_zones], elbow[env, stick, drum_zones] = w, a, e
            self.matcher.step(torch.full((N,), self.tick), hit, speed, distance, swing, angle, elbow)
        self.correct += self.matcher.correct_count
        self.wrong += self.matcher.wrong_count
        self.missed += self.matcher.missed_count
        return self

    def totals(self, env=0):
        return self.correct[env].item(), self.wrong[env].item(), self.missed[env].item()


def hit(stick, drum, env=0, speed=1.0, distance=0.2, swing=0.0, angle=0.0, elbow=0.0):
    """swing, elbow: the parts of the speed that the wrist and the elbow turning made. angle: of the stick to the surface."""
    return (env, stick, ZONE[drum], speed, distance, swing, angle, elbow)


def only(target_tick, hit_tick, drum=0, hit_drum=0, stick=LEFT, hand=LEFT):
    """One target, given to `hand`, and one hit by `stick`."""
    target = (target_tick, drum) if hand == LEFT else (target_tick, None, drum)
    return Run([target]).play({hit_tick: [hit(stick, hit_drum)]}, target_tick + 200)


def test_hit_on_time_early_and_late():
    for tick, error in ((1000, 0), (980, -20), (1030, 30)):
        run = only(1000, tick)
        assert run.totals() == (1, 0, 0)
        assert run.matcher.target_matched[0, 0, 0] and not run.matcher.target_missed[0].any()
        assert run.matcher.timing_error()[0, 0, 0] == error and run.matcher.actual_tick[0, 0, 0] == tick


def test_both_ends_of_the_tolerance_count():
    assert only(1000, 950).totals() == (1, 0, 0)
    assert only(1000, 1050).totals() == (1, 0, 0)
    assert only(1000, 949).totals() == (0, 1, 1)  # too early: a wrong hit, which ends the target as missed
    assert only(1000, 1051).totals() == (0, 1, 1)  # too late: missed at 1050, then a wrong hit


def test_hit_too_early_ends_the_target():
    run = Run([(1000, 0)]).play({900: [hit(LEFT, 0)]}, 905)  # 100 before: within early_fail_s (150)
    assert run.totals() == (0, 1, 1) and run.matcher.target_missed[0, 0, 0] and run.matcher.missed_now[0, 0, 0]
    run.play({1000: [hit(LEFT, 0)]}, 1200)  # in time, but the target has ended
    assert run.totals() == (0, 2, 1) and not run.matcher.target_matched[0].any()


def test_hit_long_before_a_target_leaves_it():
    run = Run([(1000, 0)]).play({849: [hit(LEFT, 0)]}, 900)  # 151 before: outside early_fail_s
    assert run.totals() == (0, 1, 0) and not run.matcher.target_missed[0].any()
    assert run.play({1000: [hit(LEFT, 0)]}, 1200).totals() == (1, 1, 0)


def test_early_hit_on_another_drum_leaves_the_target():
    run = Run([(1000, 0)]).play({900: [hit(LEFT, 3)]}, 905)
    assert run.totals() == (0, 1, 0)
    assert run.play({1000: [hit(LEFT, 0)]}, 1200).totals() == (1, 1, 0)


def test_correct_hit_does_not_end_the_next_target():
    run = Run([(1000, 0), (1120, 0)]).play({1010: [hit(LEFT, 0)]}, 1015)  # 110 before the second target
    assert run.totals() == (1, 0, 0) and not run.matcher.target_missed[0].any()
    assert run.play({1120: [hit(LEFT, 0)]}, 1300).totals() == (2, 0, 0)


def test_early_rule_can_be_turned_off():
    score = Score(ScoreCfg(), N, NAMES, POS, HAND_POS, DT, "cpu")
    score.set(torch.tensor([0]), torch.tensor([[1000]]), torch.tensor([[[0, -1]]]), torch.tensor([[[0.3, 0.0]]]))
    matcher = HitMatcher(HitMatcherCfg(early_fail_s=0.0), score, DRUM_OF_ZONE, 8, DT)
    matcher.begin()
    for tick in (900, 1000):
        struck = torch.zeros(N, 2, len(DRUM_OF_ZONE), dtype=torch.bool)
        struck[0, LEFT, ZONE[0]] = True
        zeros = torch.zeros(N, 2, len(DRUM_OF_ZONE))
        matcher.step(torch.full((N,), tick), struck, torch.ones(N, 2, len(DRUM_OF_ZONE)), zeros, zeros, zeros)
    assert matcher.target_matched[0, 0, 0] and matcher.wrong_count[0] == 1 and matcher.missed_count[0] == 0


def test_wrong_drum():
    run = only(1000, 1000, drum=0, hit_drum=3)
    assert run.totals() == (0, 1, 1)


def test_second_hit_on_a_target_is_wrong():
    run = Run([(1000, 0)]).play({1000: [hit(LEFT, 0)], 1020: [hit(LEFT, 0)], 1040: [hit(RIGHT, 0)]}, 1200)
    assert run.totals() == (1, 2, 0)
    assert run.matcher.actual_tick[0, 0, 0] == 1000  # the first hit stays the answer


def test_missed_once():
    run = Run([(1000, 0)])
    run.play({}, 1049)
    assert run.totals() == (0, 0, 0) and not run.matcher.target_missed[0].any()  # still pending
    run.play({}, 1050)
    assert run.totals() == (0, 0, 1) and run.matcher.missed_now[0, 0, 0]
    run.play({}, 2000)
    assert run.totals() == (0, 0, 1) and not run.matcher.missed_now.any()  # not again
    assert not (run.matcher.target_matched & run.matcher.target_missed).any()


def test_only_the_hand_of_the_target_counts():
    for hand in (LEFT, RIGHT):
        run = only(1000, 1010, stick=hand, hand=hand)
        assert run.totals() == (1, 0, 0) and run.matcher.stick[0, 0, hand] == hand
        assert run.matcher.target_matched[0, 0].tolist() == [hand == LEFT, hand == RIGHT]
        other = only(1000, 1010, stick=1 - hand, hand=hand)  # the right drum at the right time, the other hand
        assert other.totals() == (0, 1, 1) and not other.matcher.target_matched[0].any()


def test_other_hand_does_not_end_the_target():
    # The right stick hits the snare shortly before the left hand's target: a wrong hit, and
    # the left hand can still answer. early_fail_s is about the hand of the target.
    run = Run([(1000, 0)]).play({900: [hit(RIGHT, 0)]}, 905)
    assert run.totals() == (0, 1, 0) and not run.matcher.target_missed[0].any()
    assert run.play({1000: [hit(LEFT, 0)]}, 1200).totals() == (1, 1, 0)


def test_two_drums_at_once():
    run = Run([(1000, 0, 4)]).play({1000: [hit(LEFT, 0), hit(RIGHT, 4)]}, 1200)  # snare left, hi-hat right
    assert run.totals() == (2, 0, 0) and run.matcher.stick[0, 0].tolist() == [LEFT, RIGHT]
    run = Run([(1000, 0, 4)]).play({1000: [hit(RIGHT, 0), hit(LEFT, 4)]}, 1200)  # the hands crossed
    assert run.totals() == (0, 2, 2)
    run = Run([(1000, 4, 0)]).play({1000: [hit(RIGHT, 0), hit(LEFT, 4)]}, 1200)  # the left hand has the higher drum
    assert run.totals() == (2, 0, 0) and run.matcher.stick[0, 0].tolist() == [LEFT, RIGHT]
    run = Run([(1000, 0, 4)]).play({1000: [hit(LEFT, 0)]}, 1200)  # only one of the two
    assert run.totals() == (1, 0, 1)
    assert run.matcher.target_matched[0, 0].tolist() == [True, False] and run.matcher.target_missed[0, 0].tolist() == [False, True]
    run = Run([(1000, 0, 4)]).play({1000: [hit(LEFT, 0), hit(RIGHT, 0)]}, 1200)  # both hands on the snare
    assert run.totals() == (1, 1, 1)
    run = Run([(1000, 0, 0)]).play({1000: [hit(LEFT, 0), hit(RIGHT, 0)]}, 1200)  # the snare asked of both hands
    assert run.totals() == (2, 0, 0)


def test_zones_of_one_drum_are_one_hit():
    both_zones = [(0, LEFT, 0, 2.0, 0.1, 0.0, 0.0), (0, LEFT, 1, 2.0, 0.1, 0.0, 0.0)]  # drum 0 has zones 0 and 1
    run = Run([(1000, 0)]).play({1000: both_zones}, 1200)
    assert run.totals() == (1, 0, 0) and run.matcher.zone[0, 0, 0] == 0  # the lowest zone stands for it
    run = Run([(1000, 3)]).play({1000: both_zones}, 1200)  # on a drum that was not asked for: one wrong hit
    assert run.totals() == (0, 1, 1)


def test_hits_at_several_ticks_of_one_policy_step():
    run = Run([(1000, 0), (1300, 1)])
    run.play({}, 995)
    run.play({996: [hit(LEFT, 0)], 999: [hit(RIGHT, 5)], 1003: [hit(LEFT, 0)]}, 1005)  # ten ticks, three hits
    assert (run.matcher.correct_count[0], run.matcher.wrong_count[0], run.matcher.missed_count[0]) == (1, 2, 0)
    assert run.matcher.actual_tick[0, 0, 0] == 996 and run.matcher.timing_error()[0, 0, 0] == -4
    assert run.matcher.matched_now[0].sum() == 1


def test_one_hit_that_fits_two_targets_takes_the_nearest():
    targets = [(1000, 0), (1060, 0)]  # the same drum twice, the windows overlap
    run = Run(targets).play({1035: [hit(LEFT, 0)]}, 1040)  # 35 after the first, 25 before the second
    assert run.matcher.target_matched[0, :2, 0].tolist() == [False, True]
    run = Run(targets).play({1030: [hit(LEFT, 0)]}, 1040)  # as far from both: the earlier one
    assert run.matcher.target_matched[0, :2, 0].tolist() == [True, False]
    run = Run(targets).play({1030: [hit(LEFT, 0)], 1031: [hit(LEFT, 0)]}, 1200)  # two hits take one target each
    assert run.totals() == (2, 0, 0) and run.matcher.actual_tick[0, :2, 0].tolist() == [1030, 1031]


def test_late_target_stays_in_the_observation_until_it_is_resolved():
    run = Run([(1000, 0), (1300, 1), (1600, 2), (1900, 3), (2200, 4)])
    run.play({}, 1030)
    goal, time, _ = run.score.future(torch.full((N,), 1030), run.matcher.resolved())
    assert goal[0, 0, 0].argmax() == 0 and time[0, 0, 0].item() == pytest.approx(-0.03)  # late, and still to be hit
    run.play({1040: [hit(LEFT, 0)]}, 1045)
    assert run.totals() == (1, 0, 0) and run.matcher.timing_error()[0, 0, 0] == 40
    goal, time, _ = run.score.future(torch.full((N,), 1045), run.matcher.resolved())
    assert goal[0, 0, 0].argmax() == 1 and time[0, 0, 0].item() == pytest.approx(0.255)  # answered: the next one
    # A target that is missed moves on as well, and so does one answered ahead of its time.
    run.play({}, 1350)
    assert run.totals() == (1, 0, 1) and run.matcher.resolved()[0, :3, 0].tolist() == [True, True, False]
    run.play({1570: [hit(LEFT, 2)]}, 1575)
    goal, time, _ = run.score.future(torch.full((N,), 1575), run.matcher.resolved())
    assert goal[0, 0, 0].argmax() == 3 and time[0, 0, 0].item() == pytest.approx(0.325)


def test_details_of_a_correct_hit():
    run = Run([(1000, 0, 4)]).play({990: [hit(RIGHT, 4, speed=2.5, distance=0.4)], 1010: [hit(LEFT, 0, speed=1.5, distance=0.1)]}, 1200)
    m = run.matcher
    assert m.matched_now[0, 0].all() and m.stick[0, 0].tolist() == [LEFT, RIGHT]
    assert m.actual_tick[0, 0].tolist() == [1010, 990] and m.timing_error()[0, 0].tolist() == [10, -10]
    assert torch.allclose(m.hit_speed[0, 0], torch.tensor([1.5, 2.5])) and torch.allclose(m.hit_distance[0, 0], torch.tensor([0.1, 0.4]))
    assert m.zone[0, 0].tolist() == [ZONE[0], ZONE[4]]
    # What was asked for is read from the score at the same place.
    assert run.score.drum_ids[0, 0].tolist() == [0, 4] and run.score.hit_ticks[0, 0] == 1000
    assert torch.allclose(run.score.intensity[0, 0], torch.tensor([0.3, 0.7]))


def test_empty_slots_and_unused_entries_are_no_targets():
    run = Run([(1000, 2)]).play({}, 3000)
    assert run.totals() == (0, 0, 1)  # the one target; not its empty slot, not the 15 unused hit times
    assert run.matcher.target_missed[0].sum() == 1


def test_stopping_early_does_not_miss_the_targets_ahead():
    run = Run([(1000, 0), (1300, 1), (1600, 2)]).play({1000: [hit(LEFT, 0)]}, 1100)  # stopped at 1100 from outside
    assert run.totals() == (1, 0, 0)
    assert not run.matcher.target_missed.any()
    assert (~run.matcher.target_matched[0] & (run.score.drum_ids[0] >= 0)).sum() == 2  # two still pending


def test_environments_are_independent():
    run = Run([(1000, 0)])
    run.give(1, [(1000, 3)])
    run.give(2, [(2000, 0)])
    run.play({1000: [hit(LEFT, 0, env=0), hit(LEFT, 0, env=1), hit(LEFT, 0, env=2)]}, 1200)
    assert run.totals(0) == (1, 0, 0)
    assert run.totals(1) == (0, 1, 1)  # asked for the high tom
    assert run.totals(2) == (0, 1, 0)  # its target is still ahead


def test_reset_of_one_environment():
    run = Run([(1000, 0)])
    run.give(1, [(1000, 0)])
    run.play({1000: [hit(LEFT, 0, env=0), hit(LEFT, 0, env=1)]}, 1010)
    run.matcher.reset(torch.tensor([1]))
    assert run.matcher.target_matched[0, 0, 0] and not run.matcher.target_matched[1].any()
    assert run.matcher.correct_count.tolist() == [1, 1, 0]  # the events of the step are kept until the next one
    run.give(1, [(100, None, 5)])  # the new episode of environment 1 starts its ticks again; a target of the right hand
    run.matcher.begin()
    run.matcher.step(torch.tensor([1011, 100, 1011]), *no_hits(env=1, stick=RIGHT, drum=5))
    assert run.matcher.correct_count.tolist() == [0, 1, 0] and run.matcher.stick[1, 0, RIGHT] == RIGHT


def no_hits(env, stick, drum):
    """Tensors of one tick with a single hit."""
    hit_ = torch.zeros(N, 2, len(DRUM_OF_ZONE), dtype=torch.bool)
    hit_[env, stick, ZONE[drum]] = True
    zeros = torch.zeros(N, 2, len(DRUM_OF_ZONE))
    return hit_, torch.ones(N, 2, len(DRUM_OF_ZONE)), zeros, zeros, zeros


def test_hit_in_the_last_step_of_the_episode():
    run = Run([(1000, 0)])
    end = int(run.score.end_tick[0])  # 1500: last hit + tail
    assert end == 1500
    run.play({}, end - 10)
    run.play({end: [hit(LEFT, 0)]}, end)  # the last policy step; the environment resets after it
    assert (run.matcher.correct_count[0], run.matcher.wrong_count[0], run.matcher.missed_count[0]) == (0, 1, 0)
    short_tail = Run([(1000, 0)])
    short_tail.play({}, 1040)
    short_tail.play({1050: [hit(LEFT, 0)]}, 1050)  # answered at the very last tick of its window
    assert (short_tail.matcher.correct_count[0], short_tail.matcher.missed_count[0]) == (1, 0)


def test_timing_error_is_zero_where_nothing_matched():
    run = Run([(1000, 0), (1300, 1)]).play({1010: [hit(LEFT, 0)]}, 1100)
    error = run.matcher.timing_error()
    assert error[0, 0, 0] == 10 and error.sum() == 10  # pending targets, empty slots and unused hit times: 0
    assert (error.abs() <= run.matcher.tolerance_ticks).all()


def test_bad_settings_are_refused():
    for value in (-0.01, float("nan"), float("inf"), "0.05"):
        with pytest.raises(ValueError):
            HitMatcherCfg(timing_tolerance_s=value)
        with pytest.raises(ValueError):
            HitMatcherCfg(min_hit_speed=value)
        with pytest.raises(ValueError):
            HitMatcherCfg(early_fail_s=value)
    score = Score(ScoreCfg(), N, NAMES, POS, HAND_POS, DT, "cpu")
    for dt in (0.0, -0.001, float("nan")):
        with pytest.raises(ValueError):
            HitMatcher(HitMatcherCfg(), score, DRUM_OF_ZONE, 8, dt)


def test_slow_contact_is_no_hit():
    assert HitMatcherCfg().min_hit_speed == 0.5
    # Laid on the drum at the right time: not correct, not wrong, and the target is missed.
    run = Run([(1000, 0)]).play({1000: [hit(LEFT, 0, speed=0.42)]}, 1200)
    assert run.totals() == (0, 0, 1)
    # On a drum that was not asked for: not a wrong hit either.
    run = Run([(1000, 0)]).play({1000: [hit(LEFT, 3, speed=0.2)]}, 1040)
    assert run.totals() == (0, 0, 0)
    # The target stays pending: a real hit after the slow contact still answers it.
    run = Run([(1000, 0)]).play({990: [hit(LEFT, 0, speed=0.3)], 1020: [hit(LEFT, 0, speed=1.5)]}, 1200)
    assert run.totals() == (1, 0, 0) and run.matcher.actual_tick[0, 0, 0] == 1020 and run.matcher.stick[0, 0, 0] == LEFT
    # Exactly the lowest speed counts.
    assert Run([(1000, 0)]).play({1000: [hit(LEFT, 0, speed=0.5)]}, 1200).totals() == (1, 0, 0)
    assert Run([(1000, 0)]).play({1000: [hit(LEFT, 0, speed=0.49)]}, 1200).totals() == (0, 0, 1)



def test_how_the_stick_moved_is_kept_per_target():
    run = Run([(1000, 0), (1300, 0), (1600, None, 3)])
    run.play({1000: [hit(LEFT, 0, speed=2.0, swing=1.5, angle=0.4)]}, 1005)
    m = run.matcher
    assert m.hit_swing_speed[0, 0, LEFT].item() == pytest.approx(1.5) and m.hit_angle[0, 0, LEFT].item() == pytest.approx(0.4)
    # The next hit, in the same policy step as another: each target has its own numbers,
    # and nothing of the hit before is left on them.
    run.play({1300: [hit(LEFT, 0, speed=1.0)], 1302: [hit(RIGHT, 5, speed=3.0, swing=3.0, angle=1.0)]}, 1310)  # the right one is wrong
    run.play({1600: [hit(RIGHT, 3, speed=3.0, swing=-0.5, angle=0.2)]}, 1605)
    assert run.totals() == (3, 1, 0)
    assert torch.allclose(m.hit_swing_speed[0, :3], torch.tensor([[1.5, 0.0], [0.0, 0.0], [0.0, -0.5]]))
    assert m.hit_angle[0, 1, LEFT] == 0 and m.hit_angle[0, 2, RIGHT].item() == pytest.approx(0.2)
