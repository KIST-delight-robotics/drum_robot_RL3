"""Which hand plays a hit of a score. Used by the generators (score_random.py,
score_patterns.py) when they make a score; nothing here runs during an episode.

Hand 0 is the left, hand 1 the right, as in the score.
"""

import numpy as np
import torch

HANDS = {"left": (True, False), "right": (False, True), "both": (True, True)}


def tables(drum_names: list[str], drum_hands: dict[str, str], drum_pos: torch.Tensor, hand_pos: torch.Tensor) -> dict:
    """What the hand rules need, built once.

    drum_hands: for every drum "left", "right" or "both", the hands that can play it
    (ScoreCfg.drum_hands). drum_pos: (D, 3) centres of the drums. hand_pos: (2, 3) where
    the stick tips are at the start of an episode, in the same frame.
    """
    missing = [name for name in drum_names if name not in drum_hands]
    if missing:
        raise ValueError(f"ScoreCfg.drum_hands does not say which hands can play {missing}")
    if drum_pos.shape != (len(drum_names), 3) or hand_pos.shape != (2, 3):
        raise ValueError(f"drum_pos {tuple(drum_pos.shape)} and hand_pos {tuple(hand_pos.shape)}: "
                         f"expected ({len(drum_names)}, 3) and (2, 3)")
    ok = torch.tensor([HANDS[drum_hands[name]] for name in drum_names], device=drum_pos.device)  # (D, 2)
    hands = {
        "ok": ok,
        "x": drum_pos[:, 0].clone(),  # (D,) the left arm is on the side of the lower x
        "distance": torch.cdist(drum_pos, drum_pos),  # (D, D) [m]
        "start_distance": torch.cdist(hand_pos, drum_pos),  # (2, D) [m]
        # (D, D) two drums that the two hands can play at once, one each.
        "pair": (ok[:, None, 0] & ok[None, :, 1]) | (ok[:, None, 1] & ok[None, :, 0]),
    }
    hands["cpu"] = {name: value.cpu() for name, value in hands.items()}  # for `sequential`
    return hands


def one_hand(drum: torch.Tensor, right: torch.Tensor, hands: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Give each drum to the wanted hand, or to the only hand that can play it.

    drum: drum indices, -1 = none. right: bool of the same shape, True = the right hand is
    wanted. Returns the drum of the left and of the right hand, -1 = the hand does not play.
    """
    able = hands["ok"][drum.clamp(min=0)]  # (..., 2)
    right = torch.where(able.all(dim=-1), right, able[..., 1])
    return torch.where(right, -1, drum), torch.where(right, drum, -1)


def pair(a: torch.Tensor, b: torch.Tensor, hands: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Two drums at once: the drum of the left and of the right hand. A drum that one hand
    only can play goes to that hand; otherwise the drum with the lower x goes to the left.
    The pair has to be one of hands["pair"]."""
    ok, x = hands["ok"], hands["x"]
    a_, b_ = a.clamp(min=0), b.clamp(min=0)
    a_can_be_left, b_can_be_left = ok[a_, 0] & ok[b_, 1], ok[b_, 0] & ok[a_, 1]
    a_is_left = torch.where(a_can_be_left & b_can_be_left, x[a_] <= x[b_], a_can_be_left)
    return torch.where(a_is_left, a, b), torch.where(a_is_left, b, a)


def sequential(ticks: torch.Tensor, first: torch.Tensor, second: torch.Tensor, hands: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Give the hits of scores to the hands one after the other, in time.

    ticks: (n, K) ascending. first: (n, K) drum of every hit time, -1 = no hit then.
    second: (n, K) a second drum at the same time, -1 = none. Returns the drum of the left
    and of the right hand, (n, K) each, -1 = the hand does not play.

    One drum:
      1. a drum that one hand only can play goes to that hand;
      2. the drum of the hit before goes to the other hand: a drum hit again alternates;
      3. otherwise the hand that has to move slower: distance from the drum it hit last
         (from where it starts, if it has not hit yet) / time since that hit (since the
         start of the episode);
      4. the same for both: the hand that did not play the hit before.
    Two drums: `pair`. Both hands then count as having just played.

    Loops over the hit times; the scores are handled together. The loop runs on the CPU
    with numpy: it is some thousand small operations, which cost 35 ms per reset as torch
    operations on the GPU and 14 ms on the CPU, however few the scores (check_env.py,
    2026-12-11).
    """
    n, size = first.shape
    target = first.device
    hands, ticks, first, second = hands["cpu"], ticks.cpu(), first.cpu(), second.cpu()
    pair_left, pair_right = (drums.numpy() for drums in pair(first, second, hands))
    ok, distance, start_distance = hands["ok"].numpy(), hands["distance"].numpy(), hands["start_distance"].numpy()
    ticks, first, second = ticks.numpy(), first.numpy(), second.numpy()
    # What does not depend on the hits before, for all hit times at once.
    index = np.maximum(first, 0)
    active = first >= 0
    double = active & (second >= 0)
    able = ok[index]  # (n, K, 2)
    two_handed, only_right = able.all(axis=-1), able[..., 1]
    from_start = start_distance.T[index]  # (n, K, 2)
    rows = np.arange(n)
    left, right = np.full_like(first, -1), np.full_like(first, -1)
    last_drum = np.full((n, 2), -1, dtype=np.int64)  # per hand
    last_tick = np.zeros((n, 2), dtype=np.int64)
    last_hand = np.full(n, -1, dtype=np.int64)  # hand of the hit before; -1 = none, or both
    for k in range(size):
        drum = first[:, k]
        travel = np.where(last_drum >= 0, distance[np.maximum(last_drum, 0), index[:, k, None]], from_start[:, k])  # (n, 2)
        speed = travel / np.maximum(ticks[:, k, None] - last_tick, 1)
        rested_is_right = last_hand == 0  # without a hit before: the left
        use_right = np.where(speed[:, 0] == speed[:, 1], rested_is_right, speed[:, 1] < speed[:, 0])
        again = (last_hand >= 0) & (last_drum[rows, np.maximum(last_hand, 0)] == drum)
        use_right = np.where(again, rested_is_right, use_right)
        use_right = np.where(two_handed[:, k], use_right, only_right[:, k])
        now = np.stack([np.where(double[:, k], pair_left[:, k], np.where(active[:, k] & ~use_right, drum, -1)),
                        np.where(double[:, k], pair_right[:, k], np.where(active[:, k] & use_right, drum, -1))], axis=1)  # (n, 2)
        left[:, k], right[:, k] = now[:, 0], now[:, 1]
        last_drum = np.where(now >= 0, now, last_drum)
        last_tick = np.where(now >= 0, ticks[:, k, None], last_tick)
        last_hand = np.where(double[:, k], -1, np.where(active[:, k], use_right.astype(np.int64), last_hand))
    return torch.from_numpy(left).to(target), torch.from_numpy(right).to(target)
