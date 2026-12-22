"""waist_lead: whether the waist turns before the arm, on the way to a hit. For evaluation only,
no reward.

For each hand, from the step its next hit becomes the target (after its hit before, or the start)
to the correct hit on it:

    d0, theta0      tip distance to the drum's centre and waist angle at the start
    theta_half      waist angle when the tip first comes within d0 / 2 (the hit's, if it never did)
    lead = (theta_half - theta0) / (theta_hit - theta0)

counted only when the waist turned at least MIN_TURN on the way. lead near 1: the waist had turned
by the time the tip was half way (waist first); near 0: the arm moved the tip first.
"""

import math

import torch

TERMS = []
MIN_TURN = math.radians(5.0)
# Per hand and drum (hits.py's hand_drum), sums over the counted hits: their number, lead (clamped
# to -1 .. 2), and |theta_hit - theta0| [rad].
STATS = {"waist_lead_hits": "hand_drum", "waist_lead": "hand_drum", "waist_lead_turn": "hand_drum"}


class WaistLead:
    def __init__(self, num_envs: int, num_drums: int, device):
        shape = (num_envs, 2)
        self.num_drums = num_drums
        self.tick = torch.full(shape, -1, dtype=torch.long, device=device)  # target followed, -1: none
        self.drum = torch.zeros(shape, dtype=torch.long, device=device)
        self.start = torch.zeros(shape, device=device)  # theta0
        self.half = torch.full(shape, math.nan, device=device)  # theta_half, nan until reached
        self.distance = torch.zeros(shape, device=device)  # d0

    def reset(self, env_ids: torch.Tensor):
        self.tick[env_ids] = -1
        self.half[env_ids] = math.nan

    def compute(self, aim, hit: torch.Tensor, waist_angle: torch.Tensor, stats: dict):
        """aim: common.Aim of this step (already the hand's next target after a hit). hit: (N, S, 2)
        correct hits of this policy step, `hits.compute`. waist_angle: (N,) [rad]."""
        theta = waist_angle[:, None].expand_as(self.start)
        struck = hit.any(dim=1) & (self.tick >= 0)
        half = torch.where(torch.isnan(self.half), theta, self.half)
        turn = theta - self.start
        counted = struck & (turn.abs() >= MIN_TURN)
        lead = ((half - self.start) / turn.where(counted, torch.ones_like(turn))).clamp(-1.0, 2.0)
        index = self.drum + self.num_drums * torch.arange(2, device=theta.device)
        zeros = torch.zeros(theta.shape[0], 2 * self.num_drums, device=theta.device)
        stats["waist_lead_hits"] = zeros.scatter_add(1, index, counted.float())
        stats["waist_lead"] = zeros.scatter_add(1, index, lead * counted)
        stats["waist_lead_turn"] = zeros.scatter_add(1, index, turn.abs() * counted)
        # A new target (after a hit, a miss, or none before): start following it.
        d = aim.to_centre.norm(dim=-1)
        new = aim.has_hit & (aim.tick != self.tick)
        self.tick = torch.where(new, aim.tick, torch.where(aim.has_hit, self.tick, torch.full_like(self.tick, -1)))
        self.drum = torch.where(new, aim.drum, self.drum)
        self.start = torch.where(new, theta, self.start)
        self.distance = torch.where(new, d, self.distance)
        self.half = torch.where(new, torch.full_like(self.half, math.nan), self.half)
        reached = ~new & (self.tick >= 0) & torch.isnan(self.half) & (d <= 0.5 * self.distance)
        self.half = torch.where(reached, theta, self.half)
