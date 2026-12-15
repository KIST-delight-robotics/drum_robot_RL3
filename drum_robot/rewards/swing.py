"""How each stroke was made, over the last SWING_WINDOW_S before its hit: for the evaluation
only, no reward. Per correct hit of a hand, from the policy steps in which that target was the
hand's next one and at most SWING_WINDOW_S away:

    peak height of the tip centre above the surface of the drum (as proximity measures it), and how long before the hit
    peak angle of the stick to the surface (up positive: tip above the wrist joint), and when
    mean speed of the tip along the drum's normal and along its surface

The share of the hit speed that the wrist made is stroke_rotation_ratio (stroke.py).
Sampled once per policy step (10 ms).
"""

import torch

from drum_robot.tasks.score.score import Score

TERMS = []
SWING_WINDOW_S = 0.3
# Sums over the correct hits that had a window: their number, the peak height [m] and its
# time before the hit [s], the peak angle [rad] and its time, the mean speeds [m/s].
STATS = {"swing_hits": "env", "swing_height": "env", "swing_height_time": "env", "swing_angle": "env",
         "swing_angle_time": "env", "swing_normal_speed": "env", "swing_tangent_speed": "env"}
_NONE = -1e9


class Swing:
    def __init__(self, num_envs: int, device):
        shape = (num_envs, 2)
        self.height = torch.full(shape, _NONE, device=device)  # peak so far, per hand
        self.height_time = torch.zeros(shape, device=device)
        self.angle = torch.full(shape, _NONE, device=device)
        self.angle_time = torch.zeros(shape, device=device)
        self.normal_speed = torch.zeros(shape, device=device)  # sums over the window
        self.tangent_speed = torch.zeros(shape, device=device)
        self.steps = torch.zeros(shape, device=device)
        self.last_time = torch.full(shape, float("inf"), device=device)  # time to the hand's next hit, last step

    def _clear(self, mask: torch.Tensor):
        for value, empty in ((self.height, _NONE), (self.angle, _NONE), (self.height_time, 0.0), (self.angle_time, 0.0),
                             (self.normal_speed, 0.0), (self.tangent_speed, 0.0), (self.steps, 0.0)):
            value.masked_fill_(mask, empty)

    def reset(self, env_ids: torch.Tensor):
        mask = torch.zeros_like(self.steps, dtype=torch.bool)
        mask[env_ids] = True
        self._clear(mask)
        self.last_time[env_ids] = float("inf")

    def compute(self, score: Score, hit: torch.Tensor, tip_pos: torch.Tensor, tip_vel: torch.Tensor, wrist_pos: torch.Tensor,
                drum_pos: torch.Tensor, drum_normal: torch.Tensor, stats: dict):
        """hit: (N, S, 2) correct hits of this policy step per target, `hits.compute`. tip_pos,
        tip_vel, wrist_pos: (N, 2, 3) now. drum_pos: (N, M, 3), drum_normal: (M, 3)."""
        # A correct hit of a hand: what its window held. The window then starts over for the
        # hand's next target; also when the target changed without a hit (missed, or answered by none).
        struck = hit.any(dim=1) & (self.steps > 0)  # (N, 2)
        stats["swing_hits"] = struck.sum(dim=1).float()
        for name, value in (("swing_height", self.height), ("swing_height_time", self.height_time), ("swing_angle", self.angle),
                            ("swing_angle_time", self.angle_time)):
            stats[name] = (value * struck).sum(dim=1)
        steps = self.steps.clamp(min=1.0)
        stats["swing_normal_speed"] = (self.normal_speed / steps * struck).sum(dim=1)
        stats["swing_tangent_speed"] = (self.tangent_speed / steps * struck).sum(dim=1)
        time = score.time_to_hit[:, 0]  # (N, 2)
        drum = score.next_drum[:, 0]
        self._clear(hit.any(dim=1) | (time > self.last_time + 1e-6) | (drum < 0))
        self.last_time.copy_(torch.where(drum >= 0, time, float("inf")))

        inside = (drum >= 0) & (time >= 0.0) & (time <= SWING_WINDOW_S + 1e-6)
        drum = drum.clamp(min=0)
        normal = drum_normal[drum]  # (N, 2, 3)
        height = ((tip_pos - drum_pos.gather(1, drum[..., None].expand(-1, -1, 3))) * normal).sum(dim=-1)
        stick = tip_pos - wrist_pos
        angle = torch.asin(((stick * normal).sum(dim=-1) / stick.norm(dim=-1).clamp(min=1e-6)).clamp(-1.0, 1.0))
        normal_speed = (tip_vel * normal).sum(dim=-1)
        tangent_speed = (tip_vel.square().sum(dim=-1) - normal_speed.square()).clamp(min=0.0).sqrt()
        higher, steeper = inside & (height > self.height), inside & (angle > self.angle)
        self.height.copy_(torch.where(higher, height, self.height))
        self.height_time.copy_(torch.where(higher, time, self.height_time))
        self.angle.copy_(torch.where(steeper, angle, self.angle))
        self.angle_time.copy_(torch.where(steeper, time, self.angle_time))
        self.normal_speed += normal_speed.abs() * inside
        self.tangent_speed += tangent_speed * inside
        self.steps += inside
