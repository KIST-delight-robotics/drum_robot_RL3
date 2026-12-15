"""waist, waist_motion: the waist joint at the angle of its mode, and quiet (RewardCfg).

Three modes with a fixed angle each. A hand's next open hit asks for the mode of its drum;
the earlier of the two hands' hits decides, the larger mode if they are at the same time,
mode 0 with nothing left to play.
"""

import math

import torch

from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score import Score

TERMS = ["waist", "waist_motion"]
STATS = {
    # Sums over the policy steps: how far the waist joint is from the angle of its mode
    # [rad], its speed [rad/s], and the changes of the mode.
    "waist_error": "env", "waist_speed": "env", "waist_switches": "env",
    # Per mode: policy steps in it and the sum of the waist error in them [rad]; targets
    # whose own drum and hand ask for it that were answered or missed, and those answered.
    "mode_steps": "mode", "mode_error": "mode", "mode_targets": "mode", "mode_correct": "mode",
}
NUM_MODES = 3

# Modes other than 0, by (hand, drum). Left mid tom: played across the trunk; left floor
# tom: not reached in mode 0 (docs, 2026-12-15).
WAIST_MODE = {("right", "floor"): 1, ("right", "ride"): 1, ("left", "floor"): 1, ("right", "crash_r"): 2, ("left", "mid"): 2}


def waist_modes(drum_names: list[str], drum_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The angle of the waist joint for the modes 0, 1, 2, (3,) [rad], and the mode each
    hand's drum asks for, (2, M) long: left, right.

    drum_xy: (M, 2) the drums seen from above, from the waist axis, x to the robot's right
    and y to its front. Mode 0 faces the snare, mode 1 halfway to the floor tom, mode 2
    halfway to the right crash. The waist joint turns the trunk to the left for a positive
    angle (tests/test_env.py), so a drum on the right has a negative one.
    """
    to_right = {name: math.atan2(drum_xy[drum_names.index(name), 0].item(), drum_xy[drum_names.index(name), 1].item())
                for name in ("snare", "floor", "crash_r")}
    snare = to_right["snare"]
    angles = [snare, snare + 0.5 * (to_right["floor"] - snare), snare + 0.5 * (to_right["crash_r"] - snare)]
    if not angles[0] < angles[1] < angles[2]:
        raise ValueError(f"waist modes: the angles {angles} do not go from the snare to the right")
    table = torch.zeros(2, len(drum_names), dtype=torch.long, device=drum_xy.device)
    for (hand, drum), mode in WAIST_MODE.items():
        table[("left", "right").index(hand), drum_names.index(drum)] = mode
    return -torch.tensor(angles, device=drum_xy.device), table


class Waist:
    """Keeps the mode from one policy step to the next, to count its changes."""

    def __init__(self, angles: torch.Tensor, mode_of_drum: torch.Tensor, num_envs: int):
        """angles, mode_of_drum: `waist_modes`."""
        self.angles, self.mode_of_drum = angles, mode_of_drum
        # The mode of the last policy step (-1: none yet) and its angle for the waist joint.
        self.mode = torch.full((num_envs,), -1, dtype=torch.long, device=angles.device)
        self.goal = angles[0].repeat(num_envs)

    def reset(self, env_ids: torch.Tensor):
        """A new episode for the given environments: no mode yet, so the first is not a change."""
        self.mode[env_ids] = -1
        self.goal[env_ids] = self.angles[0]

    def _asked(self, drum: torch.Tensor) -> torch.Tensor:
        """The mode each hand's drum asks for; drum: (..., 2) per hand, not negative."""
        return torch.stack([self.mode_of_drum[0][drum[..., 0]], self.mode_of_drum[1][drum[..., 1]]], dim=-1)

    def compute(self, cfg: RewardCfg, score: Score, m: HitMatcher, hit: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor,
                physics_dt: float, policy_dt: float, terms: dict, stats: dict):
        """hit: (N, S, 2) `hits.compute`. joint_pos, joint_vel: (N,) [rad], [rad/s] of the waist joint."""
        num_envs = joint_pos.shape[0]
        drum, time = score.next_drum[:, 0], score.time_to_hit[:, 0]  # (N, 2) per hand
        has_hit = drum >= 0
        earliest = torch.where(has_hit, time, torch.inf).min(dim=1, keepdim=True).values
        first = has_hit & (time <= earliest + 0.5 * physics_dt)
        mode = (self._asked(drum.clamp(min=0)) * first).max(dim=1).values
        switched = (mode != self.mode) & (self.mode >= 0)
        self.mode = mode
        self.goal = self.angles[mode]
        error = (joint_pos - self.goal).abs()
        excess = ((error - cfg.waist_angle_allow) / cfg.waist_angle_scale).clamp(0.0, 1.0)
        terms["waist"] = cfg.waist * policy_dt * excess.square()
        terms["waist_motion"] = cfg.waist_motion * policy_dt * joint_vel.square()

        stats["waist_error"] = error
        stats["waist_speed"] = joint_vel.abs()
        stats["waist_switches"] = switched.float()
        in_mode = torch.nn.functional.one_hot(mode, NUM_MODES).float()
        stats["mode_steps"] = in_mode
        stats["mode_error"] = in_mode * error[:, None]
        own = self._asked(score.drum_ids.clamp(min=0)).view(num_envs, -1)  # mode of each target
        stats["mode_correct"] = torch.zeros_like(stats["mode_correct"]).scatter_add_(1, own, hit.view(num_envs, -1).float())
        stats["mode_targets"] = torch.zeros_like(stats["mode_targets"]).scatter_add_(
            1, own, (hit | m.missed_now).view(num_envs, -1).float())
