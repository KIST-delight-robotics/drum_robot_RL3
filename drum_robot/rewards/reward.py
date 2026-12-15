"""Reward of one policy step: the sum of the terms, each in its own module.

    hits        hit, wrong, missed       what the hit matcher found
    stroke      stroke_quality           correct hits whose speed the wrist made
    proximity   proximity                each hand ready over the drum of its next open hit
    waist       waist, waist_motion      the waist joint at the angle of its mode, and quiet
    posture     joint_limit, resting, action_rate

Call `compute` once per policy step, after the physics steps and `Score.future`, and before
any reset: it reads the score, the next hits `future` chose and the state of the matcher,
which a reset replaces. Call `reset` for the environments that start a new episode.

`terms` holds the parts of the reward, already weighted, and `stats` what is counted for
the evaluation; both per environment and for the last policy step only. The weights and
what each term asks for are in RewardCfg.
"""

import torch

from drum_robot.rewards import hits, posture, proximity, stroke, waist
from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score import Score

MODULES = [hits, stroke, proximity, waist, posture]
# The terms, in the order they are reported.
TERMS = ["hit", "stroke_quality", "wrong", "missed", "proximity", "waist", "waist_motion", "joint_limit", "resting", "action_rate"]
assert sorted(TERMS) == sorted(name for module in MODULES for name in module.TERMS)


class Reward:
    def __init__(self, cfg: RewardCfg, score: Score, matcher: HitMatcher, drum_pos: torch.Tensor,
                 drum_normal: torch.Tensor, drum_radius: torch.Tensor, waist_angles: torch.Tensor, waist_mode: torch.Tensor,
                 num_joints: int, physics_dt: float, policy_dt: float):
        """drum_pos: (N, M, 3) centre of every playing surface in the world frame.
        drum_normal: (M, 3). drum_radius: (M,) radius of the playing surface [m].
        waist_angles, waist_mode: `waist.waist_modes`. num_joints: joints of the action."""
        self.cfg, self.score, self.matcher = cfg, score, matcher
        self.drum_pos, self.drum_normal, self.drum_radius = drum_pos, drum_normal, drum_radius
        self.physics_dt, self.policy_dt = physics_dt, policy_dt
        num_envs, device = drum_pos.shape[0], drum_pos.device
        self.waist = waist.Waist(waist_angles, waist_mode, num_envs)
        self.total = torch.zeros(num_envs, device=device)
        self.terms = {name: torch.zeros(num_envs, device=device) for name in TERMS}
        # What each module counts: per environment, or per environment and drum, joint of the action or waist mode.
        shape = {"env": (num_envs,), "drum": (num_envs, drum_pos.shape[1]), "joint": (num_envs, num_joints), "mode": (num_envs, waist.NUM_MODES)}
        self.stats = {name: torch.zeros(shape[kind], device=device) for module in MODULES for name, kind in module.STATS.items()}

    def reset(self, env_ids: torch.Tensor):
        """A new episode for the given environments."""
        self.waist.reset(env_ids)

    def compute(self, tip_pos: torch.Tensor, waist_joint_pos: torch.Tensor, waist_joint_vel: torch.Tensor,
                joint_pos: torch.Tensor, resting: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor) -> torch.Tensor:
        """Reward of the policy step that just ended, (N,).

        tip_pos: (N, 2, 3) tip centres in the world frame, now. waist_joint_pos,
        waist_joint_vel: (N,) [rad], [rad/s] of the waist joint, now. joint_pos: (N, A) the
        joints of the action, -1 at the lower limit and +1 at the upper one. resting:
        (D, N, 2) bool, whether each stick rested on the drums at each physics step of the
        policy step. actions, last_actions: (N, A) the action of this policy step and of
        the one before.
        """
        cfg, score, m, terms, stats = self.cfg, self.score, self.matcher, self.terms, self.stats
        hit, target_speed, q_speed = hits.compute(cfg, score, m, self.physics_dt, terms, stats)
        stroke.compute(cfg, m, hit, target_speed, q_speed, terms, stats)
        proximity.compute(cfg, score, tip_pos, self.drum_pos, self.drum_normal, self.drum_radius, self.policy_dt, terms, stats)
        self.waist.compute(cfg, score, m, hit, waist_joint_pos, waist_joint_vel, self.physics_dt, self.policy_dt, terms, stats)
        posture.compute(cfg, joint_pos, resting, actions, last_actions, self.physics_dt, self.policy_dt, terms, stats)
        self.total.zero_()
        for value in terms.values():
            self.total += value
        return self.total
