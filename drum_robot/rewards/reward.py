"""Reward of one policy step: the terms, each in its own module.

    total = task + shaping_scale * shaping

  task      what the robot is to do, kept to the end of the training
            playing: hit (with its timing and speed), wrong, missed
            effort:  energy, action_rate, waist_motion
            safety:  joint_limit, resting, stick_collision, bad_contact
  shaping   help to learn it, taken away later by `shaping_scale` (1 at first, 0 at the end)
            proximity, waist, stroke_quality, idle_pose
  Not built: self_collision (task); backswing (shaping).

    hits        hit, wrong, missed       what the hit matcher found
    stroke      stroke_quality           correct hits the wrist took part in
    proximity   proximity                each hand ready over the drum of its next open hit, then over its centre
    waist       waist, waist_motion      the waist joint at the angle of its mode, and quiet
    posture     joint_limit, resting, action_rate
    energy      energy                   mechanical work of the joints
    contact     stick_collision, bad_contact
    idle        idle_pose                a hand with nothing left over its half of the snare
    swing       -                        how each stroke was made, for the evaluation

Call `compute` once per policy step, after the physics steps and `Score.future`, and before
any reset: it reads the score, the next hits `future` chose and the state of the matcher,
which a reset replaces. Call `reset` for the environments that start a new episode.

`terms` holds the parts of the reward, weighted, without the shaping scale; `stats` what is counted for
the evaluation; both per environment and for the last policy step only. The weights and
what each term asks for are in RewardCfg.
"""

import torch

from drum_robot.rewards import contact, energy, hits, idle, swing, posture, proximity, stroke, waist
from drum_robot.rewards.reward_cfg import RewardCfg
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks.score.score import Score

MODULES = [hits, stroke, proximity, waist, posture, energy, contact, idle, swing]
# The terms, in the order they are reported.
TERMS = ["hit", "stroke_quality", "wrong", "missed", "proximity", "waist", "waist_motion", "joint_limit", "resting", "action_rate", "energy",
         "stick_collision", "bad_contact", "idle_pose"]
TASK = ["hit", "wrong", "missed", "energy", "action_rate", "waist_motion", "joint_limit", "resting", "stick_collision", "bad_contact"]
SHAPING = ["proximity", "waist", "stroke_quality", "idle_pose"]
assert sorted(TERMS) == sorted(name for module in MODULES for name in module.TERMS) == sorted(TASK + SHAPING)


class Reward:
    def __init__(self, cfg: RewardCfg, score: Score, matcher: HitMatcher, drum_pos: torch.Tensor,
                 drum_normal: torch.Tensor, drum_radius: torch.Tensor, waist_angles: torch.Tensor, waist_mode: torch.Tensor,
                 hand_joints: torch.Tensor, snare: int, waist_pos: torch.Tensor, physics_dt: float, policy_dt: float,
                 waist_reach: torch.Tensor | None = None, cymbal_side: torch.Tensor | None = None,
                 drum_names: list[str] | None = None):
        """drum_pos: (N, M, 3) centre of every playing surface in the world frame.
        drum_normal: (M, 3). drum_radius: (M,) radius of the playing surface [m].
        waist_angles, waist_mode, waist_reach: `waist.waist_modes` (waist_reach None: every
        mode serves every hand and drum). hand_joints: (2, A) bool, which joints
        of the action belong to the left and to the right arm. snare: index of the snare
        among the drums. waist_pos: (N, 3) the waist joint in the world frame. cymbal_side:
        (M, 3) for a cymbal the unit vector in its plane from its axis to the edge it is struck
        at, 0 for a pad (None: all pads). drum_names: of the drums, in their order; needed for
        the right hand's outer idle zone (None: none)."""
        self.cfg, self.score, self.matcher = cfg, score, matcher
        self.drum_pos, self.drum_normal, self.drum_radius = drum_pos, drum_normal, drum_radius
        self.cymbal_side = torch.zeros_like(drum_normal) if cymbal_side is None else cymbal_side
        self.physics_dt, self.policy_dt, self.hand_joints = physics_dt, policy_dt, hand_joints
        num_joints = hand_joints.shape[1]
        self.snare, self.snare_radius = snare, drum_radius[snare].item()
        self.idle_centres = idle.idle_centres(cfg, drum_pos[:, snare], self.snare_radius, waist_pos)  # (N, 2, 3)
        self.idle_outer = None
        if drum_names is not None and "floor" in drum_names:
            floor = drum_names.index("floor")
            when = torch.tensor([name in idle.OUTER_DRUMS for name in drum_names] + [False], device=drum_pos.device)
            self.idle_outer = (idle.outer_centre(cfg, drum_pos[:, floor], drum_radius[floor].item(), drum_pos[:, snare]),
                               drum_normal[floor], drum_radius[floor].item(), when)
        num_envs, device = drum_pos.shape[0], drum_pos.device
        self.waist = waist.Waist(waist_angles, waist_mode, num_envs, waist_reach)
        self.swing = swing.Swing(num_envs, device)
        self.total = torch.zeros(num_envs, device=device)
        self.task = torch.zeros(num_envs, device=device)  # sum of the TASK terms
        self.shaping = torch.zeros(num_envs, device=device)  # sum of the SHAPING terms, before the scale
        self.shaping_scale = 1.0  # set from outside (RslRlEnv.set_shaping_decay)
        self.terms = {name: torch.zeros(num_envs, device=device) for name in TERMS}
        # What each module counts: per environment, or per environment and drum, joint of the action or waist mode.
        shape = {"env": (num_envs,), "drum": (num_envs, drum_pos.shape[1]), "joint": (num_envs, num_joints), "mode": (num_envs, waist.NUM_MODES)}
        self.stats = {name: torch.zeros(shape[kind], device=device) for module in MODULES for name, kind in module.STATS.items()}

    def reset(self, env_ids: torch.Tensor):
        """A new episode for the given environments."""
        self.waist.reset(env_ids)
        self.swing.reset(env_ids)

    def compute(self, tip_pos: torch.Tensor, waist_joint_pos: torch.Tensor, waist_joint_vel: torch.Tensor,
                joint_pos: torch.Tensor, resting: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor,
                work: torch.Tensor, torque_limited: torch.Tensor, stick_near: torch.Tensor, bad_contact: torch.Tensor,
                tip_vel: torch.Tensor, wrist_pos: torch.Tensor) -> torch.Tensor:
        """Reward of the policy step that just ended, (N,).

        tip_pos: (N, 2, 3) tip centres in the world frame, now. waist_joint_pos,
        waist_joint_vel: (N,) [rad], [rad/s] of the waist joint, now. joint_pos: (N, A) the
        joints of the action, -1 at the lower limit and +1 at the upper one. resting:
        (D, N, 2) bool, whether each stick rested on the drums at each physics step of the
        policy step. actions, last_actions: (N, A) the action of this policy step and of
        the one before. work, torque_limited: (N, A) `JointWork` of the policy step.
        stick_near: (N, 3), bad_contact: (D, N, 2), as in `contact.compute`. tip_vel,
        wrist_pos: (N, 2, 3) velocity of the tips and position of the wrist joints, now.
        """
        cfg, score, m, terms, stats = self.cfg, self.score, self.matcher, self.terms, self.stats
        hit, target_speed, q_speed = hits.compute(cfg, score, m, self.physics_dt, terms, stats)
        stroke.compute(cfg, m, hit, target_speed, q_speed, terms, stats)
        proximity.compute(cfg, score, tip_pos, self.drum_pos, self.drum_normal, self.drum_radius, self.policy_dt, terms, stats,
                          self.cymbal_side)
        self.waist.compute(cfg, score, m, hit, waist_joint_pos, waist_joint_vel, self.physics_dt, self.policy_dt, terms, stats)
        posture.compute(cfg, joint_pos, resting, actions, last_actions, self.physics_dt, self.policy_dt, terms, stats)
        energy.compute(cfg, score, work, torque_limited, self.hand_joints, self.policy_dt, terms, stats)
        contact.compute(cfg, stick_near, bad_contact, self.physics_dt, terms, stats)
        self.swing.compute(score, hit, tip_pos, tip_vel, wrist_pos, self.drum_pos, self.drum_normal, stats)
        idle.compute(cfg, score, tip_pos, self.idle_centres, self.drum_normal[self.snare], self.snare_radius, self.policy_dt, terms, stats,
                     self.idle_outer)
        self.task.zero_()
        self.shaping.zero_()
        for name in TASK:
            self.task += terms[name]
        for name in SHAPING:
            self.shaping += terms[name]
        torch.add(self.task, self.shaping, alpha=self.shaping_scale, out=self.total)
        return self.total
