"""background: small costs paid every policy step, whatever is played. Each term has its own settings.

    energy.py       energy        mechanical work of the joints
    action_rate.py  action_rate   change of the action
    joint_limit.py  joint_limit   joints near the end of their range (stronger for a resting arm)
    arm_comfort.py  arm_comfort   shoulder joints outside a comfortable range, faint

From the command line: --reward background.energy.weight=-0.005
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .action_rate import ActionRate, ActionRateCfg
from .arm_comfort import ArmComfort, ArmComfortCfg
from .energy import Energy, EnergyCfg
from .joint_limit import JointLimit, JointLimitCfg
from . import action_rate, arm_comfort, energy, joint_limit

TERMS = energy.TERMS + action_rate.TERMS + joint_limit.TERMS + arm_comfort.TERMS
STATS = {**energy.STATS, **action_rate.STATS, **joint_limit.STATS, **arm_comfort.STATS}


@dataclass
class BackgroundCfg:
    energy: EnergyCfg = field(default_factory=EnergyCfg)
    action_rate: ActionRateCfg = field(default_factory=ActionRateCfg)
    joint_limit: JointLimitCfg = field(default_factory=JointLimitCfg)
    arm_comfort: ArmComfortCfg = field(default_factory=ArmComfortCfg)


class Background:
    def __init__(self, cfg: BackgroundCfg, hand_joints: torch.Tensor, joint_names: list[str] | None = None,
                 joint_limits: torch.Tensor | None = None):
        """hand_joints: (2, A) bool, the joints of the left and the right arm; the others (waist) follow the
        less resting arm. joint_names, joint_limits: (A, 2) [rad], for arm_comfort (None: no arm_comfort)."""
        self.cfg, self.hand_joints = cfg, hand_joints
        self.energy = Energy(cfg.energy)
        self.action_rate = ActionRate(cfg.action_rate, hand_joints)
        self.joint_limit = JointLimit(cfg.joint_limit)
        self.arm_comfort = ArmComfort(cfg.arm_comfort, joint_names, joint_limits, hand_joints)

    def compute(self, w_idle: torch.Tensor, segments: dict, joint_pos: torch.Tensor, actions: torch.Tensor,
                last_actions: torch.Tensor, work: torch.Tensor, limited: torch.Tensor, policy_dt: float,
                terms: dict, stats: dict, time_to_hit: torch.Tensor | None = None):
        """w_idle: (N, 2) effective idle weight per hand (Schedule.segments["idle_effective"]).
        time_to_hit: (N, 2) [s] to each hand's next hit, for arm_comfort's early factor."""
        hands = self.hand_joints.float()
        idle = w_idle @ hands + w_idle.amin(dim=1, keepdim=True) * (hands.sum(dim=0) == 0)  # (N, A)
        self.energy.compute(work, limited, segments, self.hand_joints, policy_dt, terms, stats)
        self.action_rate.compute(actions, last_actions, terms)
        self.joint_limit.compute(joint_pos, idle, policy_dt, terms, stats)
        self.arm_comfort.compute(joint_pos, policy_dt, terms, stats, segments.get("approach"), time_to_hit)


__all__ = ["TERMS", "STATS", "Background", "BackgroundCfg", "EnergyCfg", "ActionRateCfg", "JointLimitCfg", "ArmComfortCfg"]
