"""DC motor model with a power limit, and the target lead that keeps the PD control from
binding before the motor does.

PowerLimitedDCMotor is Isaac Lab's DCMotor (linear torque-speed curve and effort limit, for
driving and braking) with one more cut: |torque * joint speed| <= power_limit, for either sign
of torque and speed (the power through the gearhead).
"""

import math

import torch

from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import configclass


class PowerLimitedDCMotor(DCMotor):
    cfg: "PowerLimitedDCMotorCfg"

    def __init__(self, cfg: "PowerLimitedDCMotorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        if not cfg.power_limit > 0:
            raise ValueError(f"power_limit = {cfg.power_limit}: expected a positive number [W]")
        self._power_limit = cfg.power_limit

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        # DCMotor first (it also keeps the joint speed within its curve), then the power.
        clamped = super()._clip_effort(effort)
        cap = self._power_limit / self._joint_vel.abs().clamp(min=1e-6)
        return torch.clamp(clamped, min=-cap, max=cap)


@configclass
class PowerLimitedDCMotorCfg(DCMotorCfg):
    class_type: type = PowerLimitedDCMotor
    power_limit: float = math.inf  # [W]


def torque_limit(cfg: DCMotorCfg, speed: torch.Tensor) -> torch.Tensor:
    """Largest driving torque at joint speeds >= 0, as the motor model cuts it [N m]."""
    curve = (cfg.saturation_effort * (1.0 - speed / cfg.velocity_limit)).clamp(min=0.0)
    limit = torch.clamp(curve, max=cfg.effort_limit)
    power = getattr(cfg, "power_limit", math.inf)
    if math.isfinite(power):
        limit = torch.minimum(limit, power / speed.clamp(min=1e-6))
    return limit


def full_range_lead(cfg: DCMotorCfg, samples: int = 10001) -> float:
    """Smallest target lead [rad] at which K * lead - D * speed, the most the PD can ask while
    the joint moves, is not below the motor's torque limit at any speed up to
    velocity_limit_sim. Computed once, at start."""
    top = cfg.velocity_limit_sim if cfg.velocity_limit_sim is not None else cfg.velocity_limit
    speed = torch.linspace(0.0, float(top), samples, dtype=torch.float64)
    need = torque_limit(cfg, speed) + cfg.damping * speed
    return float(need.max()) / cfg.stiffness
