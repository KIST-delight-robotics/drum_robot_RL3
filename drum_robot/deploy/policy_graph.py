"""The policy as the real robot runs it: one torch module, exported to ONNX by
scripts/deploy/export_policy.py. Raw joint states, actions and score window in; action and joint
target out. Does not need the simulator.

Angles in and out are robot joint angles, as drum_robot_RL2 exported them: USD angle x joint_dir
(deploy/conventions.py JOINT_USD_DIR, +1 or -1 per joint). Inside, everything is in USD angles,
as the training:
    q, qd, action = joint_dir * (joint_pos, joint_vel, action_history)
    obs = [ (q - centre) / half_range,                  observations/observation.py
            qd / joint_vel_scale,
            action,
            drum_pos, drum_normal,                        constants
            event_drum,
            min(time_to_event, max_time) / time_scale,
            event_intensity ]                             each flattened, oldest frame first
    obs = clamp(obs, -obs_limit, obs_limit)               rl/rsl_rl_env.py
    action = actor(obs)                                   the mean: no noise
    target = clamp(clamp(start + action_scale * action,   env/drum_env.py step
                         q_now - lead, q_now + lead), low, high)

    action_mean, joint_target = joint_dir * (action, target)

q_now is the newest frame of joint_pos: the joint angles now, when the action is chosen. The
constants are in USD angles.
"""
import torch
from torch import nn

INPUTS = ("joint_pos", "joint_vel", "action_history", "event_drum", "time_to_event", "event_intensity")
OUTPUTS = ("action_mean", "joint_target")
CONSTANTS = ("joint_center", "joint_half_range", "joint_vel_scale", "drum_pos", "drum_normal", "max_time",
             "time_scale", "obs_limit", "start_pos", "action_scale", "target_lead", "joint_low", "joint_high",
             "joint_dir")


def actor_from(model_state: dict) -> nn.Sequential:
    """The actor MLP of an RSL-RL ActorCritic state dict (actor.<i>.weight / bias, ELU between)."""
    slots = sorted({int(k.split(".")[1]) for k in model_state if k.startswith("actor.") and k.endswith(".weight")})
    layers = []
    for n, slot in enumerate(slots):
        weight, bias = model_state[f"actor.{slot}.weight"], model_state[f"actor.{slot}.bias"]
        linear = nn.Linear(weight.shape[1], weight.shape[0])
        linear.weight.data.copy_(weight)
        linear.bias.data.copy_(bias)
        layers.append(linear)
        if n < len(slots) - 1:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class PolicyGraph(nn.Module):
    def __init__(self, actor: nn.Module, constants: dict):
        """constants: CONSTANTS, numbers or tensors; per joint (A,), drums (M, 3)."""
        super().__init__()
        missing = set(CONSTANTS) - set(constants)
        if missing:
            raise ValueError(f"PolicyGraph: constants missing {sorted(missing)}")
        self.actor = actor
        for name in CONSTANTS:
            self.register_buffer(name, torch.as_tensor(constants[name], dtype=torch.float32).clone())

    def observation(self, joint_pos, joint_vel, action_history, event_drum, time_to_event, event_intensity) -> torch.Tensor:
        """joint_pos, joint_vel, action_history (B, H, A) [rad, rad/s, -] in robot angles, the action
        of each frame's step; event_drum (B, W, 2, M) one-hot, all 0 for a rest or no event;
        time_to_event (B, W, 2) [s]; event_intensity (B, W, 2). Returns the observation (B, size),
        clamped, as the training built it."""
        b = joint_pos.shape[0]
        joint_pos, joint_vel, action_history = joint_pos * self.joint_dir, joint_vel * self.joint_dir, action_history * self.joint_dir
        parts = [((joint_pos - self.joint_center) / self.joint_half_range).reshape(b, -1),
                 (joint_vel / self.joint_vel_scale).reshape(b, -1),
                 action_history.reshape(b, -1),
                 self.drum_pos.reshape(1, -1).expand(b, -1),
                 self.drum_normal.reshape(1, -1).expand(b, -1),
                 event_drum.reshape(b, -1),
                 (torch.minimum(time_to_event, self.max_time) / self.time_scale).reshape(b, -1),
                 event_intensity.reshape(b, -1)]
        obs = torch.cat(parts, dim=1)
        return torch.maximum(torch.minimum(obs, self.obs_limit), -self.obs_limit)

    def forward(self, joint_pos, joint_vel, action_history, event_drum, time_to_event, event_intensity):
        obs = self.observation(joint_pos, joint_vel, action_history, event_drum, time_to_event, event_intensity)
        chosen = self.actor(obs)
        now = joint_pos[:, -1] * self.joint_dir
        asked = self.start_pos + self.action_scale * chosen
        target = torch.maximum(torch.minimum(asked, now + self.target_lead), now - self.target_lead)
        target = torch.maximum(torch.minimum(target, self.joint_high), self.joint_low)
        return chosen * self.joint_dir, target * self.joint_dir
