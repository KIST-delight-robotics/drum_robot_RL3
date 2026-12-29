"""The constants of policy_graph.py, read from a running DrumEnv. Import after the Isaac Sim app
is running (scripts/deploy/export_policy.py, dump_golden.py)."""
import torch

from drum_robot.deploy.conventions import JOINT_USD_DIR
from drum_robot.deploy.policy_graph import PolicyGraph
from drum_robot.rl.rsl_rl_env import OBS_LIMIT


def constants(de) -> dict:
    """PolicyGraph constants of DrumEnv `de` (env 0), on the CPU; USD angles, plus joint_dir."""
    ob, cfg = de.observation, de.cfg.observation
    missing = set(de.joint_names) - set(JOINT_USD_DIR)
    if missing:
        raise ValueError(f"no JOINT_USD_DIR sign for {sorted(missing)}")
    values = {
        "joint_center": ob.joint_center, "joint_half_range": ob.joint_half_range, "joint_vel_scale": cfg.joint_vel_scale,
        "drum_pos": ob.obs[0, ob.slices["drum_pos"]].reshape(-1, 3), "drum_normal": ob.obs[0, ob.slices["drum_normal"]].reshape(-1, 3),
        "max_time": cfg.max_time, "time_scale": cfg.time_scale, "obs_limit": OBS_LIMIT,
        "start_pos": de.default_joint_pos[0, de.joint_ids], "action_scale": de.action_scale, "target_lead": de.max_lead,
        "joint_low": de.joint_low, "joint_high": de.joint_high,
        "joint_dir": [float(JOINT_USD_DIR[n]) for n in de.joint_names],
    }
    return {k: torch.as_tensor(v).detach().float().cpu().clone() for k, v in values.items()}


def graph(de, actor: torch.nn.Module | None = None) -> PolicyGraph:
    """The graph of `de` with this actor; without one, only its `observation` is meaningful."""
    return PolicyGraph(actor if actor is not None else torch.nn.Identity(), constants(de)).eval()
