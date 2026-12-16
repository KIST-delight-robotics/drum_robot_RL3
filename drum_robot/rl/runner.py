"""RSL-RL's runner for several processes that train together, more than one of them on a GPU.

RSL-RL (3.1.2) trains with several processes by averaging their gradients, and lets them
talk through NCCL, which refuses two processes on one GPU. Here they talk through gloo:
the tensors go through the CPU, which for the gradients of this policy (a few MB, twenty
times per iteration) costs little. Everything else is RSL-RL's.

The processes are told what they are by WORLD_SIZE, RANK, MASTER_ADDR and MASTER_PORT
(launcher.py). Without WORLD_SIZE this is RSL-RL's runner unchanged.
"""

import os

import torch
from rsl_rl.runners import OnPolicyRunner


class Runner(OnPolicyRunner):
    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None) -> dict:
        """RSL-RL's load, which also reads a checkpoint whose noise was learned as the std
        while the policy learns its log (ppo_cfg.py): the std becomes its log, and the
        optimizer starts afresh, its state belonging to the std."""
        loaded = torch.load(path, weights_only=False, map_location=map_location)
        state = loaded["model_state_dict"]
        if "std" in state and hasattr(self.alg.policy, "log_std"):
            state["log_std"] = torch.log(state.pop("std").clamp(min=1e-6))
            load_optimizer = False
            self.alg.policy.load_state_dict(state)
            self.current_learning_iteration = loaded["iter"]
            print(f"[runner] {path}: noise std turned into its log; the optimizer starts afresh", flush=True)
            return loaded["infos"]
        return super().load(path, load_optimizer=load_optimizer, map_location=map_location)

    def _configure_multi_gpu(self) -> None:
        # What RSL-RL's method sets, without its rule of one process per GPU.
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1
        self.gpu_local_rank = 0
        self.gpu_global_rank = int(os.getenv("RANK", "0")) if self.is_distributed else 0
        self.multi_gpu_cfg = None
        if self.is_distributed:
            self.multi_gpu_cfg = {"global_rank": self.gpu_global_rank, "local_rank": 0, "world_size": self.gpu_world_size}
            torch.distributed.init_process_group(backend="gloo", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
