"""The last values of a quantity, one per policy step."""

import torch


class History:
    def __init__(self, num_envs: int, length: int, size: int, device):
        """Keeps `length` values of `size` numbers for every environment."""
        self.buffer = torch.zeros(num_envs, length, size, device=device)  # (N, H, size), oldest first
        self._spare = torch.zeros_like(self.buffer)  # written by push, then swapped: no allocation

    def push(self, value: torch.Tensor):
        """Add the newest value (N, size) and drop the oldest."""
        self._spare[:, :-1] = self.buffer[:, 1:]
        self._spare[:, -1] = value
        self.buffer, self._spare = self._spare, self.buffer

    def fill(self, env_ids: torch.Tensor, value: torch.Tensor):
        """Set every entry of the given environments to value (len(env_ids), size)."""
        self.buffer[env_ids] = value[:, None, :]

    def flat(self) -> torch.Tensor:
        """(N, H * size): oldest value first, newest last."""
        return self.buffer.reshape(self.buffer.shape[0], -1)
