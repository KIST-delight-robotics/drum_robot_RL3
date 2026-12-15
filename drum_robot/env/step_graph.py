"""A part of the environment step recorded once as a CUDA graph and replayed after that.

The part is a few hundred small GPU operations, and what they cost is mostly Python
starting each of them; a replay starts them all at once.

What the recorded function has to keep to, since a replay runs its GPU operations again
and none of its Python:
  - it reads its input from tensors that stay where they are, and keeps its state in such
    tensors (copy_, +=, x[...] = ...; never `self.x = new tensor`);
  - it reads nothing back from the GPU (.item(), nonzero, `if tensor:`) and changes no
    Python number;
  - what it returns is written to the same tensors at every replay.

The first call runs the function as it is, the second records it and checks the first two
points on `state`: a tensor that moved or a number that changed during the recording stops
the run with the names. The recording runs nothing; the replay right after it is that step.
"""

from typing import Any, Callable

import torch


def _snapshot(state: dict[str, Any]) -> dict[str, tuple]:
    """Where every tensor of the given objects and dicts is, and the value of their numbers."""
    found = {}
    for name, holder in state.items():
        for key, value in (holder if isinstance(holder, dict) else vars(holder)).items():
            if torch.is_tensor(value):
                found[f"{name}.{key}"] = (id(value), value.data_ptr())
            elif isinstance(value, (bool, int, float)):
                found[f"{name}.{key}"] = (value,)
    return found


class StepGraph:
    def __init__(self, function: Callable[[], Any], state: dict[str, Any], device: torch.device, enabled: bool):
        """state: name -> object or dict whose tensors and numbers the function must leave in place."""
        self.function, self.state, self.device = function, state, device
        self.enabled = enabled and device.type == "cuda"
        self.calls = 0
        self.graph = None
        self.result = None

    def __call__(self):
        if not self.enabled:
            return self.function()
        self.calls += 1
        if self.calls == 1:
            return self.function()
        if self.graph is None:
            before = _snapshot(self.state)
            with torch.cuda.device(self.device):
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.result = self.function()
            after = _snapshot(self.state)
            changed = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
            if changed:
                raise RuntimeError(f"CUDA graph of {self.function}: changed while it was recorded, so a replay would not "
                                   f"keep them up (write tensors in place, keep numbers out of the step): {changed}")
        self.graph.replay()
        return self.result
