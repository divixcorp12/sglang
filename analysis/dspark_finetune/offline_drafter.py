"""The DSPARK drafter as one torch module, built from a dense cache.

Its tensors are fp32 under their cache names and keep the cache's layouts (DenseCache.layout).
"""

import torch
from dense_cache import SHARED_FILE, DenseCache, expected_tensors, expert_file
from torch import nn


class OfflineDrafter(nn.Module):
    def __init__(self, *, cache: DenseCache, experts, device: torch.device):
        super().__init__()
        self.model = cache.model
        # The routed experts' provider: read-only, never a parameter or a buffer.
        self.experts = experts
        self._trainable_names = []
        self._fixed_names = []

        routed_files = {expert_file(stage) for stage in range(cache.model.num_stages)}
        for name, spec in expected_tensors(cache.model).items():
            if spec.file in routed_files:
                continue
            # A copy even from fp32: the cache tensor is a view of its file.
            value = cache.tensor(name).to(device=device, dtype=torch.float32, copy=True)
            owner, leaf = self._owner(name)
            # The router's correction bias only picks experts, so no gradient exists for it.
            if spec.file == SHARED_FILE or name.endswith(".e_score_correction_bias"):
                owner.register_buffer(name=leaf, tensor=value)
                self._fixed_names.append(name)
            else:
                owner.register_parameter(name=leaf, param=nn.Parameter(value))
                self._trainable_names.append(name)

    def _owner(self, name: str) -> tuple[nn.Module, str]:
        """The submodule that holds a dotted cache name, made on demand, and the name's last part."""
        *path, leaf = name.split(".")
        module = self
        for part in path:
            if part not in module._modules:
                module.add_module(name=part, module=nn.Module())
            module = module._modules[part]
        return module, leaf

    def trainable_tensors(self) -> dict[str, nn.Parameter]:
        return {name: self.get_parameter(name) for name in self._trainable_names}

    def fixed_tensors(self) -> dict[str, torch.Tensor]:
        """The drafter's non-routed tensors that training leaves alone, the target's two included."""
        return {name: self.get_buffer(name) for name in self._fixed_names}
