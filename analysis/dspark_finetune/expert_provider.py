"""The routed experts of an open dense cache on the drafter's device, kept within a byte budget."""

from collections import OrderedDict

import torch
from dense_cache import DenseCache

_PROJECTIONS = ("gate_proj", "down_proj", "up_proj")


class CachedExperts:
    """Read an expert on first use and keep the most recently used ones; never write what it returns."""

    def __init__(self, *, cache: DenseCache, device: torch.device, budget_bytes: int):
        model = cache.model
        # Three fp16 matrices of the same size, so every expert takes the same bytes.
        expert_bytes = len(_PROJECTIONS) * model.moe_intermediate_size * model.hidden_size * torch.float16.itemsize
        if budget_bytes < expert_bytes:
            raise ValueError(f"expert budget of {budget_bytes} bytes is below one expert ({expert_bytes} bytes)")
        self._cache = cache
        self._device = device
        self._capacity = budget_bytes // expert_bytes
        self._kept = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def kept_bytes(self) -> int:
        return sum(matrix.nbytes for matrices in self._kept.values() for matrix in matrices)

    def get(self, *, stage: int, expert: int) -> tuple:
        """(gate, down, up), each fp16 [in, out]."""
        key = (stage, expert)
        if key in self._kept:
            self.hits += 1
            self._kept.move_to_end(key)
            return self._kept[key]
        self.misses += 1
        # Evict before reading, so the device never holds one expert over the budget.
        while len(self._kept) >= self._capacity:
            self._kept.popitem(last=False)
        prefix = f"stages.{stage}.mlp.experts.{expert}."
        matrices = tuple(self._cache.tensor(prefix + proj).to(self._device) for proj in _PROJECTIONS)
        self._kept[key] = matrices
        return matrices
