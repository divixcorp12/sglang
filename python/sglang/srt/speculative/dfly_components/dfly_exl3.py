"""The DFly draft's routed experts from an EXL3 conversion, run by the DSpark draft's
in-graph MoE (``DraftResidentMoe``)."""

from types import SimpleNamespace
from typing import Mapping

import torch

from sglang.srt.layers.quantization.exl3.draft_moe import DraftResidentMoe


class DFlyExl3Experts:
    """One draft layer's routed experts, all on the GPU."""

    def __init__(
        self,
        *,
        slabs: Mapping[str, torch.Tensor],
        top_k: int,
        swiglu_limit: float,
        device: torch.device,
    ):
        """``slabs``: the six ``EXL3_STREAMED_NAMES`` tensors, [expert, part, ...].
        Slabs already on ``device`` are used in place."""
        num_experts = len(slabs["w13_trellis"])
        self.moe = DraftResidentMoe(
            SimpleNamespace(top_k=top_k, **slabs),
            range(num_experts),
            num_experts,
            device,
        )
        self.top_k = top_k
        self.swiglu_limit = swiglu_limit

    def apply(
        self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        # Host work on the first call only, which is a warm-up when a graph is captured.
        self.moe.prepare()
        out = torch.empty_like(x)
        # A fused call holds ``tokens`` rows and returns a buffer the next one reuses.
        for start in range(0, len(x), self.moe.tokens):
            rows = slice(start, start + self.moe.tokens)
            out[rows] = self.moe.run(
                x[rows], expert_ids[rows], weights[rows], self.swiglu_limit
            )
        return out

    def can_capture(self, x: torch.Tensor, *, num_selected: int) -> bool:
        return x.is_cuda and num_selected == self.top_k
