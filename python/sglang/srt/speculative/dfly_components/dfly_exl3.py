"""The DFly draft's routed experts from an EXL3 conversion, run by the DSpark draft's
in-graph MoE (``DraftResidentMoe``)."""

from types import SimpleNamespace
from typing import Mapping

import torch

from sglang.srt.layers.quantization.exl3.draft_moe import DraftResidentMoe
from sglang.srt.speculative.dfly_components.dfly_config import DFlySpec
from sglang.srt.speculative.dfly_components.dfly_expert_dir import (
    DFlyExpertDirSpec,
    expert_tensor_name,
    read_expert_dir_spec,
    read_expert_layer,
)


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


def check_expert_dir(path: str, spec: DFlySpec) -> DFlyExpertDirSpec:
    """Refuse a converted directory that holds another drafter's experts."""
    converted = read_expert_dir_spec(path)
    for field in ("num_layers", "num_experts"):
        have, want = getattr(converted, field), getattr(spec, field)
        if have != want:
            raise ValueError(
                f"DFLY expert directory {path} has {field} {have}, the drafter {want}"
            )
    return converted


def load_expert_slabs(
    path: str, spec: DFlySpec, layer: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """One layer's experts as the six ``EXL3_STREAMED_NAMES`` slabs on ``device``."""
    bits = check_expert_dir(path, spec).bits
    hidden, inter = spec.hidden_size, spec.moe_intermediate_size
    tensors = read_expert_layer(path, layer)
    slabs = {}
    for prefix, projections, rows, columns in (
        ("w13", ("w1", "w3"), hidden, inter),
        ("w2", ("w2",), inter, hidden),
    ):
        for kind, shape, dtype in (
            ("suh", (rows,), torch.float16),
            ("svh", (columns,), torch.float16),
            ("trellis", (rows // 16, columns // 16, 16 * bits), torch.int16),
        ):
            slab = torch.empty(
                (spec.num_experts, len(projections), *shape), dtype=dtype, device=device
            )
            for expert in range(spec.num_experts):
                for part, projection in enumerate(projections):
                    name = expert_tensor_name(layer, expert, projection, kind)
                    tensor = tensors[name]
                    if (tuple(tensor.shape), tensor.dtype) != (shape, dtype):
                        raise ValueError(
                            f"DFLY expert tensor {name} in {path} is {tensor.dtype}"
                            f"{list(tensor.shape)}, expected {dtype}{list(shape)}"
                        )
                    slab[expert, part].copy_(tensor)
            slabs[f"{prefix}_{kind}"] = slab
    return slabs

