"""The DFly draft's routed experts from an EXL3 conversion, run by the DSpark draft's
in-graph MoE (``DraftResidentMoe``)."""

from types import SimpleNamespace
from typing import Collection, Mapping, Optional

import torch

from sglang.srt.layers.moe.cpu_experts.draft import DraftCpuExpertsRegistry
from sglang.srt.layers.moe.cpu_experts.draft_resident import load_resident_set
from sglang.srt.layers.quantization.exl3.draft_moe import DraftResidentMoe
from sglang.srt.speculative.dfly_components.dfly_config import DFlySpec
from sglang.srt.speculative.dfly_components.dfly_expert_dir import (
    DFlyExpertDirSpec,
    expert_tensor_name,
    read_expert_dir_spec,
    read_expert_layer,
)


class DFlyExl3Experts:
    """One draft layer's routed experts: all on the GPU, or a resident set there and
    the others on the CPU through the DSpark draft's channel."""

    def __init__(
        self,
        *,
        slabs: Mapping[str, torch.Tensor],
        top_k: int,
        swiglu_limit: float,
        device: torch.device,
        layer_id: int = 0,
        resident_ids: Optional[Collection[int]] = None,
        cpu_experts: Optional[DraftCpuExpertsRegistry] = None,
    ):
        """``slabs``: the six ``EXL3_STREAMED_NAMES`` tensors, [expert, part, ...].
        Without ``resident_ids`` every expert is resident, and slabs already on
        ``device`` are used in place. With them, ``cpu_experts`` serves the others
        from ``slabs``, which stay on the host."""
        num_experts = len(slabs["w13_trellis"])
        self.moe = DraftResidentMoe(
            SimpleNamespace(top_k=top_k, **slabs),
            range(num_experts) if resident_ids is None else sorted(resident_ids),
            num_experts,
            device,
        )
        self.top_k = top_k
        self.swiglu_limit = swiglu_limit
        self._cpu_experts = None
        if resident_ids is not None:
            assert cpu_experts is not None, "nothing serves the non-resident experts"
            on_cpu = torch.ones(num_experts, dtype=torch.bool)
            on_cpu[self.moe.ids] = False
            self._cpu_key = cpu_experts.register(
                slabs, on_cpu, swiglu_limit, layer_id=layer_id, format_key="exl3"
            )
            self._cpu_experts = cpu_experts

    def prepare(self) -> None:
        """Host work ``apply`` needs once every layer is loaded and before a graph
        capture: the fused MoE's buffers and the CPU experts' engine. Idempotent."""
        self.moe.prepare()
        if self._cpu_experts is not None:
            self._cpu_experts.prepare()

    def apply(
        self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        self.prepare()
        cpu = None if self._cpu_experts is None else self._cpu_experts.runtime()
        out = torch.empty_like(x)
        # A fused call holds ``tokens`` rows and returns a buffer the next one reuses.
        for start in range(0, len(x), self.moe.tokens):
            rows = slice(start, start + self.moe.tokens)
            call = x[rows], expert_ids[rows], weights[rows]
            # The CPU computes its share while the GPU runs its own.
            if cpu is not None:
                cpu.post(self._cpu_key, *call)
            part = self.moe.run(*call, self.swiglu_limit)
            if cpu is not None:
                cpu.finish(self._cpu_key, part)
            out[rows] = part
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


def check_resident_set(path: str, spec: DFlySpec) -> None:
    """Refuse a resident-set file that does not give every draft layer GPU experts."""
    layers = load_resident_set(path)
    if sorted(layers) != list(range(spec.num_layers)):
        raise ValueError(
            f"DFLY draft resident set {path} lists layers {sorted(layers)}, "
            f"the drafter has {spec.num_layers}"
        )
    for layer, resident_ids in sorted(layers.items()):
        outside = sorted(e for e in resident_ids if e >= spec.num_experts)
        if outside or not resident_ids:
            raise ValueError(
                f"DFLY draft resident set {path}: layer {layer} must keep at least one "
                f"of its {spec.num_experts} experts, got {outside or 'none'}"
            )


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

