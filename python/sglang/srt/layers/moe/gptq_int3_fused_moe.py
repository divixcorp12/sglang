"""The GPTQ INT3 in-graph decode MoE over hot-cache slots, mirroring ``exl3.fused_moe.Exl3FusedMoE``.

Each layer runs ``exl3_moe_route_tables`` (route tables, FP16 input staging, output seeded with zero or the CPU lanes'
partials) and then ``gptq_int3_moe``, both into fixed buffers made here, so a decode step can be captured in a CUDA
graph. The slots hold the CPU kernel's six row-major planes (``cpu_experts.gptq_int3.SLAB_NAMES``).
"""

from __future__ import annotations

from typing import Mapping, Optional

import torch

from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES

GPU_MAX_TOKENS = 4
# The decode kernel reads a row's low2 four bytes at a time from each slot's slab address.
_SLAB_ALIGNMENT = 16


def gptq_int3_slab_shapes(hidden: int, inter: int) -> dict[str, tuple[tuple[int, int], torch.dtype]]:
    """Each slab's per-slot [rows, bytes or scales] shape and dtype, gate rows then up rows for w13."""
    shapes = (
        (2 * inter, hidden // 4),
        (2 * inter, hidden // 8),
        (2 * inter, hidden // 128),
        (hidden, inter // 4),
        (hidden, inter // 8),
        (hidden, inter // 128),
    )
    return {
        name: (shape, torch.float16 if name.endswith("scales") else torch.uint8)
        for name, shape in zip(SLAB_NAMES, shapes)
    }


def gptq_int3_slot_pointer_tables(
    tensors: Mapping[str, torch.Tensor], slots: int, hidden: int, inter: int
) -> tuple[torch.Tensor, ...]:
    """Six int64 [slots] tables of slot addresses, in ``SLAB_NAMES`` order; raises unless every slot's planes are
    CUDA, contiguous, 16-byte aligned and of the INT3 shapes for ``hidden`` and ``inter``."""
    tables = []
    for name, (shape, dtype) in gptq_int3_slab_shapes(hidden, inter).items():
        slab = tensors[name]
        if slab.device.type != "cuda" or slab.dtype != dtype or slab.ndim != 3 or tuple(slab.shape[1:]) != shape:
            raise ValueError(
                f"{name} must be a CUDA {dtype} [slots, {shape[0]}, {shape[1]}] slab, got {slab.dtype} "
                f"{tuple(slab.shape)} on {slab.device}"
            )
        if slab.shape[0] < slots:
            raise ValueError(f"{name} holds {slab.shape[0]} slots, fewer than {slots}")
        addresses = []
        for slot in range(slots):
            row = slab[slot]
            if not row.is_contiguous() or row.data_ptr() % _SLAB_ALIGNMENT:
                raise ValueError(f"{name}[{slot}] must be contiguous and {_SLAB_ALIGNMENT}-byte aligned")
            addresses.append(row.data_ptr())
        tables.append(torch.tensor(addresses, dtype=torch.int64, device=slab.device))
    return tuple(tables)


class GptqInt3FusedMoE:
    """Static buffers and slot pointer tables of one layer's in-graph GPTQ INT3 decode MoE."""

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        slots: int,
        hidden: int,
        inter: int,
        top_k: int,
        device,
        tokens: int = 1,
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GptqInt3FusedMoE must be built before CUDA-graph capture (in a warmup)")
        if not 1 <= tokens <= GPU_MAX_TOKENS:
            raise ValueError(f"the GPTQ INT3 in-graph MoE holds 1-{GPU_MAX_TOKENS} tokens, not {tokens}")
        self.slots = slots
        self.top_k = top_k
        self.tokens = tokens
        self.tables = gptq_int3_slot_pointer_tables(tensors, slots, hidden, inter)
        # The tables hold raw addresses: the slabs must outlive them.
        self._slabs = {name: tensors[name] for name in SLAB_NAMES}
        routes = tokens * top_k
        int64 = dict(dtype=torch.int64, device=device)
        self.x16 = torch.empty((tokens, hidden), dtype=torch.float16, device=device)
        self.out = torch.empty((tokens, hidden), dtype=torch.float32, device=device)
        self.middle = torch.empty((routes, inter), dtype=torch.float32, device=device)
        self.down = torch.empty((routes, hidden), dtype=torch.float32, device=device)
        # Zero once here; every decode launch leaves it zero again.
        self.arrivals = torch.zeros(hidden, dtype=torch.int32, device=device)
        self.expert_count = torch.zeros(slots + 1, **int64)
        self.det = torch.zeros((3, slots + 1), **int64)
        self.remap64 = torch.zeros(routes, **int64)
        self.inv_order = torch.zeros(routes, **int64)
        self.token_sorted = torch.zeros(routes, **int64)
        self.weight_sorted = torch.zeros(routes, dtype=torch.float16, device=device)

    def run(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        remap: torch.Tensor,
        keep: torch.Tensor,
        act_limit: float,
        cpu: Optional[tuple] = None,
    ) -> torch.Tensor:
        """x [M, H], 1 <= M <= tokens, any float dtype; topk_weights [M * top_k]; remap [M * top_k] slots, int32 or
        int64; keep fp32 [1]. Returns the fp32 [M, H] output, a view of this object's buffer.

        ``cpu`` = (cpu_lanes, dst_slots, cpu_out address, part stride), CPU experts only, as for ``Exl3FusedMoE.run``:
        the routes the CPU computed are left out and its flagged partial sums seed the output (exl3_route_tables.cuh).
        """
        from sglang.kernels.ops.moe.exl3_route_tables import exl3_moe_route_tables
        from sglang.kernels.ops.moe.gptq_int3_gpu import gptq_int3_moe

        m = x.shape[0]  # a host-side shape read: capture-safe
        if not 1 <= m <= self.tokens:
            raise ValueError(f"the GPTQ INT3 in-graph MoE runs 1-{self.tokens} tokens, not {m}")
        routes = m * self.top_k
        cpu_lanes, dst_slots, cpu_out, cpu_part_stride = cpu if cpu is not None else (None, None, 0, 0)
        x16, out, middle = self.x16[:m], self.out[:m], self.middle[:routes]
        remap64, inv_order = self.remap64[:routes], self.inv_order[:routes]
        token_sorted, weight_sorted = self.token_sorted[:routes], self.weight_sorted[:routes]
        exl3_moe_route_tables(
            remap.contiguous(),
            topk_weights.contiguous(),
            keep,
            x.contiguous(),
            remap64,
            x16,
            out,
            self.expert_count,
            inv_order,
            weight_sorted,
            self.det,
            cpu_lanes=cpu_lanes,
            dst_slots=dst_slots,
            cpu_out=cpu_out,
            cpu_part_stride=cpu_part_stride,
            token_sorted_out=token_sorted,
        )
        gptq_int3_moe(
            x16,
            out,
            middle,
            self.down[:routes],
            self.arrivals,
            self.expert_count,
            self.det,
            remap64,
            inv_order,
            token_sorted,
            weight_sorted,
            self.tables,
            act_limit,
        )
        return out



def gptq_int3_graph_tokens(*, routes: int, top_k: int) -> int:
    """The tokens a graph gather of ``routes`` routes holds; raises unless it is whole tokens of at most
    ``GPU_MAX_TOKENS`` (the decode kernel's limit)."""
    if routes % top_k:
        raise ValueError(f"GPTQ INT3 in-graph MoE needs graph_gather_rows ({routes}) to be a multiple of top_k ({top_k})")
    tokens = routes // top_k
    if tokens > GPU_MAX_TOKENS:
        raise ValueError(
            f"GPTQ INT3 in-graph MoE: a graph gather of {routes} routes is {tokens} tokens of top-{top_k}, over the "
            f"decode kernel's {GPU_MAX_TOKENS} tokens; lower the graph-gather batch size"
        )
    return tokens


def gptq_int3_fused_moe_for(layer, streamer) -> GptqInt3FusedMoE:
    """The layer's in-graph INT3 MoE, built on first use (a warmup forward, before capture), with
    ``exl3_fused_moe_for``'s checks of the hot cache but its DIRECT top_k floor. ``forget_graph_path_state`` drops
    it."""
    fused = getattr(layer, "_gptq_int3_fused_moe", None)
    if fused is None:
        cache = streamer.hot_cache
        rows = streamer.graph_gather_rows
        top_k = layer.top_k
        tokens = gptq_int3_graph_tokens(routes=rows, top_k=top_k)
        updater = getattr(cache, "device_residency", None)
        direct = getattr(updater, "insert_direct", False) and streamer.row_backend.leased
        # DIRECT needs no top_k slots: a live victim lane takes a slot no route reads (the residency keeps capacity
        # >= 2 x victim lanes), and every other miss is a CPU lane remapped to slot_dump, which the kernel skips.
        if direct and cache.scratch_rows:
            raise ValueError(
                f"GPTQ INT3 DIRECT needs a hot cache without scratch rows, not {cache.scratch_rows}: forced CPU "
                "routes remap to slot_dump, past the last hot slot, and a scratch row would be a slot the kernel reads"
            )
        if not direct and cache.scratch_rows < rows:
            raise ValueError(f"GPTQ INT3 in-graph MoE needs a scratch row per route ({cache.scratch_rows} < {rows})")
        if cache.reserves_prefetch_pull_row:
            raise ValueError("GPTQ INT3 in-graph MoE does not cover a prefetch-pull row (expert prefetch is off)")
        fused = GptqInt3FusedMoE(
            cache.tensors,
            cache.capacity + cache.scratch_rows,
            hidden=layer.int3_hidden,
            inter=layer.int3_inter,
            top_k=top_k,
            device=cache.device,
            tokens=tokens,
        )
        layer._gptq_int3_fused_moe = fused
    return fused
