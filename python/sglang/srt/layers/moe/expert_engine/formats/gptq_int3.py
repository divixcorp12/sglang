"""The GPTQ INT3 routed-expert format (MiMo-V2.6 REAP288 W3); generic GPTQ is deliberately not auto-selected."""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Optional, Sequence

import torch

from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES, ExportedExperts, GptqInt3CpuTrait
from sglang.srt.layers.moe.expert_engine.config import TiersConfig, stream_config
from sglang.srt.layers.moe.expert_engine.formats.exl3 import Exl3ExpertFormat, exl3_mirror_config
from sglang.srt.layers.moe.expert_format import ExpertTensorSpec
from sglang.srt.layers.moe.gptq_int3_fused_moe import (
    GPU_MAX_TOKENS,
    gptq_int3_fused_moe_for,
    gptq_int3_graph_tokens,
    gptq_int3_slab_shapes,
)
from sglang.srt.layers.moe.gptq_int3_row_image import (
    GPTQ_INT3_ROW_IMAGES,
    export_experts,
    gptq_int3_row_image_layout,
    open_gptq_int3_row_images,
)

if TYPE_CHECKING:
    from sglang.srt.layers.moe.exl3_row_image import RowImageSet
    from sglang.srt.layers.moe.expert_row_source import ExpertRowSource

# "auto" is the knob's default; "row_images" names the one source this format has.
_ROW_SOURCE_KINDS = ("auto", "row_images")


class GptqInt3ExpertFormat:
    """``ExpertFormat`` for one layer of MiMo's GPTQ INT3 routed experts.

    Spec-only, like EXL3's: the six slabs are the CPU INT3 kernel's row-major planes (``SLAB_NAMES``), and every host
    row comes from the offline row images (``scripts/mimo/build_int3_row_images.py``) on the mirror roots, through
    ``RowImageRowSource`` when eager and through the native reader's tables (``engine_tables``) in the graph. Built
    from the dims the quant method records on the layer (``int3_*``, see ``GptqInt3MoEMethod.create_weights``).
    """

    key = "gptq_int3"
    transport_build = "gptq_int3"
    engine_served = True
    supports_cpu_experts = True
    supports_graph_gather = False
    supports_host_arena = False
    # The six slab names are exactly the transfer executor's bundle of row copies.
    supports_transfer_executor = True
    supports_draft = False
    supports_dead_rows = False
    # MiMo has no SwiGLU limit.
    requires_swiglu_limit = False
    graph_source_kind = "pinned_tier"
    # GPU_MAX_TOKENS tokens (an EAGLE verify of 4) x top-8 routes, about 450 MiB of staging.
    max_gather_rows: Optional[int] = GPU_MAX_TOKENS * 8
    # The engine arm leaves well under 1 GiB free after graph capture: a prefill's lazy staging ran it out of memory.
    preallocate_eager_staging = True
    inclusive_pinned_tier = True
    # The 3 decode forwards of the server's 8-token warm-up, so the copy engine arms before ready. The 16 others wait
    # out covered lazily loaded kernels; this arm runs under CUDA_MODULE_LOADING=EAGER (enforced) and the module-load
    # guard drains before any later load.
    copy_engine_arm_decodes = 3
    names = SLAB_NAMES

    def __init__(self, *, layer_id: int, num_experts: int, hidden: int, intermediate: int) -> None:
        if num_experts <= 0:
            raise ValueError(f"gptq_int3 layer {layer_id} has {num_experts} experts")
        self.layer_id = layer_id
        self.experts = num_experts
        self.hidden = hidden
        self.intermediate = intermediate
        # Validates the dims (positive multiples of the 128-weight group) as the image layout needs them.
        self.image_layout = gptq_int3_row_image_layout(hidden_size=hidden, intermediate_size=intermediate)
        self._specs = tuple(
            ExpertTensorSpec(name, shape, dtype, "host")
            for name, (shape, dtype) in gptq_int3_slab_shapes(hidden, intermediate).items()
        )

    def tensor_specs(self, layer: torch.nn.Module) -> tuple[ExpertTensorSpec, ...]:
        return self._specs

    def num_experts(self, layer: torch.nn.Module) -> int:
        return self.experts

    def source(self, layer: torch.nn.Module, name: str) -> Optional[torch.Tensor]:
        return None

    @staticmethod
    def layer_dims(layer: torch.nn.Module) -> tuple[int, int]:
        return layer.int3_num_experts, layer.int3_hidden

    @staticmethod
    def for_layer(layer: torch.nn.Module) -> "GptqInt3ExpertFormat":
        """The format of a layer whose quant method recorded ``int3_*`` dims (``GptqInt3MoEMethod``)."""
        return GptqInt3ExpertFormat(
            layer_id=layer.layer_id,
            num_experts=layer.int3_num_experts,
            hidden=layer.int3_hidden,
            intermediate=layer.int3_inter,
        )

    @staticmethod
    def build_streamer(layer: torch.nn.Module):
        # Imported here: expert_stream imports Triton kernels and the model loader.
        from sglang.srt.layers.moe.expert_stream import ExpertStreamer

        fmt = GptqInt3ExpertFormat.for_layer(layer)
        return ExpertStreamer(layer, fmt.names, layer_id=layer.layer_id, format=fmt)

    def default_row_source(
        self, layer: torch.nn.Module, specs: Sequence[ExpertTensorSpec], kind: str
    ) -> Optional[ExpertRowSource]:
        """The layer's ``RowImageRowSource`` over the INT3 row images on ``SGLANG_EXPERT_STREAM_MIRROR``'s dirs.

        The source reads through the process's shared io_uring reader, which refuses any thread but the one that
        created it; the streamer builds this source and runs its eager reads on the model thread, as the EXL3 shard
        and NVFP4 file sources (on the same shared reader) do.
        """
        if kind not in _ROW_SOURCE_KINDS:
            raise ValueError(
                f"expert format {self.key!r} has no row source kind {kind!r}; choose from {_ROW_SOURCE_KINDS}"
            )
        from sglang.srt.layers.moe.row_image_row_source import RowImageRowSource

        config = stream_config()
        mirror = exl3_mirror_config(config)
        if mirror is None:
            raise ValueError(
                "GPTQ INT3 expert rows are read from row images: set SGLANG_EXPERT_STREAM_MIRROR's dirs to the "
                f"roots holding them (built by {GPTQ_INT3_ROW_IMAGES.builder})"
            )
        return RowImageRowSource(
            gptq_int3_row_images(mirror[0], config.tiers), self.layer_id, direct=_direct_reads(config.tiers)
        )

    def file_source_bytes_per_expert(
        self, layer: torch.nn.Module, row_source: Optional[ExpertRowSource]
    ) -> Optional[int]:
        return None if row_source is None else row_source.file_bytes_per_expert

    def engine_tables(self, streamers: dict):
        """The native reader's tables over every streamed layer's pinned slabs and INT3 row images, split across the
        mirror roots by the mirror weights, as EXL3's are."""
        from sglang.srt.layers.moe.exl3_read_split import StaticSplitPolicy
        from sglang.srt.layers.moe.expert_engine.formats.exl3_tables import (
            open_service_row_image_set,
            row_image_ram_miss_tables,
        )

        config = stream_config()
        mirror = exl3_mirror_config(config)
        roots, weights = mirror if mirror is not None else ((), ())
        images = open_service_row_image_set(
            roots=roots,
            direct=_direct_reads(config.tiers),
            builder=GPTQ_INT3_ROW_IMAGES.builder,
            opener=lambda opened: gptq_int3_row_images(opened, config.tiers),
        )
        return row_image_ram_miss_tables(
            names=SLAB_NAMES,
            image_layouts={layer_id: s.format.image_layout for layer_id, s in streamers.items()},
            num_experts=self.experts,
            slabs_by_layer={layer_id: s.pinned_host_cache.tensors for layer_id, s in streamers.items()},
            images=images,
            roots=roots,
            policy=StaticSplitPolicy(weights),
        )

    # The pinned-tier and hot-cache hooks are engine behaviour that lives on the EXL3 format and only reads
    # ``layer_id``; reuse it as formats/nvfp4.py does.
    def pinned_tier_options(self, layer: torch.nn.Module) -> dict:
        return Exl3ExpertFormat.pinned_tier_options(self, layer)

    def plan_graph_gather(self, streamer, rows: int, routes: int = 0) -> None:
        """Refuses, before any staging is reserved, a graph gather wider than the decode kernel's tokens."""
        gptq_int3_graph_tokens(routes=routes or rows, top_k=streamer.layer.top_k)
        Exl3ExpertFormat.plan_graph_gather(self, streamer, rows, routes)

    def attach_hot_cache_manager(self, manager, streamer) -> None:
        Exl3ExpertFormat.attach_hot_cache_manager(self, manager, streamer)

    @staticmethod
    def cpu_trait(*, source: str) -> GptqInt3CpuTrait:
        if source != "target":
            raise ValueError("GPTQ INT3 draft CPU experts have not been validated")
        return GptqInt3CpuTrait()

    def prepare_host_rows(self, layer: torch.nn.Module, name: str, tensor: torch.Tensor) -> torch.Tensor:
        """INT3 rows are staged as the row images store them."""
        return tensor

    def moe_apply(self, layer, x, slot_ids, weights, slot_tensors) -> torch.Tensor:
        """The in-graph INT3 MoE over the hot-cache slots the gather filled, seeded with the CPU lanes' partials
        (fp32 output)."""
        fused = gptq_int3_fused_moe_for(layer, slot_tensors.streamer)
        # The INT3 kernels read an act_limit of 0 as no clamp; MiMo has none.
        return fused.run(
            x, weights.reshape(-1), slot_ids.reshape(-1), slot_tensors.keep, 0.0, cpu=slot_tensors.cpu
        )



def gptq_int3_row_images(roots: Sequence[str], tiers: TiersConfig) -> RowImageSet:
    """The INT3 row images on ``roots`` of every MoE layer of the export ``tiers`` names, validated once per process
    (``SGLANG_EXPERT_STREAM_EXPERT_DIR`` and ``SGLANG_EXPERT_STREAM_EXPERT_MANIFEST_SHA256``)."""
    if not tiers.expert_dir:
        raise ValueError("GPTQ INT3 expert streaming needs SGLANG_EXPERT_STREAM_EXPERT_DIR, the INT3 export")
    if not tiers.expert_manifest_sha256:
        raise ValueError(
            "GPTQ INT3 expert streaming needs SGLANG_EXPERT_STREAM_EXPERT_MANIFEST_SHA256, the trusted SHA-256 of "
            "the export's export-manifest.json"
        )
    return _opened_row_images(tuple(roots), os.path.realpath(tiers.expert_dir), tiers.expert_manifest_sha256)


@functools.lru_cache(maxsize=4)
def _opened_row_images(roots: tuple[str, ...], expert_dir: str, manifest_sha256: str) -> RowImageSet:
    # Every layer's default_row_source and the engine's tables share one validation: it reads the export manifest,
    # one payload header and each root's image manifest, never a payload.
    export = ExportedExperts(expert_dir, expected_manifest_sha256=manifest_sha256)
    return open_gptq_int3_row_images(roots, export=export, layer_ids=export_experts(export.files))


def _direct_reads(tiers: TiersConfig) -> bool:
    """Whether row-image reads use O_DIRECT; the row images are read through io_uring only."""
    from sglang.srt.model_loader.file_row_reader import validate_file_reader_mode

    mode = validate_file_reader_mode(tiers.file_reader)
    if mode == "mmap":
        raise ValueError(
            "GPTQ INT3 row images are read with io_uring; set SGLANG_EXPERT_STREAM_FILE_READER=uring_direct"
        )
    return mode == "uring_direct"
