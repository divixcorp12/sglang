"""Server-argument requirements of GPTQ INT3 expert streaming (MiMo V2.6 hybrid GPTQ INT3 export).

The MoE expert-caching gate imports this module the first time a launch's quantization method resolves to
``gptq_int3`` (``expert_quant_method``: the checkpoint's ``config.json`` declares ``experimental_quantization``
format ``mimo-hybrid-gptq-v1``). The format takes EXL3's route through the engine (a GPU kernel over the DIRECT hot
cache, CPU experts for the misses, graph gathers from the pinned host tier), so this applies EXL3's format-generic
checks by calling them from ``expert_stream_requirements_exl3``. It leaves out the DSV4-only ones: DSpark CPU
experts, the RAM-prefetch margin floors, the mirror caps and the EXL3 two-stage span weights.

Speculative decoding in a decode graph goes through EXL3's graphed-verify rule, which admits DSpark and EAGLE.
"""

import dataclasses

from sglang.srt.arg_groups.expert_stream_requirements import (
    ExpertStreamRequirements,
    eager_expert_stream_requirements,
    register_expert_stream_requirements,
)
from sglang.srt.arg_groups.expert_stream_requirements_exl3 import (
    _check_copy_mode,
    _check_cpu_experts,
    _check_direct_residency,
    _check_slot_map,
    _EagerGraphView,
    check_async_promotions,
    check_breakable_decode,
    check_multi_stream_overlap_off,
    check_speculative_decode,
    direct_graph_gather,
    stream_enabled,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig

_LABEL = "GPTQ_INT3"

_EAGER = eager_expert_stream_requirements(
    _LABEL,
    enabled=stream_enabled,
    enable_hint="SGLANG_EXPERT_STREAM_ENABLE=1",
    allow_gpu_residency_update=direct_graph_gather,
)


def _check(cfg, budgets) -> None:
    """The eager checks, with decode allowed as a breakable CUDA graph at max batch size 1."""
    check_async_promotions(label=_LABEL)
    _check_copy_mode()
    graph = cfg.cuda_graph_config
    if not isinstance(graph, CudaGraphConfig):
        # The first offload pass runs before parse_cuda_graph_config; the pass after parsing runs every check below.
        return
    check_speculative_decode(cfg, graph, label=_LABEL)
    if graph.decode.backend == Backend.DISABLED:
        _EAGER.check(cfg, budgets)
        return
    check_breakable_decode(
        graph,
        budgets,
        label=_LABEL,
        full_reason="full decode graphs cannot break for the eager expert path",
    )
    # Before the shared eager checks, as for EXL3: CPU experts need the residency update on, at stage 2.
    _check_slot_map()
    _check_cpu_experts(budgets)
    _check_direct_residency(budgets, label=_LABEL)
    # The shared eager check refuses graph gather; decode graphs may use it.
    _EAGER.check(_EagerGraphView(cfg), dataclasses.replace(budgets, graph_gather=False))
    check_multi_stream_overlap_off(label=_LABEL)


gptq_int3_expert_stream_requirements = ExpertStreamRequirements(
    _LABEL, _check, graph_gather_host_source="pinned_tier"
)
register_expert_stream_requirements(("gptq_int3",), gptq_int3_expert_stream_requirements)
