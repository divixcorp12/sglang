"""Server-argument requirements of MoE expert caching, per expert format.

``handle_offload_compatibility`` runs while server arguments are processed, before
any model is loaded. Once ``SGLANG_EXPERT_STREAM_HOT_GPU_MB`` or
``SGLANG_EXPERT_STREAM_PINNED_HOST_MB`` is nonzero, it looks up the requirements of the
launch's expert format here and runs their check. The checks read the engine settings
from the process's resolved config (``layers/moe/expert_engine/config.py``).

The format is identified by its quantization method (:func:`expert_quant_method`).
Each method that can stream experts maps to one :class:`ExpertStreamRequirements`;
this module registers NVFP4's. Another format registers its own by calling
:func:`register_expert_stream_requirements` at import time of a module named
``sglang.srt.arg_groups.expert_stream_requirements_<method>``. The gate imports that
module on the method's first use. Such a module runs during server-args processing,
so it must import only this module, ``sglang.srt.environ``, the engine config and the
standard library: no quantization, model or torch-heavy code.

A launch whose method cannot be determined yet (no ``--quantization``, no model
configuration built, no local ``config.json`` naming a method) keeps the NVFP4
requirements every expert-caching launch had before formats existed. A determined
method that no format registers is rejected.

This file also holds :func:`eager_expert_stream_requirements`, the shared checks of
a format that streams experts eagerly only, and :func:`validate_hot_cache_policy`.
See ``expert_stream_requirements_exl3.py`` for the EXL3 plugin.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Optional

from sglang.srt.model_executor.cuda_graph_config import Backend

PLUGIN_MODULE_PREFIX = "sglang.srt.arg_groups.expert_stream_requirements_"
# Quantization methods whose MoE layers can get ModelOptNvFp4FusedMoEMethod, or its
# subclass ModelOptNvFp4OnlineFusedMoEMethod, and so reach _attach_expert_streamer:
# the ModelOpt configs, nvfp4_online, fp8/mxfp8 (Fp8Config, wrapped by the loader in
# HybridFp8NvFp4Config for hybrid FP8+NVFP4 checkpoints) and Inkling's NVFP4 config.
NVFP4_QUANT_METHODS = (
    "modelopt",
    "modelopt_fp4",
    "modelopt_mixed",
    "nvfp4_online",
    "fp8",
    "mxfp8",
    "inkling_nvfp4",
)


@dataclass(frozen=True)
class ExpertCacheBudgets:
    """The expert cache settings the gate has already read and range-checked.

    ``hot_budget_mb`` and ``pinned_budget_mb`` are ``hot_cache.gpu_mb`` and
    ``tiers.pinned_host_mb``; ``graph_gather`` is ``copy.graph_gather``.
    """

    hot_budget_mb: int
    pinned_budget_mb: int
    graph_gather: bool


@dataclass(frozen=True)
class ExpertStreamRequirements:
    """How one expert format validates a launch that sets expert cache budgets.

    ``label`` names the format in error messages. ``check(cfg, budgets)`` raises
    ``ValueError`` for an unsupported launch; ``cfg`` is the resolving view of the
    server arguments. ``graph_gather_host_source`` is where graph gathers read host
    rows: ``"arena"`` (``SGLANG_EXPERT_STREAM_ENABLE_HOST_ARENA``, indexed by expert id) or
    ``"pinned_tier"`` (the format's pinned host tier).
    """

    label: str
    check: Callable[[Any, ExpertCacheBudgets], None]
    graph_gather_host_source: Literal["arena", "pinned_tier"] = "arena"

    def __post_init__(self) -> None:
        if self.graph_gather_host_source not in ("arena", "pinned_tier"):
            raise ValueError(
                f"{self.label}: graph_gather_host_source must be 'arena' or "
                f"'pinned_tier', not {self.graph_gather_host_source!r}"
            )


_REGISTRY: dict[str, ExpertStreamRequirements] = {}


def _normalize(method: Any) -> str:
    """The registry key of a quantization method: stripped and lower-cased."""
    key = str(method).strip().lower()
    if not key:
        raise ValueError("quantization method must not be empty")
    return key


def register_expert_stream_requirements(
    quant_methods: Iterable[str], requirements: ExpertStreamRequirements
) -> None:
    """Map each quantization method to ``requirements``.

    Re-registering the same object is a no-op; a different object for a registered
    method raises.
    """
    for method in quant_methods:
        key = _normalize(method)
        existing = _REGISTRY.get(key)
        if existing is not None and existing is not requirements:
            raise ValueError(
                f"expert stream requirements for {key!r} are already registered "
                f"({existing.label})"
            )
        _REGISTRY[key] = requirements


def _local_model_config(cfg: Any) -> Any:
    """The parsed ``<model_path>/config.json``, or None when the model path is not a local directory or the file
    cannot be read."""
    model_path = getattr(cfg, "model_path", None)
    if not isinstance(model_path, str) or not os.path.isdir(model_path):
        return None
    try:
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return None


def expert_quant_method(server_args: Any, cfg: Any) -> Optional[str]:
    """The launch's quantization method, from what is known before any model loads.

    In order: ``--quantization``; ``gptq_int3`` when ``<model_path>/config.json`` declares the MiMo hybrid GPTQ
    INT3 export (its ``quant_method`` is ``fp8``, which would select NVFP4's rules); the quantization of the model
    configuration, when one has been built and memoised (the second gate run, after the model hooks);
    ``quantization_config.quant_method`` of that ``config.json``. None when none of them names one.
    """
    explicit = getattr(cfg, "quantization", None)
    if isinstance(explicit, str):
        explicit = explicit.strip()
    if explicit:
        return _normalize(explicit)
    from sglang.srt.arg_groups.model_override_base import (
        ResolvedView,
        ResolvingConfig,
        record_of,
    )
    from sglang.srt.layers.moe.expert_engine.formats.gptq_int3_declared import (
        declares_gptq_int3_experts,
    )

    config = _local_model_config(cfg)
    # Before the memoised model config, whose quantization is the export's fp8.
    if declares_gptq_int3_experts(config):
        return "gptq_int3"
    record = server_args
    if isinstance(record, (ResolvedView, ResolvingConfig)):
        record = record_of(record)
    model_config = getattr(record, "_model_config", None)
    resolved = getattr(model_config, "quantization", None)
    if resolved:
        return _normalize(resolved)
    quantization = (
        config.get("quantization_config") if isinstance(config, dict) else None
    )
    method = (
        quantization.get("quant_method") if isinstance(quantization, dict) else None
    )
    if isinstance(method, str) and method.strip():
        return _normalize(method)
    return None


def _import_plugin(method: str) -> None:
    """Import the plugin module of ``method`` if one exists, so it registers itself."""
    name = PLUGIN_MODULE_PREFIX + re.sub(r"[^0-9a-z_]", "_", method)
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        # Only this module's absence means "no plugin"; a plugin failing to
        # import one of its own dependencies must surface.
        if error.name != name:
            raise


def expert_stream_requirements_for(
    server_args: Any, cfg: Any
) -> ExpertStreamRequirements:
    """The requirements of the launch's expert format.

    Falls back to NVFP4's when the method is not yet known. Raises for a known method
    no format registers.
    """
    method = expert_quant_method(server_args, cfg)
    if method is None:
        return NVFP4_EXPERT_STREAM_REQUIREMENTS
    requirements = _REGISTRY.get(method)
    if requirements is None:
        _import_plugin(method)
        requirements = _REGISTRY.get(method)
    if requirements is None:
        raise ValueError(
            "MoE expert caching (SGLANG_EXPERT_STREAM_HOT_GPU_MB, SGLANG_EXPERT_STREAM_PINNED_HOST_MB) "
            f"does not support quantization method {method!r}; supported methods: "
            f"{sorted(_REGISTRY)}. A format declares its launch requirements in "
            f"{PLUGIN_MODULE_PREFIX}<method>"
        )
    return requirements


def stream_settings():
    """The process's ExpertStreamConfig, imported on use so a plugin's import stays light."""
    from sglang.srt.layers.moe.expert_engine.config import stream_config

    return stream_config()


def validate_hot_cache_policy() -> None:
    """Check the hot cache's residency-policy knobs.

    Any format with a hot budget runs this. Raises ``ValueError`` for an
    out-of-range ``SGLANG_EXPERT_STREAM_HOT_*`` value.
    """
    stream = stream_settings()
    residency = stream.residency
    if residency.update_prefill_tokens < 1:
        raise ValueError("SGLANG_EXPERT_STREAM_HOT_UPDATE_PREFILL_TOKENS must be positive")
    if residency.update_decode_forwards < 0:
        raise ValueError("SGLANG_EXPERT_STREAM_HOT_UPDATE_DECODE_FORWARDS must be nonnegative")
    if residency.min_residence_forwards < 0:
        raise ValueError("SGLANG_EXPERT_STREAM_HOT_MIN_RESIDENCE_FORWARDS must be nonnegative")
    if residency.decay_tokens < 0:
        raise ValueError("SGLANG_EXPERT_STREAM_HOT_DECAY_TOKENS must be nonnegative")
    sigmas = residency.promotion_sigmas
    if not math.isfinite(sigmas) or sigmas < 0:
        raise ValueError(
            "SGLANG_EXPERT_STREAM_HOT_PROMOTION_SIGMAS must be finite and nonnegative"
        )
    ratio = residency.benefit_ratio
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError("SGLANG_EXPERT_STREAM_HOT_BENEFIT_RATIO must be finite and nonnegative")
    if stream.hot_cache.log_interval < 1:
        raise ValueError("SGLANG_EXPERT_STREAM_HOT_LOG_INTERVAL must be positive")


def _check_nvfp4(cfg: Any, budgets: ExpertCacheBudgets) -> None:
    """The NVFP4 launch requirements: one request at a time, no parallelism or overlap."""
    hot_budget_mb = budgets.hot_budget_mb
    pinned_budget_mb = budgets.pinned_budget_mb
    graph_gather = budgets.graph_gather
    stream = stream_settings()
    if not stream.enabled:
        raise ValueError("NVFP4 hot caching requires SGLANG_EXPERT_STREAM_ENABLE=1")
    if cfg.moe_runner_backend != "flashinfer_cutlass":
        raise ValueError(
            "NVFP4 hot caching requires --moe-runner-backend flashinfer_cutlass"
        )
    if cfg.tp_size != 1:
        raise ValueError("NVFP4 hot caching requires TP size 1")
    if cfg.ep_size != 1:
        raise ValueError("NVFP4 hot caching requires EP size 1")
    if cfg.moe_a2a_backend != "none":
        raise ValueError("NVFP4 hot caching requires --moe-a2a-backend none")
    if cfg.enable_waterfill:
        raise ValueError("NVFP4 hot caching does not support Waterfill")
    # Graph gather with GPU residency keeps route accounting and slot changes on the
    # forward stream, so result processing may trail the next launch.
    if not cfg.disable_overlap_schedule and not (
        graph_gather and stream.residency.gpu_update
    ):
        raise ValueError(
            "NVFP4 hot caching requires --disable-overlap-schedule unless "
            "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=1 and SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE=1"
        )
    if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
        raise ValueError("NVFP4 hot caching requires both batch overlap modes disabled")
    if cfg.max_running_requests != 1:
        raise ValueError("NVFP4 hot caching requires --max-running-requests 1")
    if any(
        getattr(cfg, name, None)
        for name in (
            "elastic_ep_backend",
            "ep_join_mode",  # upstream's recover/scale join; it replaced elastic_ep_rejoin
            "enable_elastic_expert_backup",
            "elastic_ep_initial_size",
            "max_ep_size",
            "ep_join_rank_offset",
        )
    ):
        raise ValueError("NVFP4 hot caching does not support elastic EP")
    if cfg.enable_eplb:
        raise ValueError("NVFP4 hot caching does not support EPLB")
    if hot_budget_mb:
        recorder = cfg.expert_distribution_recorder_mode
        if stream.residency.dynamic and recorder not in ("stat", "per_pass"):
            raise ValueError(
                "Dynamic NVFP4 hot caching requires --expert-distribution-recorder-mode "
                "stat or per_pass"
            )
        validate_hot_cache_policy()
    graph_config = cfg.cuda_graph_config
    decode_backends = (
        (Backend.BREAKABLE, Backend.FULL)
        if graph_gather
        else (Backend.DISABLED, Backend.BREAKABLE)
    )
    if graph_config is not None and (
        graph_config.decode.backend not in decode_backends
        or graph_config.prefill.backend != Backend.DISABLED
    ):
        raise ValueError(
            "NVFP4 hot caching requires decode CUDA graph capture to be "
            f"{' or '.join(decode_backends)}, and prefill CUDA graph capture to be "
            "disabled"
        )
    if (
        pinned_budget_mb
        and graph_config is not None
        and (
            graph_config.decode.backend not in (Backend.DISABLED, Backend.BREAKABLE)
            or graph_config.prefill.backend != Backend.DISABLED
        )
    ):
        raise ValueError(
            "NVFP4 pinned host caching requires decode CUDA graph capture to be disabled "
            "or breakable, and prefill CUDA graph capture to be disabled"
        )


NVFP4_EXPERT_STREAM_REQUIREMENTS = ExpertStreamRequirements("NVFP4", _check_nvfp4)
register_expert_stream_requirements(
    NVFP4_QUANT_METHODS, NVFP4_EXPERT_STREAM_REQUIREMENTS
)


def eager_expert_stream_requirements(
    label: str,
    *,
    enabled: Callable[[], bool],
    enable_hint: str,
    allow_gpu_residency_update: Callable[[], bool] = lambda: False,
) -> ExpertStreamRequirements:
    """Requirements of a format that streams experts eagerly only.

    The launch must enable the format's streaming (``enabled()``, described by
    ``enable_hint``), capture no CUDA graphs, use neither the graph gather, the host
    arena, nor expert prefetch, and, for dynamic residency, record routes with the
    ``stat`` or ``per_pass`` recorder. The GPU residency update is refused unless
    ``allow_gpu_residency_update()``. Nothing else is required: not
    ``--max-running-requests 1``, not the overlap schedule setting, not a MoE runner
    backend. A format wanting more composes its own ``check`` around this one's.
    """

    def check(cfg: Any, budgets: ExpertCacheBudgets) -> None:
        if not enabled():
            raise ValueError(f"{label} expert caching requires {enable_hint}")
        stream = stream_settings()
        if budgets.graph_gather:
            raise ValueError(
                f"{label} expert caching does not support "
                "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER; set it to 0"
            )
        if stream.tiers.host_arena:
            raise ValueError(
                f"{label} expert caching does not support "
                "SGLANG_EXPERT_STREAM_ENABLE_HOST_ARENA; set it to 0"
            )
        if stream.prefetch.legacy_max_candidates > 0:
            raise ValueError(
                f"{label} expert caching does not support expert prefetch; "
                "set SGLANG_EXPERT_STREAM_LEGACY_PREFETCH_MAX_CANDIDATES to 0"
            )
        if stream.residency.gpu_update and not allow_gpu_residency_update():
            raise ValueError(
                f"{label} expert caching does not support "
                "SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE; set it to 0"
            )
        graph_config = cfg.cuda_graph_config
        if graph_config is not None and (
            graph_config.decode.backend != Backend.DISABLED
            or graph_config.prefill.backend != Backend.DISABLED
        ):
            raise ValueError(
                f"{label} expert caching runs eagerly; use --disable-cuda-graph "
                "(or --cuda-graph-backend-decode disabled "
                "--cuda-graph-backend-prefill disabled)"
            )
        if budgets.hot_budget_mb:
            recorder = cfg.expert_distribution_recorder_mode
            if stream.residency.dynamic and recorder not in (
                "stat",
                "per_pass",
            ):
                raise ValueError(
                    f"Dynamic {label} hot caching requires "
                    "--expert-distribution-recorder-mode stat or per_pass"
                )
            validate_hot_cache_policy()

    return ExpertStreamRequirements(label, check)
