"""Where a TP worker hands a layer-major batch to the strategy, in place of model_runner.forward."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Callable

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.layer_major.driver import LayerMajorPass, run_pass
from sglang.srt.layer_major.protocols import NullResidency
from sglang.srt.layer_major.state_store import StateStore

logger = logging.getLogger(__name__)


class LayerMajorRuntime(msgspec.Struct):
    adapter: Any
    store: StateStore
    residency: Any
    # The pass run in slices (advance_layer_major_prefill), until its final forward or a failure.
    active: LayerMajorPass | None = None

    def release(self) -> None:
        """Release the runtime's StateStore. The store is always built pinned (layer_major_runtime
        passes pin=True), so its host memory must not be freed while a copy queued against it on any
        stream is still in flight: torch.cuda.synchronize() (not current_stream().synchronize(), since
        the strategy's own copies may be queued on a side stream) runs first."""
        torch.cuda.synchronize()
        self.store.release()


def layer_major_runtime(model_runner) -> LayerMajorRuntime | None:
    if envs.SGLANG_LAYER_MAJOR_PREFILL_MIN_TOKENS.get() <= 0:
        return None
    make = getattr(type(model_runner.model), "make_layer_major_adapter", None)
    if make is None:
        raise ValueError(f"{type(model_runner.model).__name__} has no layer-major adapter")
    # These features tap or capture inside the model's normal per-layer forward call; the strategy
    # calls layers directly instead (driver.run_pass), so nothing here can promise their hooks still
    # see every token in the right place. Refuse rather than silently produce wrong shadow scores or
    # captured top-k.
    if model_runner.expert_prediction_runtime is not None:
        raise ValueError(
            "layer-major prefill cannot be combined with MoE expert-prediction shadow mode yet "
            "(prefetch.shadow.predictors, prefetch.shadow.predictor or "
            "trace.predictor_capture.dir is set)"
        )
    if _capture_enabled():
        raise ValueError("layer-major prefill cannot be combined with routed-experts/indexer top-k capture yet")
    adapter = make(model_runner.model, model_runner)
    store = StateStore(
        adapter.field_specs(),
        model_runner.model_config.context_len,
        numa_node=envs.SGLANG_LAYER_MAJOR_STATE_NUMA_NODE.get(),
        pin=True,
    )
    return LayerMajorRuntime(adapter=adapter, store=store, residency=_residency(model_runner))


def _residency(model_runner):
    rows = envs.SGLANG_LAYER_MAJOR_EXPERT_RESIDENCY_ROWS.get()
    if rows < 0:
        raise ValueError(f"SGLANG_LAYER_MAJOR_EXPERT_RESIDENCY_ROWS={rows} must be 0 (off) or a row count")
    if rows == 0:
        return NullResidency()
    from sglang.srt.layers.moe.prefill_residency import Exl3LayerMajorResidency, Exl3LendingLayerMajorResidency

    if envs.SGLANG_LAYER_MAJOR_EXPERT_RESIDENCY_LEND.get():
        return Exl3LendingLayerMajorResidency(model_runner, rows)
    return Exl3LayerMajorResidency(model_runner, rows)


def layer_major_runtime_for_worker(model_runner, *, is_draft_worker: bool) -> LayerMajorRuntime | None:
    """A draft worker never runs layer-major prefill. MTP's DeepseekV4ForCausalLMNextN inherits DSV4's
    `make_layer_major_adapter` and would otherwise get its own bogus adapter and a second pinned,
    full-context_len StateStore; a draft worker with no hook at all (DSpark, standalone) would instead
    die at startup on `layer_major_runtime`'s "no layer-major adapter" check. Neither belongs here: only
    the target worker's last-rank forward ever takes the layer-major path."""
    if is_draft_worker:
        return None
    return layer_major_runtime(model_runner)


def takes_layer_major_path(batch, forward_batch) -> bool:
    """Whether TpModelWorker's last-rank branch should route through run_layer_major_prefill instead
    of model_runner.forward. `batch.layer_major_ring_tokens` marks admission for the *request*; a
    decode step on that same request still carries the field (it lives on the ScheduleBatch, not
    cleared between steps) but must take the normal per-token decode path, so forward_mode must be
    extend too."""
    return (
        batch is not None
        and batch.layer_major_ring_tokens is not None
        and forward_batch.forward_mode.is_extend()
    )


def _capture_enabled() -> bool:
    """The launch flags the capturer factories consult (RoutedExpertsCapturer.create,
    routed_experts.py; create_indexer_capturer, indexer_topk.py), not the capturers themselves:
    those are only installed later in startup (ModelRunner._init_post_memory_pool_components, after
    TpModelWorker.__init__ -- and this check -- already ran), so reading them here would never see
    a launch that enables the feature."""
    from sglang.srt.runtime_context import get_exec

    features = get_exec().features
    return features.enable_return_routed_experts or features.enable_return_indexer_topk


class SliceForward(msgspec.Struct):
    """What a slice of a pass shows ``begin_pass`` and the forward observers in place of a ``ForwardBatch``.

    It reports no tokens: the pass's final forward reports the whole extend, so a prompt stays one residency boundary
    however many slices it took."""

    forward_mode: Any
    capture_hidden_mode: Any
    rids: list
    batch_size: int = 1
    extend_num_tokens: int = 0
    spec_info: Any = None


@contextmanager
def _observed_forward(model_runner, forward_batch):
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    # Mirrors model_runner.forward's own per-forward bookkeeping around _forward_raw (model_runner.py
    # ~1953-2028, frozen): forward_pass_id advances once per forward, and the recorder's per-pass output
    # dict is driven exactly as forward() drives it. expert_prediction_runtime and the routed-experts/indexer
    # capturers are not mirrored (see layer_major_runtime): construction already refused them.
    model_runner.forward_pass_id += 1
    with forward_context(ForwardContext(attn_backend=model_runner.attn_backend)):
        with get_global_expert_distribution_recorder().with_forward_pass(
            model_runner.forward_pass_id, forward_batch
        ) as recorder_outputs:
            yield recorder_outputs


def advance_layer_major_prefill(
    runtime: LayerMajorRuntime,
    model_runner,
    schedule_batch,
    *,
    capture_hidden_mode,
    should_pause: Callable[[], bool] | None,
) -> bool:
    """Run ``schedule_batch``'s pass, from its start or from where it paused, until ``should_pause``; True once only
    its final forward (``run_layer_major_prefill``) is left.

    A slice is a whole forward to everything that observes forwards: no expert slot is still borrowed when it ends."""
    forward = SliceForward(
        forward_mode=schedule_batch.forward_mode,
        capture_hidden_mode=capture_hidden_mode,
        rids=[req.rid for req in schedule_batch.reqs],
    )
    try:
        with _observed_forward(model_runner, forward):
            if runtime.active is None:
                runtime.active = LayerMajorPass(
                    runtime.adapter, runtime.residency, forward, schedule_batch, runtime.store
                )
            assert runtime.active.schedule_batch is schedule_batch, "another layer-major pass is in progress"
            done = runtime.active.advance(should_pause)
            runtime.active.pause()
    except BaseException:
        abandon_layer_major_prefill(runtime)
        raise
    return done


def abandon_layer_major_prefill(runtime: LayerMajorRuntime) -> None:
    """Drop the paused pass, if any: its ring is finalized and nothing of it stays parked."""
    active, runtime.active = runtime.active, None
    if active is not None:
        active.abandon()


def run_layer_major_prefill(runtime: LayerMajorRuntime, model_runner, schedule_batch, forward_batch):
    """The whole pass, or only its final forward when ``advance_layer_major_prefill`` ran the rest."""
    from sglang.srt.model_executor.model_runner import ModelRunnerOutput

    active, runtime.active = runtime.active, None
    with _observed_forward(model_runner, forward_batch) as recorder_outputs:
        if active is None:
            logits_output = run_pass(runtime.adapter, runtime.residency, forward_batch, schedule_batch, runtime.store)
        else:
            assert active.schedule_batch is schedule_batch, "another layer-major pass is in progress"
            logits_output = active.finish()
    output = ModelRunnerOutput(
        logits_output=logits_output,
        can_run_graph=False,
        expert_distribution_metrics=recorder_outputs.get("metrics"),
    )
    if model_runner.eplb_manager is not None:
        model_runner.eplb_manager.on_forward_pass_end()

    # extend_num_tokens is the request's extend length, not the fixed ring size (chunk + page).
    tokens = schedule_batch.extend_num_tokens
    num_chunks = -(-tokens // model_runner.server_args.chunked_prefill_size)
    logger.info("layer-major prefill: %d tokens in %d chunks", tokens, num_chunks)
    return output
