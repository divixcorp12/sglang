import logging
import sys
from typing import TYPE_CHECKING, Callable, Optional, Protocol, runtime_checkable

import torch

from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.debug_utils.prefill_peak_log import (
    maybe_install as maybe_install_prefill_peak_log,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.moe.verify_dead_rows import (
    VerifyDeadRows,
    attach_verify_dead_rows,
)
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.prefill_cache_release import (
    maybe_install as maybe_install_larger_prefill_release,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
    PPProxyTensors,
    compute_position,
)
from sglang.srt.model_loader.weight_utils import get_pp_stage_load_group
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.draft_worker_common import (
    build_block_pos_offsets,
    build_draft_tp_worker,
    make_draft_block_spec_info,
    make_draft_sampler_capture_hook,
)
from sglang.srt.speculative.dspark_components.dspark_confidence_cut import (
    CalibrationGate,
    ConfidenceCut,
    is_serving_rid,
    ram_miss_copy_engine_state,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    DSV4_DRAFT_ATTENTION_BACKEND,
    draft_is_deepseek_v4,
    resolve_runtime_config,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockProposer,
    make_next_draft_input,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    maybe_build_draft_sampler,
)
from sglang.srt.speculative.dspark_components.dspark_draft_top_prob_log import (
    draft_top_probs,
    get_draft_top_prob_log,
)
from sglang.srt.speculative.dspark_components.dspark_graphed_verify import (
    draft_graph_allowed,
    draft_runs_exl3,
    target_gather_is_narrow,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_observability import (
    DsparkStepObservers,
    InfoSegment,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkVerifyPlanner,
    alloc_verify_window,
    dp_global_verify_tier_num_tokens,
    idle_ragged_layout,
)
from sglang.srt.speculative.dspark_components.dspark_top_prob_gate import (
    TopProbGate,
)
from sglang.srt.speculative.dspark_components.dspark_training_capture import (
    build_training_capture,
    launch_refusal,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    CommitInjectCtx,
    DsparkVerifyEpilogue,
    TargetVerifyExecutor,
    verify_logits_adjustments_are_noop,
)
from sglang.srt.speculative.spec_sampling_mask import (
    SpeculativeSamplingMaskCapture,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    GrammarTree,
    build_grammar_vocab_mask,
    draft_pp_context,
    draft_tp_context,
    prepare_mamba_track_for_verify,
)
from sglang.srt.utils import (
    is_cuda,
    is_cuda_alike,
    is_hip,
    is_npu,
    is_pin_memory_available,
)
from sglang.srt.utils import triton_load_watch

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_is_hip = is_hip()
_is_npu = is_npu()


@runtime_checkable
class _SupportsDSparkTargetHiddenProjection(Protocol):
    def set_dspark_target_hidden_projector(
        self,
        projector: Callable[[torch.Tensor], torch.Tensor],
        *,
        num_context_features: int,
    ) -> bool: ...

    def should_project_dspark_target_hidden(
        self,
        *,
        forward_mode: ForwardMode,
        capture_hidden_mode: CaptureHiddenMode,
    ) -> bool: ...


def _configure_target_hidden_projection(
    *, target_model, draft_model, is_deepseek_v4_draft: bool
) -> bool:
    """Install the optional token-major projection before the target SP gather."""
    if is_deepseek_v4_draft:
        return False
    if not draft_model.supports_pre_gather_target_hidden_projection:
        return False
    if not isinstance(target_model, _SupportsDSparkTargetHiddenProjection):
        return False
    return bool(
        target_model.set_dspark_target_hidden_projector(
            draft_model.project_target_hidden,
            num_context_features=int(draft_model.num_context_features),
        )
    )


def check_dspark_shared_lm_head_usable(lm_head) -> None:
    """Validate that a target `lm_head` can be shared with the DSpark draft.

    A head is usable when it exposes a dense `.weight` (the matmul path in
    `project_through_lm_head`), or when its quant method can apply without
    one (`should_apply_lm_head_quant_method`, e.g. EXL3's
    `applies_without_weight = True`). Raises `RuntimeError` naming what is
    wrong otherwise (missing head, or a quant method that needs a weight it
    doesn't have).
    """
    if lm_head is None:
        raise RuntimeError(
            "DSpark requires the target model to expose a usable `lm_head` "
            "(dense `weight`, or a quant method with applies_without_weight=True); "
            "the target model has no `lm_head`."
        )
    quant_method = getattr(lm_head, "quant_method", None)
    if hasattr(lm_head, "weight") or should_apply_lm_head_quant_method(
        lm_head, quant_method
    ):
        return
    raise RuntimeError(
        "DSpark requires the target model to expose a usable `lm_head` "
        "(dense `weight`, or a quant method with applies_without_weight=True); "
        "its `lm_head` has neither a `weight` nor a quant method that applies "
        f"without one (quant_method={type(quant_method).__name__})."
    )


def commit_accept_to_hot_cache(
    hot_cache_manager,
    num_correct_drafts_per_req: list[int],
) -> None:
    """Report one real verify step's accepted tokens to the residency clock.

    Mirrors ``EagleWorkerV2.on_verify_complete_cpu``
    (python/sglang/srt/speculative/eagle_worker_v2.py:1638-1651): accepted
    tokens are each request's correct drafts plus its bonus token
    (``GenerationBatchResult.num_non_draft_tokens_per_req``), exactly the
    quantity ``ResidencyBoundaryClock.commit`` expects
    (python/sglang/srt/layers/moe/expert_residency_clock.py:113-121 via
    ``ExpertHotCacheManager.on_speculative_commit``,
    python/sglang/srt/layers/moe/expert_hot_cache.py:2740-2745).

    ``num_correct_drafts_per_req`` is already on the host (the batch-result
    processor computes it from ``result.accept_lens.tolist()`` before
    calling ``on_verify_complete_cpu``), so this never syncs the device.

    No-op when there is no hot cache manager (draft-only runs, or a model
    that builds no expert streamers).

    One provisional push per real step (see task-5-report.md,
    task-7-report.md, task-7b-report.md): DSpark's own draft-block forward
    used to be misclassified by ``classify_forward``
    (expert_residency_clock.py:26) as ``ForwardKind.VERIFY``, so the
    residency clock's provisional queue received two pushes per real step
    (the draft-block forward's, then this real verify's) while this call
    only ever drains one. It is now marked ``is_draft_block=True`` at
    construction (``self._draft_block_spec_info`` above) and
    ``classify_forward`` routes it to ``ForwardKind.DRAFT`` (0 tokens), so
    exactly one provisional is pushed per real step and this call's single
    commit pairs with it correctly.
    """
    if hot_cache_manager is None:
        return
    hot_cache_manager.on_speculative_commit(
        sum(num_correct_drafts_per_req)
        + len(num_correct_drafts_per_req)
        * GenerationBatchResult.num_non_draft_tokens_per_req
    )


class DSparkWorkerV2(BaseSpecWorker):
    """Non-last PP stages run only the target; draft state belongs to the last stage."""

    def weight_update_runners(self) -> list[tuple[str, "ModelRunner"]]:
        return [("draft", self.draft_model_runner)] if self._hosts_draft else []

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
        draft_worker_cls: type[TpModelWorker] = TpModelWorker,
    ):
        super().__init__()

        self.server_args = server_args
        self.gpu_id = gpu_id
        self.nccl_port = nccl_port
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.page_size = get_schedule().page_size
        self.device = target_worker.device
        self._draft_worker = None
        self.enable_dp_spec_prefill_coordination = (
            envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        )
        self._hosts_draft = get_parallel().pp_group.is_last_rank
        # Set before the early return: __getattr__ would send a missing attribute to the target worker.
        self._training_capture = None
        if not self._hosts_draft:
            return

        self._draft_is_moe = draft_is_deepseek_v4()
        self._draft_dp_context_enabled = (
            get_parallel().attn_dp_enabled and not self._draft_is_moe
        )
        self._is_pd_prefill = get_disagg().disaggregation_mode == "prefill"
        self._decode_graph_allowed = (
            get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
            and not self._is_pd_prefill
        )
        if (
            get_parallel().attn_dp_enabled
            and self._draft_is_moe
            and get_parallel().attn_tp_size > 1
        ):
            raise ValueError(
                "DSpark + dp attention with a DeepSeek-V4 (MoE) draft requires "
                "attn_tp == 1 (set --dp-size == --tp). attn_tp > 1 corrupts the "
                "MoE-under-DP all-reduce."
            )

        # Inside the draft scope the context answers the draft's narrowed rank.
        self._target_tp_rank = get_parallel().tp_rank
        load_group = get_pp_stage_load_group()
        with draft_pp_context(), self._draft_context():
            bundle = build_draft_tp_worker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=target_worker.model_runner.model_config,
                algo_label="DSPARK",
                attention_backend_override=(
                    DSV4_DRAFT_ATTENTION_BACKEND if self._draft_is_moe else None
                ),
                draft_worker_cls=draft_worker_cls,
                random_seed=target_worker.random_seed,
                load_group=load_group,
            )
        self._draft_worker = bundle.draft_worker
        self.draft_model_runner = bundle.draft_model_runner
        self.draft_model = bundle.draft_model
        self._draft_sampler = None
        self._draft_sampler_built = False

        # The mask token is input-only (it is embedded, never sampled), so its
        # bound is the embedding-table row count: the PADDED vocab when the
        # target pads its embedding (e.g. Inkling true vocab 200058, padded
        # 201024, mask 200064), else the plain vocab size.
        target_model_config = self.target_worker.model_runner.model_config
        target_embed_rows = (
            getattr(target_model_config.hf_text_config, "padded_vocab_size", None)
            or target_model_config.vocab_size
        )
        # muP targets declare logits_mup_width_multiplier; the draft was
        # trained against the folded head, so compute_base_logits divides.
        self.draft_model.logits_mup_width_multiplier = getattr(
            target_model_config.hf_text_config, "logits_mup_width_multiplier", None
        )
        self._target_is_mambaish = mambaish_config(target_model_config) is not None
        runtime_config = resolve_runtime_config(
            draft_hf_config=self.draft_model_runner.model_config.hf_config,
            speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
            target_vocab_size=int(target_embed_rows),
        )
        self.gamma = runtime_config.gamma
        self.verify_num_draft_tokens = runtime_config.verify_num_draft_tokens
        self.sample_from_anchor = bool(self.draft_model.sample_from_anchor)
        self.query_token_num = self.gamma if self.sample_from_anchor else self.gamma + 1
        self.speculative_num_draft_tokens = self.verify_num_draft_tokens
        self._mask_token_id = runtime_config.mask_token_id

        parallel = get_parallel()
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._draft_graph_group = (
            parallel.attn_tp_group
            if self._draft_dp_context_enabled
            else parallel.tp_group
        )

        if get_parallel().tp_rank == 0:
            logger.info(
                "Initialized DSpark draft runner. attention_backend=%s, model=%s, "
                "gamma=%s, verify_num_draft_tokens=%s, query_token_num=%s, "
                "sample_from_anchor=%s, mask_token_id=%s, markov_head=%s",
                bundle.resolved_attention_backend,
                self.draft_model.__class__.__name__,
                self.gamma,
                self.verify_num_draft_tokens,
                self.query_token_num,
                self.sample_from_anchor,
                self._mask_token_id,
                type(self.draft_model.markov_head).__name__,
            )

        self._block_pos_offsets = build_block_pos_offsets(
            length=self.verify_num_draft_tokens, device=self.device
        )
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=int(self.query_token_num), device=self.device
        )
        # This is DSpark's own internal draft-block forward (see
        # DraftBlockProposer.propose below): it runs ForwardMode.TARGET_VERIFY
        # with a borrowed DFlashVerifyInput shape so attention backends treat
        # it as verify-shaped, but it is not the target's real verify and must
        # not be double-counted by the residency clock's classify_forward
        # (expert_residency_clock.py:26). Only this instance is marked; the
        # real per-step verify SpecInput built in dspark_verify.py is a
        # separate, freshly-constructed DFlashVerifyInput that defaults to
        # is_draft_block=False and keeps classifying as ForwardKind.VERIFY.
        self._draft_block_spec_info.is_draft_block = True

        if getattr(self.draft_model, "uses_own_vocab_modules", False):
            if get_parallel().tp_rank == 0:
                logger.info(
                    "DSpark draft uses its checkpoint-local embedding and LM head."
                )
        else:
            target_model = self.target_worker.model_runner.model
            lm_head = unwrap_lora_layer(getattr(target_model, "lm_head", None))
            check_dspark_shared_lm_head_usable(lm_head)
            self.draft_model.attach_shared_modules(
                embed_tokens=unwrap_lora_layer(
                    self._resolve_target_embed_tokens(target_model)
                ),
                lm_head=lm_head,
            )
        self._target_hidden_projection_enabled = False

        self._verify_planner = DSparkVerifyPlanner(
            draft_model=self.draft_model,
            gamma=self.gamma,
            model_runner=self.model_runner,
            device=self.device,
            tp_rank=get_parallel().tp_rank,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_sync=self._tp_sync,
        )
        self._top_prob_gate = TopProbGate.from_envs()
        self._confidence_cut = self._build_confidence_cut()
        self._verify_dead_rows = None
        if self._top_prob_gate is not None:
            self._verify_dead_rows = self._init_verify_dead_rows(
                flag="SGLANG_DSPARK_TOP_PROB_GATE",
                description=(
                    "top-probability verify gate on "
                    f"(threshold={self._top_prob_gate.threshold})"
                ),
            )
        if self._confidence_cut is not None:
            self._verify_dead_rows = self._init_confidence_cut()
        if (
            get_parallel().attn_dp_enabled
            and not self._draft_is_moe
            and self._verify_planner.is_compact_mode
            and self._decode_graph_allowed
        ):
            raise ValueError(
                "DSpark dense-draft compact verify under attention DP does not "
                "yet support cuda graph (idle DP groups cannot join the token-keyed "
                "compact graph). Re-run with --disable-cuda-graph (eager is lossless), "
                "or use SGLANG_RAGGED_VERIFY_MODE=static. The dsv4 (MoE) draft supports "
                "cuda graph under DP."
            )
        self._kv_injector = TargetHiddenKvInjector(
            draft_model=self.draft_model,
            draft_model_runner=self.draft_model_runner,
            model_runner=self.model_runner,
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
        )
        self._simulate_acc_len = float(envs.SGLANG_SIMULATE_ACC_LEN.get())
        # The step's simulated correct length, read by the eager and graph accepts.
        self._simulated_correct_len = (
            torch.zeros((1,), dtype=torch.int64, device=self.device)
            if self._simulate_acc_len > 0
            else None
        )
        self._greedy_draft = envs.SGLANG_DSPARK_USE_GREEDY_DRAFT.get()
        self._proposer = DraftBlockProposer(
            draft_model=self.draft_model,
            draft_model_runner=self.draft_model_runner,
            gamma=self.gamma,
            mask_token_id=self._mask_token_id,
            draft_block_spec_info=self._draft_block_spec_info,
            tp_sync=self._tp_sync,
            random_seed=target_worker.random_seed,
            greedy_draft=self._greedy_draft,
            dp_moe_sync=self._draft_is_moe and get_parallel().attn_dp_enabled,
            record_top_prob=self._top_prob_gate is not None,
        )
        self._verify_epilogue = None
        target_is_dsv41 = (
            getattr(
                self.target_worker.model_runner.model_config.hf_text_config,
                "model_type",
                None,
            )
            == "deepseek_v41"
        )
        # A narrowed verify gather may flag its forward, whose in-graph epilogue would commit draft KV from wrong hidden states.
        static_epilogue_supported = (
            target_is_dsv41
            and self._verify_planner.mode_value == "static"
            and self._draft_is_moe
            and not get_parallel().attn_dp_enabled
            and get_parallel().pp_size == 1
            and not target_gather_is_narrow(self.target_worker.model_runner)
        )
        # ROCm (V4.1 target only): inside a HIP graph the accept-site TP broadcasts
        # need the group's pynccl communicator
        if (
            (self._verify_planner.is_compact_mode or static_epilogue_supported)
            and self._decode_graph_allowed
            and (is_cuda() or (is_cuda_alike() and target_is_dsv41))
        ):
            self._verify_epilogue = DsparkVerifyEpilogue(
                max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
                verify_num_draft_tokens=self.verify_num_draft_tokens,
                device=self.device,
                tp_sync=self._tp_sync,
                fused_argmax=target_is_dsv41,
                simulated_correct_len=self._simulated_correct_len,
                simulate_fold=_is_hip and envs.SGLANG_DSPARK_SIMULATE_FOLD.get(),
                # The cut and the top-probability gate both drive dead rows; they never run together.
                static_cutoff=self._verify_dead_rows is not None,
                commit_ctx=CommitInjectCtx(
                    draft_model=self.draft_model,
                    block_pos_offsets=self._block_pos_offsets,
                    resolve_pool=lambda: self.draft_model_runner.token_to_kv_pool,
                    resolve_req_to_token=lambda: (
                        self.model_runner.req_to_token_pool.req_to_token
                    ),
                    kv_injector=self._kv_injector,
                ),
            )
            self.model_runner.capture_tail_hooks.append(
                self._verify_epilogue.capture_hook
            )

        self._simulate_acc_greedy = (
            _is_hip
            and self._simulate_acc_len > 0
            and envs.SGLANG_SIMULATE_ACC_GREEDY.get()
        )
        if (
            self._simulate_acc_len > 0
            and self._simulate_acc_len != 1.0
            and not self._verify_planner.is_verify_all
        ):
            raise ValueError(
                "SGLANG_SIMULATE_ACC_LEN>1.0 with DSpark requires a verify-all "
                "schedule (SGLANG_RAGGED_VERIFY_MODE=static, or =compact with the "
                "uninitialized/flat SPS table): a constant simulated correct_len>0 "
                "can exceed a trimmed request's verify budget (cap-accept, or "
                "compact with a profiled SPS table) and break the cutoff/cap "
                "accounting. SGLANG_SIMULATE_ACC_LEN=1.0 yields correct_len=0 "
                "(commit is the bonus token only), which stays within every verify "
                "budget and is safe in any mode. Got mode="
                f"{self._verify_planner.mode_value!r}, simulate_acc_len="
                f"{self._simulate_acc_len}."
            )

        self._verify_executor = TargetVerifyExecutor(
            target_worker=self.target_worker,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
            kv_injector=self._kv_injector,
            tp_sync=self._tp_sync,
            verify_epilogue=self._verify_epilogue,
            simulate_acc_len=self._simulate_acc_len,
            simulated_correct_len=self._simulated_correct_len,
            block_verification=get_spec().speculative_use_block_verification,
        )

        self._forced_budget_frac: Optional[float] = None
        self._need_mamba_verify_commit = False

        self._observers = DsparkStepObservers(
            planner=self._verify_planner,
            gamma=self.gamma,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            tp_rank=get_parallel().tp_rank,
            device=self.device,
            simulate_acc_len=self._simulate_acc_len,
            confidence_cut=self._confidence_cut is not None,
        )
        self._draft_top_prob_log = get_draft_top_prob_log()
        self._init_training_capture()

        if self._is_pd_prefill and not self._draft_is_moe:
            self.draft_model.prune_to_ctx_kv_injection()

        # SGLANG_DEBUG_PREFILL_PEAK_LOG: wraps the prefill's calls once, here; off, nothing is wrapped.
        maybe_install_prefill_peak_log(self)
        # SGLANG_OPT_EMPTY_CACHE_ON_LARGER_PREFILL, likewise; outside the log, so its "before" follows the release.
        maybe_install_larger_prefill_release(self)

    def _init_verify_dead_rows(self, *, flag: str, description: str) -> VerifyDeadRows:
        """Refuse a launch a bs-1 verify cut (``flag``) cannot serve, and point the target's EXL3 MoE at its dead
        rows."""
        refusals = []
        if self._verify_planner.mode_value != "static":
            refusals.append(f"SGLANG_RAGGED_VERIFY_MODE={self._verify_planner.mode_value} (needs static)")
        if get_parallel().tp_size != 1:
            # The top probability is one rank's softmax over its own logits.
            refusals.append(f"tp_size={get_parallel().tp_size} (needs 1)")
        if get_parallel().attn_dp_enabled:
            refusals.append("--enable-dp-attention")
        if float(envs.SGLANG_SIMULATE_ACC_LEN.get()) > 0:
            refusals.append("SGLANG_SIMULATE_ACC_LEN")
        if refusals:
            raise ValueError(
                f"{flag} is unsupported with " + ", ".join(refusals)
                + "; unset it (0) to verify every draft."
            )
        # One request's verify rows: a cut applies at bs 1 only (dspark_top_prob_gate.py).
        dead_rows = VerifyDeadRows(
            max_rows=self.verify_num_draft_tokens, device=self.device
        )
        attached = attach_verify_dead_rows(self.model_runner.model, dead_rows)
        if get_parallel().tp_rank == 0:
            logger.info(
                "DSpark %s: %d EXL3 MoE layers route no experts for cut drafts.",
                description,
                attached,
            )
        return dead_rows

    def _init_training_capture(self) -> None:
        """Build the training-capture recorder and tap the target's sample; with capture off, do neither."""
        if not envs.SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_DIR.get():
            return
        model_config = self.target_worker.model_runner.model_config
        parallel = get_parallel()
        # Only the DeepSeek-V4 draft has a window to read; the builder refuses any other draft.
        window = (
            self.draft_model.stages[0].self_attn.window_size
            if self._draft_is_moe
            else 0
        )
        # The planner has loaded any STS file by now; without one the head holds a scalar 1.0.
        head = self.draft_model.confidence_head
        sts_temperatures = (
            None
            if head is None
            else tuple(head.sts_temperatures.expand(self.gamma).tolist())
        )
        self._training_capture = build_training_capture(
            # Unset here means the memory pool picks the limit later, so it is not known to be 1.
            max_running_requests=get_schedule().max_running_requests or sys.maxsize,
            draft_is_deepseek_v4=self._draft_is_moe,
            tp_size=parallel.tp_size,
            pp_size=parallel.pp_size,
            dp_size=parallel.dp_size,
            verify_mode=self._verify_planner.mode_value,
            disaggregation_mode=get_disagg().disaggregation_mode,
            greedy_draft=self._greedy_draft,
            simulate_acc_len=self._simulate_acc_len,
            vocab_size=model_config.vocab_size,
            window=window,
            block_size=self.gamma,
            target_layer_ids=tuple(
                self.model_runner.spec_aux_config.dflash_target_layer_ids
            ),
            values_per_layer=model_config.hidden_size,
            target_path=model_config.model_path,
            draft_path=self.draft_model_runner.model_config.model_path,
            sts_temperatures=sts_temperatures,
        )
        if self._training_capture is None:
            return
        self.model_runner.sample = self._training_capture.wrap_target_sample(
            self.model_runner.sample
        )
        self.notes_prefill_finish = True

    def _build_confidence_cut(self) -> Optional[ConfidenceCut]:
        """The configured confidence cut, or None. STS collection (SGLANG_DSPARK_STS_COLLECT_PATH) builds the head
        under the cut's flag but verifies every row: its labels are the target's argmax over all of them, and a cut
        row's logits are not valid."""
        if envs.SGLANG_DSPARK_STS_COLLECT_PATH.get():
            if envs.SGLANG_DSPARK_CONFIDENCE_CUT.get() and get_parallel().tp_rank == 0:
                logger.info(
                    "DSpark confidence cut off for STS collection (SGLANG_DSPARK_STS_COLLECT_PATH): "
                    "every verify covers all %d rows.",
                    self.verify_num_draft_tokens,
                )
            return None
        return ConfidenceCut.from_envs(gamma=self.gamma, device=self.device)

    def _init_confidence_cut(self) -> VerifyDeadRows:
        """Refuse a launch the confidence-head verify cut cannot serve, and attach its dead rows."""
        if self._top_prob_gate is not None:
            raise ValueError(
                "SGLANG_DSPARK_CONFIDENCE_CUT and SGLANG_DSPARK_TOP_PROB_GATE both cut the verify; set only one."
            )
        if getattr(self.draft_model, "confidence_head", None) is None:
            raise ValueError(
                "SGLANG_DSPARK_CONFIDENCE_CUT needs the draft's confidence head, but the draft model built none "
                "(a checkpoint without confidence_head weights, or a draft model that does not build the head "
                "under SGLANG_RAGGED_VERIFY_MODE=static)."
            )
        return self._init_verify_dead_rows(
            flag="SGLANG_DSPARK_CONFIDENCE_CUT", description="confidence-head verify cut on"
        )

    def _gate_verify_lens(
        self, *, bs: int, sampling_info, draft_block
    ) -> Optional[torch.Tensor]:
        """This step's [bs] verify lengths under the top-probability gate, or None when every draft is verified."""
        if (
            self._top_prob_gate is None
            or draft_block.top_probs is None
            or not self._top_prob_gate.applies(bs=bs, sampling_info=sampling_info)
        ):
            return None
        return self._top_prob_gate.verify_lens(draft_block.top_probs)

    def _cut_confidence(
        self, confidence: Optional[torch.Tensor], *, bs: int, sampling_info
    ) -> Optional[torch.Tensor]:
        """The confidences the cut and its stats read: a sampled verify's re-tempered to the sampled STS file, and
        either raised by the online refit; the head's where the cut does not apply."""
        if (
            self._confidence_cut is None
            or confidence is None
            or not self._confidence_cut.applies(bs=bs, sampling_info=sampling_info)
        ):
            return confidence
        return self._confidence_cut.cut_confidence(
            confidence,
            sampled=sampling_info is not None and not sampling_info.is_all_greedy,
        )

    def _cut_verify_lens(
        self, *, bs: int, sampling_info, confidence: Optional[torch.Tensor], reqs
    ) -> Optional[torch.Tensor]:
        """This step's [bs] verify lengths under the confidence cut (forced widths while it calibrates T(w)), or
        None when every draft is verified, as before the calibration gate opens."""
        cut = self._confidence_cut
        if (
            cut is None
            or cut.disabled
            or confidence is None
            or not cut.applies(bs=bs, sampling_info=sampling_info)
        ):
            return None
        if not cut.calibrated and not cut.admit_calibration(
            self._confidence_cut_gate(reqs)
        ):
            return None
        return cut.verify_lens(
            confidence,
            sampled=sampling_info is not None and not sampling_info.is_all_greedy,
        )

    @staticmethod
    def _confidence_cut_gate(reqs) -> CalibrationGate:
        """The T(w) calibration gate from host-side state only: no device read on the verify path."""
        return CalibrationGate(
            engine_ready=triton_load_watch.serving_started(),
            copy_engine=ram_miss_copy_engine_state(),
            serving_request=all(is_serving_rid(req.rid) for req in reqs),
        )

    def _resolve_target_embed_tokens(self, target_model):
        if hasattr(target_model, "get_input_embeddings"):
            return target_model.get_input_embeddings()
        return target_model.model.get_input_embeddings()

    @property
    def carries_confidence(self) -> bool:
        return self._hosts_draft and self._verify_planner.carries_confidence

    @property
    def spec_v2_attn_backends(self) -> tuple:
        if not self._hosts_draft:
            return super().spec_v2_attn_backends
        return (
            self._target_worker.model_runner.attn_backend,
            self.draft_model_runner.attn_backend,
        )

    def __getattr__(self, name):
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    def _draft_context(self):
        return draft_tp_context(self._draft_dp_context_enabled)

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        if not self._hosts_draft:
            return
        self._draft_worker.alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )

    def init_attention_backends(self):
        if not self._hosts_draft:
            return
        with draft_pp_context(), self._draft_context():
            self._draft_worker.init_attention_backends()
        self._target_hidden_projection_enabled = _configure_target_hidden_projection(
            target_model=self.target_worker.model_runner.model,
            draft_model=self.draft_model,
            is_deepseek_v4_draft=self._draft_is_moe,
        )
        # Capture is refused here rather than at construction: projection is not known until now.
        if self._training_capture is not None and self._target_hidden_projection_enabled:
            raise launch_refusal(["target features are projected"])
        if self._target_hidden_projection_enabled and get_parallel().tp_rank == 0:
            logger.info(
                "DSpark prefill target-hidden projection runs before "
                "sequence-parallel gather."
            )
        self._need_mamba_verify_commit = mambaish_config(
            self.model_runner.model_config
        ) is not None and hasattr(
            self.model_runner.attn_backend,
            "update_mamba_state_after_mtp_verify",
        )


    def init_cuda_graphs(self):
        if not self._hosts_draft:
            return
        # An EXL3 draft captures its decode graphs through its graph-safe MoE (prepare_dspark_draft_graph) unless
        # SGLANG_EXPERT_STREAM_DISABLE_DRAFT_GRAPH keeps it eager; the target keeps its decode graph either way.
        capture_decode_cuda_graph = self._decode_graph_allowed and draft_graph_allowed(self.draft_model)
        available_mem = self._tp_sync.available_memory_gb(
            SpecTpSyncSite.DSPARK_MEM,
            self.device,
            self.gpu_id,
            group=self._draft_graph_group,
        )
        if is_cuda_alike() and capture_decode_cuda_graph:
            if available_mem < 1.0:
                capture_decode_cuda_graph = False
                logger.warning(
                    "Disable DSpark draft cuda graph because only %.2f GB GPU "
                    "memory is available after target backend initialization.",
                    available_mem,
                )
        if draft_runs_exl3(self.draft_model):
            # The draft MoE runs its graph-safe path eagerly too, so an uncaptured EXL3 draft is prepared as well.
            from sglang.srt.layers.quantization.exl3.draft_moe import prepare_dspark_draft_graph

            prepared = prepare_dspark_draft_graph(self.draft_model)
            if get_parallel().tp_rank == 0:
                logger.info(
                    "DSpark: EXL3 draft graphs %s (%d draft MoE layers prepared)",
                    "on" if capture_decode_cuda_graph else "off, eager",
                    prepared,
                )
        with draft_pp_context(), self._draft_context():
            if capture_decode_cuda_graph:
                # Keep the draft model graph enabled when folded proposal is
                # disabled, but do not capture the proposal head as a tail
                # hook. The proposer will compute base logits and the Markov
                # block eagerly from the graph's hidden states instead. Apart
                # from being the intended precision fallback, skipping the
                # unused hook avoids paying for two proposal computations.
                # Built and hooked once: the startup hot-cache calibration's trial capture
                # (SGLANG_EXPERT_STREAM_ENABLE_HOT_CALIBRATION) calls this before the real one,
                # which must reuse the same sampler and hook, not capture a second pair.
                if envs.SGLANG_DSPARK_FOLDED_PROPOSAL.get() and not self._draft_sampler_built:
                    self._draft_sampler_built = True
                    self._draft_sampler = self._maybe_build_draft_sampler()
                    if self._draft_sampler is not None:
                        self.draft_model_runner.capture_tail_hooks.append(
                            make_draft_sampler_capture_hook(self._draft_sampler)
                        )
                self._proposer.attach_draft_sampler(self._draft_sampler)
            self._draft_worker.init_cuda_graphs(
                capture_decode_cuda_graph=capture_decode_cuda_graph
            )

    def _maybe_build_draft_sampler(self):
        return maybe_build_draft_sampler(
            draft_model=self.draft_model,
            gamma=self.gamma,
            max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
            device=self.device,
            tp_rank=self._target_tp_rank,
            noise=self._proposer.noise,
            greedy_draft=self._greedy_draft,
            tp_sync=self._tp_sync,
            out=(
                self._verify_epilogue.draft_tokens_buf
                if self._verify_epilogue is not None
                else None
            ),
            record_top_prob=self._top_prob_gate is not None,
        )

    def clear_cache_pool(self):
        pass

    def set_dspark_forced_budget_frac(self, frac: Optional[float]) -> None:
        if not self._hosts_draft:
            return
        self._forced_budget_frac = frac
        self._verify_planner.set_forced_budget_frac(frac)

    def dump_info_records(self) -> Optional[dict]:
        if not self._hosts_draft:
            return None
        return self._observers.dump_info_records()

    def clear_info_records(self) -> None:
        if not self._hosts_draft:
            return
        self._observers.clear_info_records()

    def block_accept_estimate_log_suffix(self) -> Optional[str]:
        if not self._hosts_draft:
            return None
        return self._observers.block_accept_estimate_log_suffix()

    def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
        if not self._hosts_draft:
            return
        self._observers.note_request_finished(rid=rid, natural_stop=natural_stop)
        if self._training_capture is not None:
            self._training_capture.finish_request(rid=rid)

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        """Report this step's accepted tokens to the target's hot cache.

        Mirrors ``EagleWorkerV2.on_verify_complete_cpu``
        (eagle_worker_v2.py:1638); see ``commit_accept_to_hot_cache`` above
        for the exact semantics and the known double-VERIFY interaction with
        DSpark's own draft-block forward.
        """
        commit_accept_to_hot_cache(
            getattr(self.model_runner, "expert_hot_cache_manager", None),
            num_correct_drafts_per_req,
        )
        if self._training_capture is not None:
            self._training_capture.settle_verify(
                num_correct_drafts_per_req=num_correct_drafts_per_req
            )

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        *,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> GenerationBatchResult:
        if not self._hosts_draft:
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            return batch_output
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            if batch.is_extend_in_batch and self.enable_dp_spec_prefill_coordination:
                plan = DPSpecPrefillCoordinationPlan(
                    *batch.dp_spec_prefill_coordination_metadata,
                    draft_width=self._proposer.query_token_num,
                    verify_width=self.verify_num_draft_tokens,
                )
                if plan.heterogeneous:
                    return self._forward_dp_spec_prefill_coordination(
                        batch, plan, on_publish, grammar_barrier, pp_proxy_tensors
                    )
            self._verify_planner.note_non_decode_step()
            self._observers.note_prefill_step()
            return self._forward_prefill(batch, on_publish, pp_proxy_tensors)

        return self._forward_decode(batch, on_publish, grammar_barrier)

    def _forward_dp_spec_prefill_coordination(
        self, batch, plan, on_publish, grammar_barrier, pp_proxy_tensors
    ):
        """Pair local prefill with peer verification after the shared draft pass."""
        if not batch.forward_mode.is_extend():
            return self._forward_decode(
                batch, on_publish, grammar_barrier, coordination_plan=plan
            )

        rank = get_parallel().attn_dp_rank
        target_local_only = len(batch.global_num_tokens) == 1
        plan.apply(
            batch,
            "draft",
            rank,
            local_only=target_local_only or self._draft_dp_context_enabled,
        )
        with self._draft_context():
            self._proposer.run_idle_participation(batch)
        plan.apply(batch, "target", rank, local_only=target_local_only)
        self._verify_planner.note_non_decode_step()
        self._observers.note_prefill_step()
        return self._forward_prefill(batch, on_publish, pp_proxy_tensors)

    def advance_layer_major_prefill(self, batch: ScheduleBatch, should_pause) -> bool:
        """A slice of the target's layer-major pass; ``_forward_prefill`` runs its
        final forward and injects the hidden states captured on the way."""
        self._verify_planner.note_non_decode_step()
        self._observers.note_prefill_step()
        return self.target_worker.advance_layer_major_prefill(
            batch, should_pause, capture_hidden_mode=CaptureHiddenMode.FULL
        )

    def _forward_prefill(
        self,
        batch: ScheduleBatch,
        on_publish,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_idle():
            if get_parallel().attn_dp_enabled:
                self.target_worker.forward_batch_generation(
                    batch, capture_hidden_mode=CaptureHiddenMode.FULL
                )
            return self._decode_idle_result(on_publish=on_publish)

        if self._training_capture is not None:
            self._training_capture.begin_prefill(
                reqs=batch.reqs,
                sampling_info=batch.sampling_info,
                has_grammar=batch.has_grammar,
                prefix_lens=batch.prefix_lens,
                extend_lens=batch.extend_lens,
            )
        batch_output = self.target_worker.forward_batch_generation(
            batch,
            pp_proxy_tensors=pp_proxy_tensors,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            return_kv_loc_plan=True,
        )
        # BCG replay skips model-side Python, so re-evaluate the same pure predicate.
        target_hidden_is_projected = (
            self._target_hidden_projection_enabled
            and self.target_worker.model_runner.model.should_project_dspark_target_hidden(
                forward_mode=batch.forward_mode,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
        )
        logits_output = batch_output.logits_output
        next_token_ids = batch_output.next_token_ids
        self._tp_sync.sync(SpecTpSyncSite.DSPARK_TARGET, next_token_ids)
        new_seq_lens = batch.seq_lens
        batch_output.new_seq_lens = new_seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)

        if logits_output.hidden_states is None:
            raise RuntimeError(
                "DSpark requires target aux hidden capture for prefill, but got None. "
                "Make sure the target model has DFlash layers-to-capture configured."
            )
        if batch.extend_lens is None or batch.prefix_lens is None:
            raise RuntimeError(
                "DSpark expected extend_lens / prefix_lens in extend mode, got None."
            )
        if batch.out_cache_loc is None:
            raise RuntimeError("DSpark prefill expected out_cache_loc, but got None.")

        # Must inject before prefill returns: the scheduler may update radix
        # afterward, invalidating out_cache_loc.
        device = next_token_ids.device
        pin_memory = is_pin_memory_available(device)
        ctx_lens = torch.tensor(
            batch.extend_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        draft_seq_lens = torch.tensor(
            batch.prefix_lens, dtype=torch.int32, pin_memory=pin_memory
        ).to(device, non_blocking=True)
        positions, _ = compute_position(
            self.model_runner.prefill_attention_backend_str,
            draft_seq_lens,
            ctx_lens,
            int(sum(batch.extend_lens)),
        )
        # A SWA ring is keyed by (draft req slot, position); thread the per-token
        # state_slot + the req's final position so the injector keeps only the
        # last SWA window (older prefill tokens share a ring slot and would race).
        state_slot = final_pos = None
        if self._kv_injector.swa_ring_size is not None:
            repeats = ctx_lens.to(torch.int64)
            num_tokens = sum(batch.extend_lens)
            state_slot = torch.repeat_interleave(
                batch.req_pool_indices.to(device=device, dtype=torch.int64),
                repeats,
                output_size=num_tokens,
            )
            final_pos = torch.repeat_interleave(
                (draft_seq_lens + ctx_lens - 1).to(torch.int64),
                repeats,
                output_size=num_tokens,
            )
        draft_pool = self._kv_injector.draft_model_runner.token_to_kv_pool
        if getattr(draft_pool, "swa_req_ring_valid_from", None) is not None:
            # A newly placed request's ring holds nothing below its cached prefix.
            placed = [i for i, reset in enumerate(batch.encoder_swa_reset) if reset]
            if placed:
                draft_pool.reset_swa_req_ring(
                    batch.req_pool_indices[placed],
                    torch.tensor(
                        [batch.prefix_lens[i] for i in placed],
                        dtype=torch.int64,
                        device=device,
                    ),
                )
        # The draft KV goes to the slots the target prefill just wrote.
        cache_loc = self._kv_injector.ids_for(batch_output.kv_loc_plan)
        batch_output.kv_loc_plan = None
        token_indices = logits_output.hidden_states_token_indices
        if token_indices is not None:
            cache_loc = cache_loc[token_indices]
            positions = positions[token_indices]
            if state_slot is not None:
                state_slot = state_slot[token_indices]
                final_pos = final_pos[token_indices]
        self._kv_injector.inject_target_hidden(
            target_hidden=logits_output.hidden_states,
            cache_loc=cache_loc,
            positions=positions,
            state_slot=state_slot,
            final_pos=final_pos,
            target_hidden_is_projected=target_hidden_is_projected,
        )
        if self._training_capture is not None:
            self._training_capture.take_prefill_rows(
                hidden_states=logits_output.hidden_states,
                positions=positions,
                target_hidden_is_projected=target_hidden_is_projected,
            )
        # Avoid copying large hidden-state buffers to CPU in overlap scheduling.
        logits_output.hidden_states = None
        logits_output.hidden_states_token_indices = None

        batch_output.next_draft_input = make_next_draft_input(
            bonus_tokens=next_token_ids,
            new_seq_lens=new_seq_lens,
        )
        return batch_output

    def _idle_verify_ragged_layout(self, batch: ScheduleBatch):
        if batch.global_num_tokens is None or not self._verify_planner.is_compact_mode:
            return None
        global_bs = max(batch.global_num_tokens)
        if global_bs <= 0:
            return None
        return idle_ragged_layout(
            tier_num_reqs=global_bs,
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
            device=self.device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            model_runner=self.model_runner,
        )

    def _dp_verify_tier_num_tokens(self, batch: ScheduleBatch) -> Optional[int]:
        if not (
            self._draft_is_moe
            and get_parallel().attn_dp_enabled
            and batch.global_num_tokens is not None
            and self._verify_planner.is_compact_mode
        ):
            return None
        return dp_global_verify_tier_num_tokens(
            global_tier_num_tokens=batch.global_spec_verify_tier_num_tokens
        )

    def _decode_idle_result(
        self,
        *,
        on_publish,
    ) -> GenerationBatchResult:
        next_draft_input = make_next_draft_input(
            bonus_tokens=torch.empty((0,), device=self.device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=self.device, dtype=torch.int64),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            block_accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            can_run_cuda_graph=False,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _forward_decode(
        self,
        batch: ScheduleBatch,
        on_publish,
        grammar_barrier=None,
        coordination_plan=None,
    ) -> GenerationBatchResult:
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError(
                "DSpark spec-v2 expected DFlashDraftInputV2 state on the running batch."
            )

        global_num_reqs = (
            max(batch.global_num_tokens)
            if self._draft_is_moe
            and get_parallel().attn_dp_enabled
            and batch.global_num_tokens is not None
            else None
        )
        if coordination_plan is not None:
            rank = get_parallel().attn_dp_rank
            target_local_only = len(batch.global_num_tokens) == 1
            coordination_plan.apply(
                batch,
                "draft",
                rank,
                local_only=target_local_only or self._draft_dp_context_enabled,
            )

        if batch.forward_mode.is_idle():
            self._observers.note_idle_decode_step()
            if get_parallel().attn_dp_enabled:
                if self._draft_is_moe:
                    self._proposer.run_idle_participation(batch)
                if coordination_plan is not None:
                    coordination_plan.apply(
                        batch, "target", rank, local_only=target_local_only
                    )
                self._verify_executor.run_idle_participation(
                    batch=batch, idle_layout=self._idle_verify_ragged_layout(batch)
                )
            return self._decode_idle_result(on_publish=on_publish)

        batch.seq_lens.record_stream(
            torch.get_device_module(self.device).current_stream()
        )
        bs = len(batch.seq_lens)
        device = self.device
        prefix_lens = batch.seq_lens

        self._observers.begin_step()

        target_model = self.target_worker.model_runner.model
        verify_window = alloc_verify_window(
            batch=batch,
            bs=bs,
            device=device,
            verify_num_draft_tokens=self.verify_num_draft_tokens,
            block_pos_offsets=self._block_pos_offsets,
            model_runner=self.model_runner,
            seq_lens_cpu=(
                batch.seq_lens_cpu
                if batch.seq_lens_cpu is not None
                else draft_input.nxt_kv_lens_cpu
            ),
        )

        sampling_info = batch.sampling_info
        # Simulated acceptance overrides correct_len, so only the bonus token needs the
        # request's temperature: draft + accept run greedy, the bonus is still sampled.
        simulate_bonus_sampling_info = None
        if (
            self._simulate_acc_greedy
            and sampling_info is not None
            and not sampling_info.is_all_greedy
            and not batch.has_grammar
            and verify_logits_adjustments_are_noop(sampling_info)
            and not sampling_info.need_top_p_sampling
            and not sampling_info.need_top_k_sampling
            and not sampling_info.need_min_p_sampling
        ):
            simulate_bonus_sampling_info = sampling_info
            sampling_info = None
        if self._confidence_cut is not None:
            # Opens the draft ms bracket the T(w) calibration's timed verify closes (one event until T(w) freezes).
            self._confidence_cut.begin_draft()
        with self._draft_context(), self._observers.segment(InfoSegment.DRAFT):
            proposal = self._proposer.propose(
                batch=batch,
                draft_input=draft_input,
                verify_window=verify_window,
                bs=bs,
                device=device,
                target_model=target_model,
                sampling_info=sampling_info,
            )
        draft_block_ids = proposal.draft_block_ids
        draft_block = proposal.draft_block
        draft_tokens = draft_block.draft_tokens
        if coordination_plan is not None:
            coordination_plan.apply(batch, "target", rank, local_only=target_local_only)
        gate_verify_lens = self._gate_verify_lens(
            bs=bs, sampling_info=sampling_info, draft_block=draft_block
        )
        draft_probs = None
        if self._draft_top_prob_log is not None:
            # Before the verify: the draft graph's output hidden states are only live until then.
            with self._draft_context():
                draft_probs = draft_top_probs(
                    draft_model=self.draft_model,
                    raw_hidden=proposal.raw_hidden,
                    draft_hidden=proposal.draft_hidden,
                    anchor_tokens=draft_block_ids[:, 0],
                    draft_tokens=draft_tokens,
                )
        # Ahead of _cut_verify_lens: its verify_lens can freeze T(w), and the freezing step's draft is still timed.
        if self._training_capture is not None and (
            self._confidence_cut is None or not self._confidence_cut.draft_timing_open
        ):
            self._training_capture.take_draft_probs(
                reqs=batch.reqs,
                sampling_info=batch.sampling_info,
                has_grammar=batch.has_grammar,
                corrected_logits=draft_block.corrected_logits,
                confidence=proposal.confidence,
            )

        confidence = proposal.confidence
        # The confidence cut reads this step's own confidence, on the device: the folded proposal's confidence_out,
        # or the eager proposal's. Its lengths take the top-probability gate's place (the two never run together).
        # STS collection's head-retraining data: the confidence head's hidden input (the eager proposal's
        # confidence_features, else the draft hidden), copied now because the draft graph's outputs are only live
        # until the verify.
        head_hidden = None
        if self._observers.records_head_hidden:
            tap = (
                proposal.confidence_features
                if proposal.confidence_features is not None
                else proposal.draft_hidden
            )
            head_hidden = None if tap is None else tap.to(torch.float16, copy=True)
        cut_confidence = self._cut_confidence(confidence, bs=bs, sampling_info=sampling_info)
        cut_verify_lens = self._cut_verify_lens(
            bs=bs, sampling_info=sampling_info, confidence=cut_confidence, reqs=batch.reqs
        )
        cut_calibrated = False
        if cut_verify_lens is not None:
            gate_verify_lens = cut_verify_lens
            cut_calibrated = self._confidence_cut.calibrated

        verify_token_budget = self._verify_planner.resolve_verify_token_budget(
            draft_input=draft_input,
            confidence=confidence,
            prefix_lens=prefix_lens,
            req_pool_indices=batch.req_pool_indices,
        )

        layout = self._verify_planner.schedule_layout(
            req_pool_indices=batch.req_pool_indices,
            prefix_lens=prefix_lens,
            device=device,
            confidence=confidence,
            budget=verify_token_budget,
            global_num_reqs=global_num_reqs,
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
        )
        run_compact = self._verify_planner.should_run_compact(layout=layout)

        verify_ids_2d = torch.cat(
            [draft_block_ids[:, :1], draft_tokens], dim=1
        ).contiguous()

        # Must stay ahead of the target verify launch below.
        grammar_tree = (
            GrammarTree.from_linear_chain(verify_ids_2d) if batch.has_grammar else None
        )

        # A live grammar forces the eager path: the folded epilogue accepts inside
        # the cuda graph off its own buffers, where the mask below never lands.
        fold_eligible = (
            self._verify_executor.verify_epilogue is not None
            and proposal.folded
            # The epilogue's in-graph accept is greedy (AcceptGreedy);
            # sampling batches must take the eager accept path even when the
            # draft proposal itself folded.
            and (sampling_info is None or sampling_info.is_all_greedy)
            and verify_logits_adjustments_are_noop(sampling_info)
            # The graph accept is greedy: a sampled simulated bonus stays in the graph
            # only when the epilogue draws it there (SGLANG_DSPARK_SIMULATE_FOLD).
            and (
                simulate_bonus_sampling_info is None
                or self._verify_executor.verify_epilogue.simulate_fold
            )
            and not batch.has_grammar
        )
        self._verify_executor.begin_simulated_step()
        if fold_eligible and self._verify_executor.verify_epilogue.simulate_fold:
            self._verify_executor.verify_epilogue.begin_sim_bonus(
                bs,
                (
                    None
                    if simulate_bonus_sampling_info is None
                    else simulate_bonus_sampling_info.temperatures[:bs]
                ),
            )
        prepare_mamba_track_for_verify(batch)
        with self._observers.segment(InfoSegment.TARGET_VERIFY):
            if run_compact:
                target_verify, hidden_strided = self._verify_executor.run_compact(
                    batch=batch,
                    layout=layout,
                    draft_block_ids=draft_block_ids,
                    draft_tokens=draft_tokens,
                    bs=bs,
                    device=device,
                    sampling_info=sampling_info,
                    verify_window=verify_window,
                    inject_gate=fold_eligible,
                )
            else:
                if (
                    self._verify_epilogue is not None
                    and self._verify_planner.mode_value == "static"
                ):
                    if gate_verify_lens is None:
                        self._verify_epilogue.begin_static_step(bs, fold_eligible)
                    else:
                        self._verify_epilogue.begin_gated_static_step(
                            gate_verify_lens, fold_eligible
                        )
                if gate_verify_lens is not None:
                    if cut_verify_lens is not None:
                        # Times this verify for T(w) while the cut calibrates, the lease-gate wait included.
                        self._confidence_cut.begin_verify()
                    self._verify_dead_rows.set_live_rows(gate_verify_lens)
                try:
                    target_verify = self._verify_executor.run_non_compact(
                        batch=batch,
                        draft_input=draft_input,
                        verify_ids_2d=verify_ids_2d,
                        verify_window=verify_window,
                        sampling_info=sampling_info,
                    )
                    if cut_verify_lens is not None:
                        self._confidence_cut.end_verify()
                finally:
                    if gate_verify_lens is not None:
                        self._verify_dead_rows.clear()
                hidden_strided = None
        logits_output = target_verify.logits_output
        can_run_cuda_graph = target_verify.can_run_cuda_graph
        # After end_verify, so outside the timing bracket, and before the grammar mask writes the logits.
        if self._training_capture is not None:
            self._training_capture.take_target_logits(
                reqs=batch.reqs,
                sampling_info=batch.sampling_info,
                has_grammar=batch.has_grammar,
                next_token_logits=logits_output.next_token_logits,
            )
        if batch.has_grammar:
            # run_compact scatters its rows back to (bs * chain_len), so the mask
            # lines up with the logits on both verify paths.
            grammar_mask = build_grammar_vocab_mask(
                reqs=batch.reqs,
                tree=grammar_tree,
                sampling_info=sampling_info,
                device=logits_output.next_token_logits.device,
                barrier=grammar_barrier,
            )
            if grammar_mask is not None:
                grammar_mask.apply(logits_output.next_token_logits)

        epilogue = self._verify_executor.verify_epilogue
        folded_accept = (
            fold_eligible
            and can_run_cuda_graph
            and (run_compact or self._verify_planner.mode_value == "static")
        )
        accept = self._verify_executor.accept_and_finalize(
            folded_accept=folded_accept,
            bs=bs,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            layout=layout,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            simulate_bonus_sampling_info=simulate_bonus_sampling_info,
            gate_verify_lens=gate_verify_lens,
        )
        if cut_verify_lens is not None:
            # The online refit's sample: a non-blocking copy of this verify's confidences and accept, read later.
            self._confidence_cut.observe_outcome(
                confidence=confidence,
                verify_lens=cut_verify_lens,
                correct_len=accept.correct_len,
                cap_trim_lens=accept.cap_trim_lens,
                sampled=sampling_info is not None and not sampling_info.is_all_greedy,
            )
        self.model_runner.ngram_embedding_manager.update_after_verify(
            verify_ids_2d=verify_ids_2d,
            req_pool_indices=batch.req_pool_indices,
            commit_lens=accept.commit_lens,
        )
        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits_output.next_token_logits,
            draft_input=draft_input,
            draft_token_num=self.verify_num_draft_tokens,
            bs=bs,
            greedy_mask=draft_block.greedy_mask,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                out_tokens=accept.out_tokens,
                commit_lens=accept.commit_lens,
            )
        if batch.return_logprob:
            compute_spec_logprobs(
                batch,
                logits_output,
                accept.out_tokens.reshape(-1),
                chain_stride=self.verify_num_draft_tokens,
            )

        if on_publish is not None:
            if confidence is not None:
                on_publish(accept.new_seq_lens, confidence=confidence)
            else:
                on_publish(accept.new_seq_lens)

        self._commit_target_mamba_states_after_verify(
            batch=batch,
            seq_lens_pre_verify=prefix_lens,
            seq_lens_post_verify=accept.new_seq_lens,
            commit_lens=accept.commit_lens,
        )

        folded_commit = folded_accept and epilogue.folds_commit
        # Consume in this step: every decode graph size shares one aux output,
        # which the next target forward overwrites (resolve_aux_hidden_states_width).
        if not folded_commit:
            self._verify_executor.commit_hidden(
                batch=batch,
                layout=layout,
                hidden_strided=hidden_strided,
                verify_window=verify_window,
                logits_output=logits_output,
                commit_lens=accept.commit_lens,
                bs=bs,
                run_compact=run_compact,
            )
        # Queued within the step: the next target forward overwrites these hidden states.
        if self._training_capture is not None:
            self._training_capture.take_verify(
                reqs=batch.reqs,
                hidden_states=logits_output.hidden_states,
                verify_ids=verify_ids_2d,
                prefix_lens=prefix_lens,
                verify_lens=gate_verify_lens,
                commit_lens=accept.commit_lens,
                out_tokens=accept.out_tokens,
                bonus_tokens=accept.bonus,
            )
        logits_output.hidden_states = None

        self._observers.observe_verify_step(
            forward_ct=int(batch.forward_iter),
            reqs=batch.reqs,
            bs=bs,
            proposal_folded=proposal.folded,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            layout=layout,
            confidence=confidence,
            confidence_raw=proposal.confidence_raw,
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            draft_block=draft_block,
            sampling_info=sampling_info,
            correct_len=accept.correct_len,
            cap_trim_lens=accept.cap_trim_lens,
            bonus=accept.bonus,
            commit_lens=accept.commit_lens,
            verify_token_budget=verify_token_budget,
            req_pool_indices=batch.req_pool_indices,
            verify_tier_num_tokens=int(batch.spec_verify_tier_num_tokens),
            dp_tier_num_tokens=self._dp_verify_tier_num_tokens(batch),
            cut_verify_lens=cut_verify_lens,
            cut_calibrated=cut_calibrated,
            cut_confidence=cut_confidence,
            confidence_hidden=head_hidden,
        )
        if draft_probs is not None:
            self._draft_top_prob_log.record(
                rids=[req.rid for req in batch.reqs],
                probs=draft_probs,
                num_correct_drafts=accept.correct_len,
                gate_verify_lens=gate_verify_lens,
            )

        next_draft_input = make_next_draft_input(
            bonus_tokens=accept.bonus,
            new_seq_lens=accept.new_seq_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.out_tokens.reshape(-1),
            accept_lens=accept.commit_lens,
            block_accept_lens=accept.commit_lens + accept.cap_trim_lens,
            cap_lens=(
                layout.verify_lens.to(torch.int32)
                if layout is not None
                else (
                    gate_verify_lens.to(torch.int32)
                    if gate_verify_lens is not None
                    else None
                )
            ),
            can_run_cuda_graph=can_run_cuda_graph,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=int(self.verify_num_draft_tokens),
            new_seq_lens=accept.new_seq_lens,
        )

    def _commit_target_mamba_states_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Commit the last accepted verify step's KDA/mamba state (chain
        layout: step index = commit_lens - 1) into the persistent caches."""
        if not self._need_mamba_verify_commit:
            return
        # Chain layout only: step index = commit_lens - 1. A tree (topk > 1)
        # layout would need the accept-index mapping the shared spec_utils
        # commit helper does.
        assert get_spec().speculative_eagle_topk in (None, 1)
        attn_backend = self.target_worker.model_runner.attn_backend

        last_correct_step_indices = commit_lens.to(torch.int64) - 1
        mamba_steps_to_track = None
        mamba_track_indices = batch.mamba_track_indices

        if mamba_track_indices is not None:
            mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
            seq_lens_cpu = batch.seq_lens_cpu
            if (
                _is_npu
                and seq_lens_cpu is not None
                and seq_lens_cpu.device.type == "cpu"
                and seq_lens_cpu.ndim == 1
                and seq_lens_cpu.numel() == seq_lens_pre_verify.numel()
                and seq_lens_cpu.dtype in (torch.int32, torch.int64)
            ):
                # Verify restores the CPU prefix lengths before the forward.
                # Acceptance can commit at most this many tokens, so this
                # check needs no device readback. Passing None also avoids
                # the NPU backend's conv-state self-copy for untracked rows.
                if all(
                    seq_len >= 0
                    and seq_len // mamba_track_interval
                    == (seq_len + self.verify_num_draft_tokens) // mamba_track_interval
                    for seq_len in seq_lens_cpu.tolist()
                ):
                    mamba_track_indices = None

        if mamba_track_indices is not None:
            to_track_mask = (
                seq_lens_pre_verify // mamba_track_interval
                != seq_lens_post_verify // mamba_track_interval
            )
            tracking_point = (
                seq_lens_post_verify // mamba_track_interval * mamba_track_interval
            )
            to_track_ith = torch.clamp(tracking_point - seq_lens_pre_verify - 1, min=0)
            can_track_mask = to_track_mask & (
                to_track_ith < commit_lens.to(to_track_ith.dtype)
            )
            mamba_steps_to_track = torch.where(
                can_track_mask,
                to_track_ith.to(torch.int64),
                torch.full_like(to_track_ith, -1, dtype=torch.int64),
            )

        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
            req_pool_indices=batch.req_pool_indices,
        )

    def get_confidence_budget_prepare(self):
        if not self._hosts_draft:
            return None
        return self._verify_planner.confidence_budget_prepare()
