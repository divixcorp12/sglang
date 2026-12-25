"""DFLY's speculative worker: the target runner plus a plain torch draft module."""

import itertools
import json
import logging
import os
import time
from typing import Any

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.layers.moe.expert_engine.config import stream_config
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dfly_components.dfly_config import (
    DFlySpec,
    check_against_target,
)
from sglang.srt.speculative.dfly_components.dfly_context import (
    DFlyTopkCapture,
    gather_dfly_context,
)
from sglang.srt.speculative.dfly_components.dfly_loader import load_dfly_draft
from sglang.srt.speculative.dfly_components.dfly_proposer import DFlyBlockProposer
from sglang.srt.speculative.dfly_components.dfly_routes import (
    record_draft_inputs,
    record_draft_routes,
)
from sglang.srt.speculative.dfly_components.dfly_state import DFlyRequestState
from sglang.srt.speculative.draft_worker_common import build_block_pos_offsets
from sglang.srt.speculative.dspark_components.dspark_draft import (
    make_next_draft_input,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkVerifyPlanner,
    alloc_verify_window,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
)
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
    check_dspark_shared_lm_head_usable,
    commit_accept_to_hot_cache,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyMode
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.srt.utils.common import get_available_gpu_memory

logger = logging.getLogger(__name__)


class _NoDraftKvInjector:
    """DFLY has no draft KV pool to write target hidden states into."""

    swa_ring_size = None

    def inject_target_hidden(self, **kwargs: Any) -> None:
        pass

    def inject_ragged(self, **kwargs: Any) -> None:
        pass


class DFlyWorker(BaseSpecWorker):
    """Reads ``config.json`` under ``server_args.speculative_draft_model_path`` and
    the target's ``model_config.context_len``. Owns no draft runner, KV pool or
    attention backend."""

    def __init__(
        self,
        server_args: Any,
        gpu_id: int,
        nccl_port: int,
        target_worker: Any,
    ) -> None:
        super().__init__()
        self.server_args = server_args
        self._gpu_id = gpu_id
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.device = torch.device(target_worker.device)

        model_config = self.model_runner.model_config
        draft_path = server_args.speculative_draft_model_path
        with open(os.path.join(draft_path, "config.json"), encoding="utf-8") as f:
            self._spec = DFlySpec.from_config(json.load(f))
        check_against_target(self._spec, model_config.hf_text_config)

        target_model = self.model_runner.model
        lm_head = getattr(target_model, "lm_head", None)
        check_dspark_shared_lm_head_usable(lm_head)
        embedding_owner = (
            target_model
            if hasattr(target_model, "get_input_embeddings")
            else target_model.model
        )

        load_start = time.perf_counter()
        expert_path = server_args.speculative_dfly_expert_path
        self._draft_model = load_dfly_draft(
            draft_path, self._spec, self.device, expert_path=expert_path
        )
        self._weight_load_time = time.perf_counter() - load_start
        # Taken before a recorder below wraps them.
        self._exl3_experts = (
            []
            if expert_path is None
            else [layer.ffn.routed_experts for layer in self._draft_model.layers]
        )
        if routes_path := envs.SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH.get():
            record_draft_routes(self._draft_model, routes_path)
        if inputs_dir := envs.SGLANG_DEBUG_DFLY_DRAFT_INPUTS_DIR.get():
            record_draft_inputs(self._draft_model, inputs_dir)
        # Before the shared modules attach: the target accounts for those itself.
        # For the log only: the draft loads after the memory baseline is sampled,
        # so its bytes are not ``preloaded_weights_bytes``.
        draft_weight_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in itertools.chain(
                self._draft_model.parameters(), self._draft_model.buffers()
            )
        )
        self._draft_model.attach_shared_modules(
            embedding_owner.get_input_embeddings(), lm_head
        )

        verify_width = self._spec.block_size
        self.speculative_num_draft_tokens = verify_width
        self._block_pos_offsets = build_block_pos_offsets(
            length=verify_width, device=self.device
        )
        tp_sync = SpecTpSync(get_dp_tp_group())
        self._verify_planner = DSparkVerifyPlanner(
            draft_model=self._draft_model,
            gamma=verify_width - 1,
            model_runner=self.model_runner,
            device=self.device,
            tp_rank=get_parallel().tp_rank,
            verify_num_draft_tokens=verify_width,
            tp_sync=tp_sync,
            ragged_verify_mode=RaggedVerifyMode.STATIC,
        )
        # The executor only calls the injector from commit_hidden and run_compact.
        kv_injector: Any = _NoDraftKvInjector()
        self._verify_executor = TargetVerifyExecutor(
            target_worker=target_worker,
            gamma=verify_width - 1,
            verify_num_draft_tokens=verify_width,
            model_runner=self.model_runner,
            kv_injector=kv_injector,
            tp_sync=tp_sync,
        )

        self._capture = None
        self._state = None
        self._proposer = None
        self._attach_capture()
        logger.info(
            "Initialized DFLY draft: block_size=%d, paired_layers=%s, experts=%s, weights=%.2f GB",
            verify_width,
            self._spec.target_kv_layers,
            "FP4" if expert_path is None else f"EXL3 from {expert_path}",
            draft_weight_bytes / (1 << 30),
        )

    def forward_batch_generation(
        self,
        batch: Any,
        on_publish: Any = None,
        grammar_barrier: Any = None,
        *,
        pp_proxy_tensors: Any = None,
    ) -> Any:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self._forward_prefill(batch, on_publish, pp_proxy_tensors)
        if batch.forward_mode.is_idle():
            return self._decode_idle_result(on_publish)
        return self._forward_decode(batch, on_publish)

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        commit_accept_to_hot_cache(
            getattr(self.model_runner, "expert_hot_cache_manager", None),
            num_correct_drafts_per_req,
        )

    def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
        if self._state is not None:
            self._state.note_request_finished(request_id=rid)

    def _attach_capture(self) -> None:
        """Build what needs the target's attention backend and request pool, once
        both exist. Must run before the target captures its verify graph."""
        backend = getattr(self.model_runner, "attn_backend", None)
        req_to_token_pool = getattr(self.model_runner, "req_to_token_pool", None)
        if self._proposer is not None or backend is None or req_to_token_pool is None:
            return
        num_rows = req_to_token_pool.size
        self._capture = DFlyTopkCapture(
            paired_layer_ids=self._spec.target_kv_layers,
            max_rows=num_rows * self.speculative_num_draft_tokens,
            topk_width=self._spec.index_topk,
            device=self.device,
        )
        self._state = DFlyRequestState(
            # Request rows run 1..size; row 0 is the pool's padding row.
            num_rows=req_to_token_pool.req_to_token.shape[0],
            hidden_size=self._spec.hidden_size,
            num_paired_layers=len(self._spec.target_kv_layers),
            topk_width=self._spec.index_topk,
            hidden_dtype=torch.bfloat16,
            device=self.device,
        )
        self._proposer = DFlyBlockProposer(
            draft_model=self._draft_model,
            state=self._state,
            gather_context=self._read_context,
            context_len=self.model_runner.model_config.context_len,
            random_seed=self.target_worker.random_seed,
            device=self.device,
        )
        backend.dfly_topk_capture = self._capture

    def _read_context(
        self,
        req_pool_indices: torch.Tensor,
        anchors: torch.Tensor,
        topk: torch.Tensor,
        topk_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return gather_dfly_context(
            self.model_runner.token_to_kv_pool,
            self.model_runner.attn_backend,
            req_pool_indices,
            anchors,
            topk,
            topk_lens,
        )

    def init_attention_backends(self) -> None:
        self._attach_capture()

    def init_cuda_graphs(self) -> None:
        """Capture the draft block for the decode batch sizes. The startup hot-cache
        calibration also calls this, for a trial capture it releases."""
        if self._proposer is None or self.device.type != "cuda":
            return
        # Also for an eager draft, whose first request would otherwise wait for it.
        for experts in self._exl3_experts:
            experts.prepare()
        decode = get_exec().graph.cuda_graph_config.decode
        available_gb = get_available_gpu_memory(self.device.type, self._gpu_id)
        if decode.backend == Backend.DISABLED:
            eager_reason = "decode graphs are disabled"
        elif stream_config().draft.disable_graph:
            eager_reason = "SGLANG_EXPERT_STREAM_DISABLE_DRAFT_GRAPH is set"
        elif envs.SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH.get():
            eager_reason = "SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH records the routes on the host"
        elif envs.SGLANG_DEBUG_DFLY_DRAFT_INPUTS_DIR.get():
            eager_reason = "SGLANG_DEBUG_DFLY_DRAFT_INPUTS_DIR records the inputs on the host"
        elif available_gb < 1.0:
            eager_reason = f"only {available_gb:.2f} GB of GPU memory is available"
        else:
            captured = self._proposer.capture_graphs(decode.bs)
            logger.info(
                "DFLY draft graphs captured for batch sizes %s of %s",
                list(captured),
                list(decode.bs),
            )
            return
        logger.info("DFLY draft runs eagerly: %s", eager_reason)

    def release_cuda_graphs(self) -> None:
        if self._proposer is not None:
            self._proposer.release_graphs()

    @property
    def weight_load_time(self) -> float:
        return self._weight_load_time

    def get_confidence_budget_prepare(self) -> Any:
        return self._verify_planner.confidence_budget_prepare()

    def advance_layer_major_prefill(self, batch: Any, should_pause: Any) -> bool:
        return self.target_worker.advance_layer_major_prefill(batch, should_pause)

    def _forward_prefill(
        self, batch: Any, on_publish: Any, pp_proxy_tensors: Any
    ) -> GenerationBatchResult:
        batch_output = self.target_worker.forward_batch_generation(
            batch, pp_proxy_tensors=pp_proxy_tensors
        )
        batch_output.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(batch_output.new_seq_lens)
        batch_output.next_draft_input = make_next_draft_input(
            bonus_tokens=batch_output.next_token_ids,
            new_seq_lens=batch_output.new_seq_lens,
        )
        return batch_output

    def _decode_idle_result(self, on_publish: Any) -> GenerationBatchResult:
        empty_tokens = torch.empty((0,), dtype=torch.int64, device=self.device)
        next_draft_input = make_next_draft_input(
            bonus_tokens=empty_tokens, new_seq_lens=empty_tokens
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=empty_tokens,
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            block_accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            can_run_cuda_graph=False,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _forward_decode(self, batch: Any, on_publish: Any) -> GenerationBatchResult:
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input = batch.spec_info
        assert self._proposer is not None, "DFLY has no attention backend yet"
        if batch.seq_lens.is_cuda:
            batch.seq_lens.record_stream(torch.cuda.current_stream())
        bs = len(batch.seq_lens)
        prefix_lens = batch.seq_lens
        sampling_info = batch.sampling_info
        verify_width = self.speculative_num_draft_tokens

        verify_window = alloc_verify_window(
            batch=batch,
            bs=bs,
            device=self.device,
            verify_num_draft_tokens=verify_width,
            block_pos_offsets=self._block_pos_offsets,
            model_runner=self.model_runner,
            seq_lens_cpu=(
                batch.seq_lens_cpu
                if batch.seq_lens_cpu is not None
                else draft_input.nxt_kv_lens_cpu
            ),
        )
        proposal = self._proposer.propose(
            batch=batch,
            draft_input=draft_input,
            verify_window=verify_window,
            bs=bs,
            device=self.device,
            sampling_info=sampling_info,
        )
        draft_block = proposal.draft_block
        verify_ids_2d = torch.cat(
            [proposal.draft_block_ids[:, :1], draft_block.draft_tokens], dim=1
        ).contiguous()

        target_verify = self._verify_executor.run_non_compact(
            batch=batch,
            draft_input=draft_input,
            verify_ids_2d=verify_ids_2d,
            verify_window=verify_window,
            sampling_info=sampling_info,
            attempt_capture=self._capture,
        )
        logits_output: Any = target_verify.logits_output
        accept = self._verify_executor.accept_and_finalize(
            folded_accept=False,
            bs=bs,
            verify_ids_2d=verify_ids_2d,
            target_logits=logits_output.next_token_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            layout=None,
            prefix_lens=prefix_lens,
            draft_tokens=draft_block.draft_tokens,
            gate_verify_lens=proposal.verify_lens,
        )
        self._publish_state(
            batch=batch,
            completion=target_verify.completion,
            prefix_lens=prefix_lens,
            accept=accept,
        )
        logits_output.hidden_states = None

        self.model_runner.ngram_embedding_manager.update_after_verify(
            verify_ids_2d=verify_ids_2d,
            req_pool_indices=batch.req_pool_indices,
            commit_lens=accept.commit_lens,
        )
        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits_output.next_token_logits,
            draft_input=draft_input,
            draft_token_num=verify_width,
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
                chain_stride=verify_width,
            )
        if on_publish is not None:
            on_publish(accept.new_seq_lens)

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.out_tokens.reshape(-1),
            accept_lens=accept.commit_lens,
            block_accept_lens=accept.commit_lens + accept.cap_trim_lens,
            can_run_cuda_graph=target_verify.can_run_cuda_graph,
            next_draft_input=make_next_draft_input(
                bonus_tokens=accept.bonus,
                new_seq_lens=accept.new_seq_lens,
            ),
            speculative_num_draft_tokens=verify_width,
            new_seq_lens=accept.new_seq_lens,
        )

    def _publish_state(
        self, *, batch: Any, completion: Any, prefix_lens: torch.Tensor, accept: Any
    ) -> None:
        """Save each request's last committed verify row, ``correct_len``, before
        the next verify reuses the buffers ``completion`` points into."""
        rows, anchors, correct_lens, new_anchors = torch.stack(
            [
                batch.req_pool_indices.long(),
                prefix_lens.long(),
                accept.correct_len.long(),
                accept.new_seq_lens.long(),
            ]
        ).tolist()
        assert self._state is not None and self._capture is not None
        self._state.publish(
            rows=rows,
            request_ids=[req.rid for req in batch.reqs],
            anchors=anchors,
            new_anchors=new_anchors,
            capture_rows=[
                block_rows[correct_len]
                for block_rows, correct_len in zip(
                    completion.capture_rows, correct_lens, strict=True
                )
            ],
            target_hidden=completion.target_hidden.to(self._state.target_hidden.dtype),
            topk=self._capture.topk,
            topk_lens=self._capture.topk_lens,
        )

