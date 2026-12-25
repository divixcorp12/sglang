"""Draft proposal for one DFLY decode step."""

from typing import Any, Callable, Optional, Sequence

import torch

from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
from sglang.srt.speculative.dfly_components.dfly_graph import (
    DFlyDraftGraphs,
    DFlyDraftInputs,
)
from sglang.srt.speculative.dfly_components.dfly_state import DFlyRequestState
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockResult,
    DraftNoise,
    DraftProposal,
    draft_noise_key,
    resolve_draft_params,
)

# (req_pool_indices, anchors, topk, topk_lens) -> (keys, mask); see gather_dfly_context.
DFlyContextReader = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]


class DFlyDraftProposal(DraftProposal):
    # [bs] int32: the verify rows the accept may read, passed on as its
    # ``gate_verify_lens``; 1 keeps only the bonus token. None: no row is capped.
    verify_lens: Optional[torch.Tensor] = None


class DFlyBlockProposer:
    """``draft_model`` supplies ``block_size``, ``mask_token_id`` and ``draft_block``."""

    def __init__(
        self,
        *,
        draft_model: Any,
        state: DFlyRequestState,
        gather_context: DFlyContextReader,
        context_len: int,
        random_seed: int,
        device: torch.device,
    ) -> None:
        self._draft_model = draft_model
        self._state = state
        self._gather_context = gather_context
        self._context_len = context_len
        self._noise = DraftNoise(
            key=draft_noise_key(random_seed),
            offset=torch.zeros(1, dtype=torch.int64, device=device),
        )
        self._graphs = DFlyDraftGraphs(draft_fn=self._draft_block)

    def propose(
        self,
        batch: Any,
        draft_input: Any,
        verify_window: Any,
        bs: int,
        device: torch.device,
        sampling_info: Any,
    ) -> DraftProposal:
        """Claim each entry's state row and draft ``block_size - 1`` tokens.

        An entry is a warm-up row, drafted as mask tokens and capped to its bonus
        token, when its row is not live or its committed length plus
        ``block_size`` exceeds ``context_len``.
        """
        block_size = self._draft_model.block_size
        mask_token_id = self._draft_model.mask_token_id
        rows = batch.req_pool_indices.long()
        # The host copy: reading the device one would wait for the last step.
        rows_cpu = batch.req_pool_indices_cpu.tolist()
        anchors = batch.seq_lens.long()
        anchors_cpu = (
            batch.seq_lens_cpu if batch.seq_lens_cpu is not None else batch.seq_lens
        ).tolist()
        live = self._state.claim(
            rows=rows_cpu,
            request_ids=[req.rid for req in batch.reqs],
            anchors=anchors_cpu,
        )
        drafting = [
            is_live and anchor + block_size <= self._context_len
            for is_live, anchor in zip(live, anchors_cpu, strict=True)
        ]
        drafting_mask = torch.tensor(drafting, device=device)

        bonus_tokens = draft_input.bonus_tokens.view(-1).long()
        params = resolve_draft_params(sampling_info=sampling_info, bs=bs, device=device)

        with torch.no_grad():
            # A warm-up row's saved entries belong to another step: hide them.
            target_hidden = torch.where(
                drafting_mask[:, None], self._state.target_hidden[rows], 0.0
            )
            topk = self._state.topk[:, rows]
            topk_lens = torch.where(drafting_mask, self._state.topk_lens[:, rows], 0)
            context_keys, context_mask = self._gather_context(
                batch.req_pool_indices, anchors, topk, topk_lens
            )
            inputs = DFlyDraftInputs(
                bonus_tokens=bonus_tokens,
                target_hidden=target_hidden,
                anchors=anchors,
                context_keys=context_keys,
                context_mask=context_mask,
                step_temperatures=params.step_temperatures,
            )
            draft_tokens, corrected_logits = (
                self._graphs.run(inputs)
                if self._graphs.can_run(inputs)
                else self._draft_block(inputs)
            )
        self._noise.offset.add_(1)
        draft_tokens = torch.where(drafting_mask[:, None], draft_tokens, mask_token_id)

        draft_block_ids = torch.full(
            (bs, block_size - 1), mask_token_id, dtype=torch.long, device=device
        )
        draft_block_ids[:, 0] = bonus_tokens
        return DFlyDraftProposal(
            draft_block_ids=draft_block_ids,
            draft_block=DraftBlockResult(
                draft_tokens=draft_tokens,
                corrected_logits=corrected_logits,
                greedy_mask=params.greedy_mask,
                temperatures=params.temperatures,
                greedy_draft=False,
            ),
            verify_lens=(
                None
                if all(drafting)
                else torch.where(drafting_mask, block_size, 1).to(torch.int32)
            ),
        )

    def capture_graphs(self, batch_sizes: Sequence[int]) -> tuple[int, ...]:
        """Capture the draft block of each batch size the draft model can record, in
        place of any earlier capture, and return those sizes. Others draft eagerly."""
        captured = tuple(
            bs for bs in sorted(batch_sizes) if self._draft_model.can_capture(bs=bs)
        )
        if not captured:
            self.release_graphs()
            return captured
        device = self._noise.offset.device
        rows = torch.zeros(captured[-1], dtype=torch.int64, device=device)
        topk = self._state.topk[:, rows]
        with torch.no_grad():
            # Nothing precedes anchor 0, so this reads no pool entry.
            context_keys, context_mask = self._gather_context(
                rows, rows, topk, torch.zeros_like(self._state.topk_lens[:, rows])
            )
            self._graphs.capture(
                buffers=DFlyDraftInputs(
                    bonus_tokens=rows.clone(),
                    target_hidden=torch.zeros_like(self._state.target_hidden[rows]),
                    anchors=rows.clone(),
                    context_keys=context_keys,
                    context_mask=context_mask,
                    step_temperatures=torch.zeros_like(rows, dtype=torch.float32),
                ),
                batch_sizes=captured,
            )
        return captured

    def release_graphs(self) -> None:
        self._graphs.release()

    def _draft_block(
        self, inputs: DFlyDraftInputs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        def sample(*, logits: torch.Tensor, slot: int) -> torch.Tensor:
            # The kernel samples only the columns the bias covers.
            return MarkovSampleStep.execute(
                base_logits=logits,
                bias=torch.zeros_like(logits),
                temperatures=inputs.step_temperatures,
                key=self._noise.key,
                offset=self._noise.offset,
                step=slot - 1,
                step_dtype=logits.dtype,
            )

        return self._draft_model.draft_block(
            bonus_tokens=inputs.bonus_tokens,
            target_hidden=inputs.target_hidden,
            anchors=inputs.anchors,
            context_keys=inputs.context_keys,
            context_mask=inputs.context_mask,
            sample_fn=sample,
        )
