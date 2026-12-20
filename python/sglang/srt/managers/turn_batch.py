"""The running batch of a server that serves one request per step: the active requests take turns
(SGLANG_ENABLE_REQUEST_TURNS)."""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

from sglang.srt.managers.schedule_batch import Req, ScheduleBatch


class TurnBatch:
    """Stands in for the scheduler's running ``ScheduleBatch``. Each active request keeps the one-request batch its
    prefill made; they are never merged, so every decode step has batch size 1. ``take_turn`` hands out the next one.

    ``reqs`` and the index arguments of the retraction and preemption calls follow turn order, next turn first."""

    def __init__(self):
        self.batches: List[ScheduleBatch] = []
        self.batch_is_full = False

    @property
    def reqs(self) -> List[Req]:
        return [req for batch in self.batches for req in batch.reqs]

    @reqs.setter
    def reqs(self, reqs: List[Req]) -> None:
        assert not reqs, "requests join a TurnBatch through merge_batch"
        self.batches = []

    @property
    def is_prefill_only(self) -> bool:
        return bool(self.batches) and all(b.is_prefill_only for b in self.batches)

    def batch_size(self) -> int:
        return len(self.batches)

    def is_empty(self) -> bool:
        return not self.batches

    def merge_batch(self, other: ScheduleBatch) -> None:
        """``other``'s request joins at the end of the turn order."""
        assert other.batch_size() == 1, (
            f"a server that takes turns got a batch of {other.batch_size()} requests"
        )
        self.batches.append(other)

    def filter_batch(
        self,
        reqs_to_exclude: Optional[Union[Req, List[Req]]] = None,
        keep_indices: Optional[List[int]] = None,
    ) -> None:
        if keep_indices is not None:
            self.batches = [self.batches[i] for i in sorted(keep_indices)]
            return
        for batch in self.batches:
            batch.filter_batch(reqs_to_exclude=reqs_to_exclude)
        self.batches = [b for b in self.batches if not b.is_empty()]

    def take_turn(self) -> ScheduleBatch:
        """The batch whose turn it is, which moves to the end of the order."""
        batch = self.batches.pop(0)
        self.batches.append(batch)
        return batch

    def check_decode_mem(self, selected_indices: Optional[List[int]] = None) -> bool:
        """Whether the next turn's step fits in the KV pool, counting only the selected requests as active."""
        next_turn = 0 if selected_indices is None else min(selected_indices)
        return self.batches[next_turn].check_decode_mem()

    def release_req(
        self, idx: int, remaing_req_count: int, offload_kv: bool = True
    ) -> bool:
        return self.batches[idx].release_req(
            0, remaing_req_count, offload_kv=offload_kv
        )

    # Retraction picks its victims among all active requests, exactly as for a merged batch.
    _get_decode_retraction_order = staticmethod(
        ScheduleBatch._get_decode_retraction_order
    )

    def retract_decode(self) -> Tuple[List[Req], float, List[Req]]:
        return ScheduleBatch.retract_decode(self)


def request_turns_refusal(
    *,
    enable_mixed_chunk: bool,
    enable_hisparse: bool,
    enable_dp_attention: bool,
    pp_size: int,
    disaggregation_mode: str,
    is_dllm: bool,
    lane_head_path: Optional[str],
    layer_major_prefill: bool,
    tp_size: int,
) -> Optional[str]:
    """Why this launch cannot serve one request per step, or None."""
    for feature, enabled in (
        ("--enable-mixed-chunk", enable_mixed_chunk),
        ("HiSparse", enable_hisparse),
        ("DP attention", enable_dp_attention),
        ("pipeline parallelism", pp_size > 1),
        ("PD disaggregation", disaggregation_mode != "null"),
        ("diffusion LLMs", is_dllm),
        # Its score and age features hold one request's history.
        ("SGLANG_EXPERT_STREAM_LANE_HEAD_PATH", bool(lane_head_path)),
        # Each rank would pause the pass by its own clock.
        (
            "layer-major prefill under tensor parallelism",
            layer_major_prefill and tp_size > 1,
        ),
    ):
        if enabled:
            return f"SGLANG_ENABLE_REQUEST_TURNS cannot be combined with {feature}"
    return None
