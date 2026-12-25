"""CUDA graphs of the DFLY draft block, one per batch size."""

from typing import Callable, Optional, Sequence

import msgspec
import torch

from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
)


class DFlyDraftInputs(msgspec.Struct, frozen=True, kw_only=True):
    """What one draft block reads, a row per batch entry."""

    # [bs] int64.
    bonus_tokens: torch.Tensor
    # [bs, hidden].
    target_hidden: torch.Tensor
    # [bs] int64: committed lengths.
    anchors: torch.Tensor
    # [bs, num_layers, num_keys, head_dim] and its bool [bs, num_layers, num_keys].
    context_keys: torch.Tensor
    context_mask: torch.Tensor
    # [bs] float32; 0 takes the argmax.
    step_temperatures: torch.Tensor

    def head(self, bs: int) -> "DFlyDraftInputs":
        return DFlyDraftInputs(
            **{
                name: tensor[:bs]
                for name, tensor in msgspec.structs.asdict(self).items()
            }
        )


# (inputs) -> (draft_tokens [bs, num_drafts], corrected_logits [bs, num_drafts, vocab]).
DFlyDraftFn = Callable[[DFlyDraftInputs], tuple[torch.Tensor, torch.Tensor]]


class DFlyDraftGraphs:
    """``draft_fn`` replayed on static buffers.

    What ``draft_fn`` reads besides its inputs must keep its address, and it must
    not wait for the host.
    """

    def __init__(self, *, draft_fn: DFlyDraftFn) -> None:
        self._draft_fn = draft_fn
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._inputs: Optional[DFlyDraftInputs] = None
        self._outputs: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def capture(self, *, buffers: DFlyDraftInputs, batch_sizes: Sequence[int]) -> None:
        """Replace the captured graphs. ``buffers`` has a row for each entry of the
        largest batch and becomes the graphs' static input."""
        self.release()
        self._inputs = buffers
        pool = get_or_create_global_graph_memory_pool(torch.cuda)
        stream = get_or_create_global_graph_capture_stream()
        # Largest first: the smaller graphs fit in the memory it reserved.
        for bs in sorted(batch_sizes, reverse=True):
            self._graphs[bs] = self._capture_one(
                inputs=buffers.head(bs), pool=pool, stream=stream
            )

    def can_run(self, inputs: DFlyDraftInputs) -> bool:
        if self._inputs is None or len(inputs.anchors) not in self._graphs:
            return False
        static = msgspec.structs.astuple(self._inputs)
        return all(
            given.shape[1:] == buffer.shape[1:] and given.dtype == buffer.dtype
            for given, buffer in zip(msgspec.structs.astuple(inputs), static)
        )

    def run(self, inputs: DFlyDraftInputs) -> tuple[torch.Tensor, torch.Tensor]:
        """The outputs are static buffers: the next ``run`` overwrites them."""
        assert self._inputs is not None and self._outputs is not None
        bs = len(inputs.anchors)
        for given, buffer in zip(
            msgspec.structs.astuple(inputs), msgspec.structs.astuple(self._inputs)
        ):
            buffer[:bs].copy_(given)
        with graph_pool_replay_scope():
            self._graphs[bs].replay()
        draft_tokens, corrected_logits = self._outputs
        return draft_tokens[:bs], corrected_logits[:bs]

    def release(self) -> None:
        for graph in self._graphs.values():
            graph.reset()
        self._graphs.clear()
        self._inputs = self._outputs = None

    def _capture_one(
        self, *, inputs: DFlyDraftInputs, pool: object, stream: torch.cuda.Stream
    ) -> torch.cuda.CUDAGraph:
        # Builds kernels and fills caches, which must not be recorded.
        for _ in range(2):
            torch.cuda.synchronize()
            warmup = self._draft_fn(inputs)
        if self._outputs is None:
            # Outside the graph pool: the target's verify graph replays from the
            # same pool before the draft is accepted.
            draft_tokens, corrected_logits = map(torch.empty_like, warmup)
            self._outputs = (draft_tokens, corrected_logits)
        del warmup
        graph = torch.cuda.CUDAGraph()
        with (
            graph_pool_capture_scope(),
            torch.cuda.graph(graph, pool=pool, stream=stream),
        ):
            for buffer, output in zip(self._outputs, self._draft_fn(inputs)):
                buffer[: len(output)].copy_(output)
        return graph
