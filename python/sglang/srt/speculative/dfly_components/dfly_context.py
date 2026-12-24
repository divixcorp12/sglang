"""The draft's read of the target: captured indexer picks and cached latents."""

from typing import Any, Sequence

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (  # noqa: F401
    dequantize_k_cache_paged_v41,
)


class DFlyVerifyCompletion(msgspec.Struct, frozen=True, kw_only=True):
    """The verify attempt whose rows acceptance may read.

    ``capture_rows[i]`` lists batch entry ``i``'s verify rows in block order, as
    indices into both the capture buffers and ``target_hidden``.
    """

    generation: int
    capture_rows: tuple[tuple[int, ...], ...]
    target_hidden: torch.Tensor


class DFlyTopkCapture:
    """Static buffers for the paired layers' picks of one target verify.

    ``topk`` is int32 ``[num_paired_layers, max_rows, topk_width]`` and
    ``topk_lens`` is int32 ``[num_paired_layers, max_rows]``. The target backend
    holds this object in its ``dfly_topk_capture`` attribute.
    """

    def __init__(
        self,
        *,
        paired_layer_ids: Sequence[int],
        max_rows: int,
        topk_width: int,
        device: torch.device,
    ) -> None:
        raise NotImplementedError("DFlyTopkCapture")

    def begin_attempt(self, *, capture_rows: Sequence[Sequence[int]]) -> int:
        """Supersede any earlier attempt, zero the lengths, return a new generation."""
        raise NotImplementedError("DFlyTopkCapture.begin_attempt")

    def record(
        self, *, layer_id: int, page_indices: torch.Tensor, topk_lens: torch.Tensor
    ) -> None:
        """Copy one layer's ``[rows, width]`` picks; ignore unpaired layers.

        Tensor copies only, whatever the attempt state: a graph replay runs the
        copies without running any Python.
        """
        raise NotImplementedError("DFlyTopkCapture.record")

    def invalidate_attempt(self, *, generation: int) -> None:
        """Abandon ``generation`` if it is still open; otherwise do nothing."""
        raise NotImplementedError("DFlyTopkCapture.invalidate_attempt")

    def complete_attempt(
        self, *, generation: int, target_hidden: torch.Tensor
    ) -> DFlyVerifyCompletion:
        """Close the open attempt; raise ``RuntimeError`` for any other generation."""
        raise NotImplementedError("DFlyTopkCapture.complete_attempt")


def gather_dfly_context(
    pool: Any,
    backend: Any,
    req_pool_indices: torch.Tensor,
    anchors: torch.Tensor,
    topk: torch.Tensor,
    topk_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize each paired layer's picked latents and preceding window.

    The paired layers are ``backend.dfly_topk_capture.paired_layer_ids``. ``topk``
    is ``[num_paired_layers, bs, topk_width]`` and ``topk_lens`` is
    ``[num_paired_layers, bs]``; a length outside ``[0, topk_width]`` raises
    ``ValueError`` before any pool read. The window is the positions
    ``[max(0, anchor - 128), anchor)``.

    Returns bf16 ``keys [bs, num_paired_layers, topk_width + 128, 512]`` and a
    bool ``mask`` over its first three dimensions. Padding, unmapped and
    out-of-range entries are masked and never read.
    """
    raise NotImplementedError("gather_dfly_context")
