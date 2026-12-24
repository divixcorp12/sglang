"""The draft's read of the target: captured indexer picks and cached latents."""

from typing import Any, Optional, Sequence

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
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
        self.paired_layer_ids = tuple(paired_layer_ids)
        num_layers = len(self.paired_layer_ids)
        self.topk = torch.zeros(
            (num_layers, max_rows, topk_width), dtype=torch.int32, device=device
        )
        self.topk_lens = torch.zeros(
            (num_layers, max_rows), dtype=torch.int32, device=device
        )
        self._generation = 0
        self._open_generation: Optional[int] = None
        self._open_capture_rows: tuple[tuple[int, ...], ...] = ()

    def begin_attempt(self, *, capture_rows: Sequence[Sequence[int]]) -> int:
        """Supersede any earlier attempt, zero the lengths, return a new generation."""
        self._generation += 1
        self._open_generation = self._generation
        self._open_capture_rows = tuple(
            tuple(int(row) for row in rows) for rows in capture_rows
        )
        self.topk_lens.zero_()
        return self._generation

    def record(
        self, *, layer_id: int, page_indices: torch.Tensor, topk_lens: torch.Tensor
    ) -> None:
        """Copy one layer's ``[rows, width]`` picks; ignore unpaired layers.

        Tensor copies only, whatever the attempt state: a graph replay runs the
        copies without running any Python.
        """
        if layer_id not in self.paired_layer_ids:
            return
        layer_index = self.paired_layer_ids.index(layer_id)
        num_rows = page_indices.shape[0]
        width = min(page_indices.shape[1], self.topk.shape[2])
        self.topk[layer_index, :num_rows, :width].copy_(page_indices[:, :width])
        self.topk_lens[layer_index, :num_rows].copy_(topk_lens)

    def invalidate_attempt(self, *, generation: int) -> None:
        """Abandon ``generation`` if it is still open; otherwise do nothing."""
        if generation == self._open_generation:
            self._open_generation = None

    def complete_attempt(
        self, *, generation: int, target_hidden: torch.Tensor
    ) -> DFlyVerifyCompletion:
        """Close the open attempt; raise ``RuntimeError`` for any other generation."""
        if generation != self._open_generation:
            raise RuntimeError(
                f"DFLY capture attempt {generation} is not the open attempt"
            )
        self._open_generation = None
        return DFlyVerifyCompletion(
            generation=generation,
            capture_rows=self._open_capture_rows,
            target_hidden=target_hidden,
        )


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
    num_layers, bs, topk_width = topk.shape
    if bool(((topk_lens < 0) | (topk_lens > topk_width)).any()):
        raise ValueError(
            f"DFLY topk_lens must lie in [0, {topk_width}], got {topk_lens.tolist()}"
        )

    window_size = 128
    device = topk.device
    keys = torch.zeros(
        (bs, num_layers, topk_width + window_size, 512),
        dtype=torch.bfloat16,
        device=device,
    )
    mask = torch.zeros(keys.shape[:3], dtype=torch.bool, device=device)

    def read_latents(
        *,
        layer_index: int,
        columns: slice,
        locs: torch.Tensor,
        valid: torch.Tensor,
        buffer: torch.Tensor,
        page_size: int,
        layout: Any,
    ) -> None:
        valid = valid & (locs >= 0) & (locs < buffer.shape[0] * page_size)
        latents = dequantize_k_cache_paged_v41(
            buffer, locs[valid].int(), page_size, layout=layout
        )
        keys[:, layer_index, columns][valid] = latents[:, 0]
        mask[:, layer_index, columns] = valid

    columns = torch.arange(topk_width, device=device)
    rows = req_pool_indices.to(device).long()[:, None]
    window_offsets = torch.arange(-window_size, 0, device=device)
    positions = anchors.to(device).long()[:, None] + window_offsets
    in_window = positions >= 0

    request_window = pool.request_window
    if request_window is None:
        req_to_token = backend.req_to_token
        full_to_swa = pool.full_to_swa_index_mapping
        max_positions = req_to_token.shape[1]
        in_window &= positions < max_positions
        tokens = req_to_token[rows, positions.clamp(0, max_positions - 1)].long()
        in_window &= (tokens >= 0) & (tokens < full_to_swa.numel())
        window_locs = full_to_swa[tokens.clamp(0, full_to_swa.numel() - 1)].long()
    else:
        capacity = request_window.capacity
        window_locs = rows * capacity + positions % capacity

    for layer_index, layer_id in enumerate(backend.dfly_topk_capture.paired_layer_ids):
        read_latents(
            layer_index=layer_index,
            columns=slice(0, topk_width),
            locs=topk[layer_index].long(),
            valid=columns < topk_lens[layer_index][:, None],
            buffer=pool.get_extra_key_buffer(layer_id),
            page_size=pool.get_extra_key_page_size(layer_id),
            layout=pool.get_extra_key_layout(layer_id),
        )
        if request_window is None:
            valid = in_window
            buffer = pool.get_swa_key_buffer_radix(layer_id)
            layout = pool.get_swa_key_layout()
        else:
            # The ring's own rows: get_swa_key_buffer_radix would hand back the
            # staging buffer of whichever forward ran last.
            local_id = pool._swa_local_layer_id(layer_id)
            valid = in_window & (request_window.tags[local_id][window_locs] == positions)
            buffer = request_window.state.kv_buffer[local_id]
            layout = request_window.state.kv_layout
        read_latents(
            layer_index=layer_index,
            columns=slice(topk_width, None),
            locs=window_locs,
            valid=valid,
            buffer=buffer,
            page_size=pool.get_swa_key_page_size(),
            layout=layout,
        )
    return keys, mask
