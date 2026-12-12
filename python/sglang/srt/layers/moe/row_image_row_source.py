"""Expert rows for the streaming framework, read from any format's row images.

A row image (``exl3_row_image``) already holds an expert's slab rows back to back, so each requested (expert, name)
is one io_uring extent read straight into its destination row: no bounce, no split. The format only decides which
images were opened (EXL3's ``open_row_images``, GPTQ INT3's ``open_gptq_int3_row_images``).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Iterable, Mapping, Optional

import torch

from sglang.srt.layers.moe.expert_row_source import (
    HostSlotLayout,
    RowReadStats,
    SynchronousSubmit,
)
from sglang.srt.model_loader.file_row_reader import (
    PAGE_BYTES,
    FileRowPlan,
    read_plans,
    shared_uring_file_reader,
)

if TYPE_CHECKING:
    from sglang.kernels.ops.io.uring_file_reader import UringFileReader
    from sglang.srt.layers.moe.exl3_row_image import RowImageSet


class RowImageRowSource(SynchronousSubmit):
    """An ``ExpertRowSource`` (``PER_NAME`` host layout) over one layer's row images.

    Expert ``e``'s row of name ``n`` is image-file bytes ``[e * row_stride + name_offsets[n], + row_bytes[n])``. The
    rows of a call go to the mirror roots in turn, continuing from where the previous call stopped, so single-row
    reads alternate drives too. An extent whose file offset, length and destination are all page-aligned reads the
    root's O_DIRECT file when ``direct``; any other extent reads its buffered file. ``file_bytes_per_expert`` is the
    layer's ``image_bytes``, the bytes one expert's rows read. The io_uring reader (default: the process's shared one)
    refuses calls from any thread but its owner, so build and read the source on that thread.
    """

    host_layouts = frozenset({HostSlotLayout.PER_NAME})
    # One call is one io_uring batch; the reader pipelines its own queue depth.
    preferred_batch_rows = 0
    requires_page_aligned_destinations = False

    def __init__(
        self,
        images: RowImageSet,
        layer_id: int,
        *,
        direct: bool,
        reader: Optional[UringFileReader] = None,
    ) -> None:
        if layer_id not in images.paths:
            raise ValueError(f"row images were not opened for layer {layer_id}")
        self._reader = shared_uring_file_reader() if reader is None else reader
        self._layout = images.layouts[layer_id]
        self.layer_id = layer_id
        self.names = self._layout.names
        self.num_experts = images.num_experts
        self.file_bytes_per_expert = self._layout.image_bytes
        self.registered_bytes = 0
        paths = images.paths[layer_id]
        self._buffered_files = torch.tensor(
            [self._reader.open(path, direct=False) for path in paths], dtype=torch.int64
        )
        self._direct_files = (
            torch.tensor([self._reader.open(path, direct=True) for path in paths], dtype=torch.int64)
            if direct
            else None
        )
        self._next_root = 0

    def covers(self, name: str) -> bool:
        return name in self.names

    def register_destinations(self, tensors: Iterable[torch.Tensor]) -> int:
        """Register long-lived pinned row tensors with the reader; returns the bytes registered."""
        registered = 0
        for tensor in tensors:
            if tensor.numel() and self._reader.register_buffer(tensor):
                registered += tensor.numel() * tensor.element_size()
        self.registered_bytes += registered
        return registered

    def read(
        self,
        rows: torch.Tensor,
        destinations: Mapping[str, torch.Tensor],
        destination_rows: Optional[torch.Tensor] = None,
    ) -> RowReadStats:
        """Read expert ``rows`` of every named destination in one io_uring batch."""
        unknown = [name for name in destinations if name not in self.names]
        if unknown:
            raise ValueError(f"row image source of layer {self.layer_id} does not cover {unknown}")
        start = time.perf_counter_ns()
        experts = self._expert_ids(rows)
        if experts.numel() == 0:
            return RowReadStats()
        slots = self._slots(destination_rows, count=experts.numel())
        roots = (self._next_root + torch.arange(experts.numel())) % len(self._buffered_files)
        self._next_root = int(roots[-1] + 1) % len(self._buffered_files)
        read_plans(
            self._reader,
            [
                self._plan(name, destination, experts=experts, slots=slots, roots=roots)
                for name, destination in destinations.items()
            ],
        )
        return RowReadStats(
            rows=experts.numel(),
            file_bytes=experts.numel() * sum(self._row_bytes(name) for name in destinations),
            read_ns=time.perf_counter_ns() - start,
        )

    def close(self) -> None:
        """Nothing to release: the io_uring reader belongs to the process."""

    def _row_bytes(self, name: str) -> int:
        return self._layout.row_bytes[self.names.index(name)]

    def _expert_ids(self, rows: torch.Tensor) -> torch.Tensor:
        if rows.device.type != "cpu":
            raise ValueError("expert rows must be a CPU tensor")
        experts = rows.reshape(-1).to(torch.int64)
        if experts.numel() and (int(experts.min()) < 0 or int(experts.max()) >= self.num_experts):
            raise ValueError(f"expert row is outside [0, {self.num_experts - 1}]")
        return experts

    @staticmethod
    def _slots(destination_rows: Optional[torch.Tensor], *, count: int) -> torch.Tensor:
        if destination_rows is None:
            return torch.arange(count, dtype=torch.int64)
        slots = destination_rows.reshape(-1).to(device="cpu", dtype=torch.int64)
        if slots.numel() != count:
            raise ValueError("expert rows and destination rows must match in length")
        return slots

    def _plan(
        self,
        name: str,
        destination: torch.Tensor,
        *,
        experts: torch.Tensor,
        slots: torch.Tensor,
        roots: torch.Tensor,
    ) -> FileRowPlan:
        """One extent per expert: its ``name`` row in its root's image file, into ``destination[slot]``."""
        row_bytes = self._row_bytes(name)
        if destination.device.type != "cpu" or not destination.is_contiguous():
            raise ValueError(f"{name}: destination must be a contiguous CPU tensor")
        held = destination.numel() * destination.element_size() // max(destination.shape[0], 1)
        if held != row_bytes:
            raise ValueError(f"{name}: destination rows hold {held} B, expected {row_bytes}")
        if int(slots.min()) < 0 or int(slots.max()) >= destination.shape[0]:
            raise ValueError(f"{name}: destination row is out of range")
        name_offset = self._layout.name_offsets[self.names.index(name)]
        offsets = experts * self._layout.row_stride + name_offset
        addresses = destination.data_ptr() + slots * row_bytes
        file_ids = self._buffered_files[roots]
        if self._direct_files is not None and name_offset % PAGE_BYTES == 0 and row_bytes % PAGE_BYTES == 0:
            file_ids = torch.where(addresses % PAGE_BYTES == 0, self._direct_files[roots], file_ids)
        return FileRowPlan(file_ids, offsets, addresses, torch.full_like(offsets, row_bytes))
