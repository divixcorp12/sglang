"""Per-request draft state: the target's outputs at each request's last committed row."""

from typing import Optional, Sequence

import torch

_NO_ANCHOR = -1


class DFlyRequestState:
    """Table indexed by request pool row, owning copies of everything it saves.

    A step first calls :meth:`claim` with its batch and then, once its verify has
    been accepted, :meth:`publish`. A row is live for a batch entry only when the
    request id matches and the saved anchor equals the entry's committed length.
    """

    def __init__(
        self,
        *,
        num_rows: int,
        hidden_size: int,
        num_paired_layers: int,
        topk_width: int,
        hidden_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.target_hidden = torch.zeros(
            (num_rows, hidden_size), dtype=hidden_dtype, device=device
        )
        self.topk = torch.zeros(
            (num_paired_layers, num_rows, topk_width), dtype=torch.int32, device=device
        )
        self.topk_lens = torch.zeros(
            (num_paired_layers, num_rows), dtype=torch.int32, device=device
        )
        # On the host: every claim reads it, and a device read would stall decode.
        self.anchor = torch.full((num_rows,), _NO_ANCHOR, dtype=torch.int64)
        self.request_ids: list[Optional[str]] = [None] * num_rows
        self._claimed_anchors: list[Optional[int]] = [None] * num_rows

    def claim(
        self,
        *,
        rows: Sequence[int],
        request_ids: Sequence[str],
        anchors: Sequence[int],
    ) -> list[bool]:
        """Assign each row to its request for this step and return which are live.

        A row that is not live loses its saved state.
        """
        live = []
        for row, request_id, anchor in zip(rows, request_ids, anchors, strict=True):
            is_live = (
                self.request_ids[row] == request_id and int(self.anchor[row]) == anchor
            )
            if not is_live:
                self.request_ids[row] = request_id
                self.anchor[row] = _NO_ANCHOR
            self._claimed_anchors[row] = anchor
            live.append(is_live)
        return live

    def publish(
        self,
        *,
        rows: Sequence[int],
        request_ids: Sequence[str],
        anchors: Sequence[int],
        new_anchors: Sequence[int],
        capture_rows: Sequence[int],
        target_hidden: torch.Tensor,
        topk: torch.Tensor,
        topk_lens: torch.Tensor,
    ) -> list[bool]:
        """Copy each entry's last committed verify row and return which were saved.

        ``anchors`` are the ones the step claimed. ``target_hidden`` is
        ``[num_verify_rows, hidden_size]``, ``topk`` is
        ``[num_paired_layers, num_verify_rows, topk_width]``, ``topk_lens`` is
        ``[num_paired_layers, num_verify_rows]`` and ``capture_rows`` indexes
        their verify rows. An entry whose row was since finished, reassigned or
        already published for this step is dropped.
        """
        published = []
        kept_rows, kept_anchors, kept_capture_rows = [], [], []
        for row, request_id, anchor, new_anchor, capture_row in zip(
            rows, request_ids, anchors, new_anchors, capture_rows, strict=True
        ):
            is_current = (
                self.request_ids[row] == request_id
                and self._claimed_anchors[row] == anchor
            )
            published.append(is_current)
            if is_current:
                self._claimed_anchors[row] = None
                kept_rows.append(row)
                kept_anchors.append(new_anchor)
                kept_capture_rows.append(capture_row)

        if kept_rows:
            device = self.target_hidden.device
            table_rows = torch.tensor(kept_rows, device=device)
            verify_rows = torch.tensor(kept_capture_rows, device=device)
            # Indexed assignment copies, so the verify may reuse its buffers.
            self.target_hidden[table_rows] = target_hidden[verify_rows]
            self.topk[:, table_rows] = topk[:, verify_rows]
            self.topk_lens[:, table_rows] = topk_lens[:, verify_rows]
            self.anchor[kept_rows] = torch.tensor(kept_anchors, dtype=torch.int64)
        return published

    def note_request_finished(self, *, request_id: str) -> None:
        """Clear the row the request still owns, on finish and on abort."""
        for row, owner in enumerate(self.request_ids):
            if owner == request_id:
                self.request_ids[row] = None
                self.anchor[row] = _NO_ANCHOR
                self._claimed_anchors[row] = None
