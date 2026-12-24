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
        self.anchor = torch.full(
            (num_rows,), _NO_ANCHOR, dtype=torch.int64, device=device
        )
        self.request_ids: list[Optional[str]] = [None] * num_rows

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
        raise NotImplementedError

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
        raise NotImplementedError

    def note_request_finished(self, *, request_id: str) -> None:
        """Clear the row the request still owns, on finish and on abort."""
        raise NotImplementedError
