"""Request-admission validation for DFLY speculative decoding."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


def validate_dfly_request(req: Req) -> Optional[str]:
    """Return an error for request features that DFLY cannot execute.

    ``validate_spec_sampling_mask_request`` handles the ``return_sampling_mask``
    limits.
    """
    has_grammar = req.grammar is not None or any(
        getattr(req.sampling_params, field) is not None
        for field in ("json_schema", "regex", "ebnf", "structural_tag")
    )
    if has_grammar:
        return "DFLY speculative decoding does not support grammar decoding."

    # The eager accept builds target probabilities without min_p.
    if req.sampling_params.min_p > 0:
        return "DFLY speculative decoding does not support min_p."

    if req.return_hidden_states_mode.need_capture():
        return "DFLY speculative decoding does not support return_hidden_states."

    return None

