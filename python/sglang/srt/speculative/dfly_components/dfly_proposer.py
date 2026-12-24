"""Draft proposal for one DFLY decode step."""

from typing import Any, Callable, Optional

import torch

from sglang.srt.speculative.dfly_components.dfly_state import DFlyRequestState
from sglang.srt.speculative.dspark_components.dspark_draft import DraftProposal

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
        raise NotImplementedError("DFlyBlockProposer")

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
        raise NotImplementedError("DFlyBlockProposer.propose")
