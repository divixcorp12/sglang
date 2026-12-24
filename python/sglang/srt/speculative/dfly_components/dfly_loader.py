from __future__ import annotations

from typing import Literal, Optional

import msgspec
import torch
from torch import nn

from sglang.srt.speculative.dfly_components.dfly_config import DFlySpec


class DFlyTensorEntry(msgspec.Struct, frozen=True, kw_only=True):
    """Disposition of one checkpoint tensor, listed in the model's ``load_ledger``."""

    source: str
    # Key in the loaded model's state_dict; None for a skipped tensor.
    destination: Optional[str]
    # Row of a stacked destination; None when the tensor fills it whole.
    index: Optional[int]
    disposition: Literal["load", "skip"]


def load_dfly_draft(path: str, spec: DFlySpec, device: torch.device) -> nn.Module:
    """Load the draft model from the safetensors shards under ``path``."""
    raise NotImplementedError("load_dfly_draft")
