"""Debug record of the draft's expert routing, one JSON line per MoE call."""

import json

import msgspec
import torch
from torch import nn

from sglang.srt.speculative.dfly_components.dfly_model import DFlyRoutedExperts


class DFlyRouteRecorder(msgspec.Struct, frozen=True, kw_only=True):
    """Routed experts that write each call's expert ids before applying them.

    A line is {"layer": draft layer index, "ids": [[top_k ids] per row]}, the
    format of the DSpark draft-routes trace.
    """

    experts: DFlyRoutedExperts
    layer: int
    path: str

    def apply(
        self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        with open(self.path, "a") as routes:
            line = {"layer": self.layer, "ids": expert_ids.tolist()}
            routes.write(json.dumps(line) + "\n")
        return self.experts.apply(x, expert_ids, weights)


def record_draft_routes(draft_model: nn.Module, path: str) -> None:
    """Append every draft layer's routed expert ids to ``path`` from now on."""
    for index, layer in enumerate(draft_model.layers):
        layer.ffn.routed_experts = DFlyRouteRecorder(
            experts=layer.ffn.routed_experts, layer=index, path=path
        )

