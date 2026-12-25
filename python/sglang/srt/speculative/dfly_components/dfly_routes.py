"""Debug records of the draft's routed experts: the expert ids of each MoE call, and its input rows."""

import json
import os

import msgspec
import numpy as np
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


INPUTS_SPEC_FILENAME = "inputs.json"


def _rows_path(directory: str, layer: int) -> str:
    return os.path.join(directory, f"layer-{layer}.rows.bf16")


def _ids_path(directory: str, layer: int) -> str:
    return os.path.join(directory, f"layer-{layer}.ids.i16")


class DFlyInputRecorder(msgspec.Struct, frozen=True, kw_only=True):
    """Routed experts that save each call's input rows and expert ids before applying them.

    A layer's rows are appended to ``layer-<L>.rows.bf16`` as raw bfloat16 [rows, hidden] and its ids to
    ``layer-<L>.ids.i16`` as raw int16 [rows, top_k]; ``inputs.json`` holds hidden and top_k.
    """

    experts: DFlyRoutedExperts
    layer: int
    directory: str

    def apply(
        self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        spec_path = os.path.join(self.directory, INPUTS_SPEC_FILENAME)
        if not os.path.exists(spec_path):
            os.makedirs(self.directory, exist_ok=True)
            with open(spec_path, "w") as spec:
                json.dump({"hidden": x.shape[-1], "top_k": expert_ids.shape[-1]}, spec)
        # numpy has no bfloat16: the rows are written as their int16 bit patterns.
        rows = x.detach().to(torch.bfloat16).cpu().contiguous().view(torch.int16)
        ids = expert_ids.detach().to(torch.int16).cpu().contiguous()
        with open(_rows_path(self.directory, self.layer), "ab") as out:
            out.write(rows.numpy().tobytes())
        with open(_ids_path(self.directory, self.layer), "ab") as out:
            out.write(ids.numpy().tobytes())
        return self.experts.apply(x, expert_ids, weights)


def record_draft_inputs(draft_model: nn.Module, directory: str) -> None:
    """Append every draft layer's input rows and routed expert ids to files in ``directory`` from now on."""
    for index, layer in enumerate(draft_model.layers):
        layer.ffn.routed_experts = DFlyInputRecorder(
            experts=layer.ffn.routed_experts, layer=index, directory=directory
        )


def draft_input_rows(directory: str, layer: int) -> int:
    """How many rows one layer has recorded so far, from its ids file's size."""
    spec_path = os.path.join(directory, INPUTS_SPEC_FILENAME)
    ids_path = _ids_path(directory, layer)
    if not os.path.exists(spec_path) or not os.path.exists(ids_path):
        return 0
    with open(spec_path) as source:
        top_k = json.load(source)["top_k"]
    return os.path.getsize(ids_path) // (2 * top_k)



def read_draft_inputs(directory: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One layer's recorded calls, concatenated: rows bfloat16 [N, hidden] and expert ids int16 [N, top_k]."""
    spec_path = os.path.join(directory, INPUTS_SPEC_FILENAME)
    if not os.path.exists(spec_path):
        raise ValueError(f"{directory} holds no draft inputs: it has no {INPUTS_SPEC_FILENAME}")
    with open(spec_path) as source:
        spec = json.load(source)

    def raw(path: str, width: int) -> torch.Tensor:
        if not os.path.exists(path):
            return torch.empty((0, width), dtype=torch.int16)
        return torch.from_numpy(np.fromfile(path, dtype=np.int16)).reshape(-1, width)

    rows = raw(_rows_path(directory, layer), spec["hidden"]).view(torch.bfloat16)
    ids = raw(_ids_path(directory, layer), spec["top_k"])
    if rows.shape[0] != ids.shape[0]:
        raise ValueError(
            f"{directory} layer {layer}: {rows.shape[0]} rows but {ids.shape[0]} id rows; a call was cut short"
        )
    return rows, ids

