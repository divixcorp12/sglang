"""A directory of DFly routed experts converted to EXL3.

One safetensors shard per draft layer holds every expert's 12 tensors (w1/w2/w3 x suh/svh/mul1/trellis)
under the checkpoint's names, each expert's back to back, so build_exl3_expert_layout reads the directory
too. dfly_exl3_experts.json says what the directory holds and where it came from, and
model.safetensors.index.json maps the names to the shards.
"""

import json
import os
import struct
from typing import Mapping, Sequence

import msgspec
import numpy as np
import torch

from sglang.srt.layers.moe.exl3_expert_layout import read_safetensors_header

SPEC_FILENAME = "dfly_exl3_experts.json"
INDEX_FILENAME = "model.safetensors.index.json"
FORMAT = "dfly-exl3-experts"
FORMAT_VERSION = 1
PROJECTIONS = ("w1", "w2", "w3")
PARTS = ("suh", "svh", "mul1", "trellis")
_DTYPE_NAMES = {torch.float16: "F16", torch.int16: "I16", torch.int32: "I32"}
_NUMPY_DTYPES = {"F16": np.float16, "I16": np.int16, "I32": np.int32}


class DFlyExpertDirSpec(msgspec.Struct, frozen=True, kw_only=True):
    num_layers: int
    num_experts: int
    bits: int


def expert_tensor_name(layer: int, expert: int, projection: str, part: str) -> str:
    return f"layers.{layer}.ffn.experts.{expert}.{projection}.{part}"


def layer_shard_name(layer: int) -> str:
    return f"layers-{layer}.safetensors"


def write_expert_layer(path: str, layer: int, experts: Sequence[Mapping[str, torch.Tensor]]) -> None:
    """Write one layer's shard and add it to the index.

    Args:
        experts: per expert, its tensors by ``<projection>.<part>`` (``w1.suh`` ...), as the EXL3
            quantiser returns them. Every expert must have the first one's shapes and types.
    """
    header, ordered, offset = {}, [], 0
    for expert, tensors in enumerate(experts):
        for projection in PROJECTIONS:
            for part in PARTS:
                suffix = f"{projection}.{part}"
                if suffix not in tensors:
                    raise ValueError(f"layer {layer} expert {expert} has no {suffix}")
                tensor, first = tensors[suffix], experts[0][suffix]
                if tensor.dtype not in _DTYPE_NAMES:
                    raise ValueError(f"layer {layer} expert {expert}: {suffix} is {tensor.dtype}, not an EXL3 type")
                if tensor.shape != first.shape or tensor.dtype != first.dtype:
                    raise ValueError(
                        f"layer {layer} expert {expert}: {suffix} is {tensor.dtype} {tuple(tensor.shape)}, "
                        f"expert 0's is {first.dtype} {tuple(first.shape)}"
                    )
                nbytes = tensor.numel() * tensor.element_size()
                header[expert_tensor_name(layer, expert, projection, part)] = {
                    "dtype": _DTYPE_NAMES[tensor.dtype],
                    "shape": list(tensor.shape),
                    "data_offsets": [offset, offset + nbytes],
                }
                ordered.append(tensor)
                offset += nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    os.makedirs(path, exist_ok=True)
    shard = layer_shard_name(layer)
    with open(os.path.join(path, shard), "wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for tensor in ordered:
            out.write(tensor.detach().cpu().contiguous().numpy().tobytes())
    _index_shard(path, shard, header)


def _index_shard(path: str, shard: str, header: Mapping[str, object]) -> None:
    index_path = os.path.join(path, INDEX_FILENAME)
    weight_map = {}
    if os.path.exists(index_path):
        with open(index_path) as source:
            weight_map = json.load(source)["weight_map"]
    weight_map = {name: owner for name, owner in weight_map.items() if owner != shard}
    weight_map.update({name: shard for name in header})
    with open(index_path, "w") as out:
        json.dump({"metadata": {}, "weight_map": weight_map}, out)


def write_expert_dir_spec(path: str, spec: DFlyExpertDirSpec, *, source: Mapping) -> None:
    """``source`` records where the experts came from (checkpoint, converter, calibration); it is not read back."""
    record = {"format": FORMAT, "version": FORMAT_VERSION, **msgspec.structs.asdict(spec), "source": dict(source)}
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, SPEC_FILENAME), "w") as out:
        json.dump(record, out, indent=1)


def read_expert_dir_spec(path: str) -> DFlyExpertDirSpec:
    spec_path = os.path.join(path, SPEC_FILENAME)
    if not os.path.exists(spec_path):
        raise ValueError(f"{path} is not a converted DFly expert directory: it has no {SPEC_FILENAME}")
    with open(spec_path) as source:
        record = json.load(source)
    if record.get("format") != FORMAT or record.get("version") != FORMAT_VERSION:
        raise ValueError(
            f"{spec_path} is format {record.get('format')!r} version {record.get('version')!r}; "
            f"this reader takes {FORMAT!r} version {FORMAT_VERSION}"
        )
    return DFlyExpertDirSpec(
        num_layers=record["num_layers"], num_experts=record["num_experts"], bits=record["bits"]
    )


def read_expert_layer(path: str, layer: int) -> dict[str, torch.Tensor]:
    """Every tensor of one layer by its checkpoint name, on the CPU."""
    spec = read_expert_dir_spec(path)
    if not 0 <= layer < spec.num_layers:
        raise ValueError(f"{path} has no layer {layer}: it holds {spec.num_layers} layers")
    shard = os.path.join(path, layer_shard_name(layer))
    data_start, header = read_safetensors_header(shard)
    expected = {
        expert_tensor_name(layer, expert, projection, part)
        for expert in range(spec.num_experts)
        for projection in PROJECTIONS
        for part in PARTS
    }
    if set(header) != expected:
        missing, extra = sorted(expected - set(header)), sorted(set(header) - expected)
        raise ValueError(
            f"{shard} does not hold layer {layer}'s {spec.num_experts} experts: "
            f"{len(missing)} tensors missing (first {missing[:2]}), {len(extra)} unexpected (first {extra[:2]})"
        )
    data = np.memmap(shard, np.uint8, "r", offset=data_start)
    tensors = {}
    for name, entry in header.items():
        begin, end = entry["data_offsets"]
        values = np.array(data[begin:end]).view(_NUMPY_DTYPES[entry["dtype"]])
        tensors[name] = torch.from_numpy(values).reshape(entry["shape"])
    return tensors
