from __future__ import annotations

import glob
import os
from typing import Dict, Literal, Optional, Tuple

import msgspec
import numpy as np
import torch
from torch import nn

from sglang.srt.layers.moe.cpu_experts import draft
from sglang.srt.layers.moe.cpu_experts.draft_resident import resident_for
from sglang.srt.layers.moe.exl3_expert_layout import read_safetensors_header
from sglang.srt.layers.moe.expert_engine.config import stream_config
from sglang.srt.speculative.dfly_components.dfly_config import DFlySpec
from sglang.srt.speculative.dfly_components.dfly_exl3 import (
    DFlyExl3Experts,
    check_expert_dir,
    load_expert_slabs,
)
from sglang.srt.speculative.dfly_components.dfly_fp4 import DFlyExpertBank
from sglang.srt.speculative.dfly_components.dfly_model import (
    DFlyAttentionShape,
    DFlyDraftModel,
    DFlyRopeConfig,
)


class DFlyTensorEntry(msgspec.Struct, frozen=True, kw_only=True):
    """Disposition of one checkpoint tensor, listed in the model's ``load_ledger``."""

    source: str
    # Key in the loaded model's state_dict; None for a skipped tensor.
    destination: Optional[str]
    # Row of a stacked destination; None when the tensor fills it whole.
    index: Optional[int]
    disposition: Literal["load", "skip"]


_SOURCE_PREFIX = "model."
_EXPERT_BUFFERS = "expert_buffers"
_STORED_DTYPES = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "I8": torch.uint8,
    "F8_E8M0": torch.uint8,
}
_FP32_NAMES = (
    "attn_sink",
    "block_sink",
    "block_rel_bias",
    "block_gate_bias",
    "gate.bias",
    "hc_attn.fn",
    "hc_attn.base",
    "hc_attn.scale",
    "hc_ffn.fn",
    "hc_ffn.base",
    "hc_ffn.scale",
)
_MAX_NAMES_IN_ERROR = 10


class _ExpectedTensor(msgspec.Struct, frozen=True, kw_only=True):
    dtype: str
    shape: Tuple[int, ...]
    # None for a tensor that is accounted for but not loaded.
    destination: Optional[str]
    index: Optional[int]


class _SourceTensor(msgspec.Struct, frozen=True, kw_only=True):
    shard: str
    dtype: str
    shape: Tuple[int, ...]
    start: int
    end: int


class _BufferedExperts(msgspec.Struct, frozen=True, kw_only=True):
    """A layer's packed expert bank, read from the buffers that hold it."""

    # Not an nn.Module itself: Module.apply would collide with the bank's apply.
    buffers: nn.Module
    swiglu_limit: float
    packed_kernel: bool

    def apply(
        self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        return self._bank().apply(x, expert_ids, weights)

    def can_capture(self, x: torch.Tensor, *, num_selected: int) -> bool:
        return self._bank().can_capture(x, num_selected=num_selected)

    def _bank(self) -> DFlyExpertBank:
        return DFlyExpertBank(
            swiglu_limit=self.swiglu_limit,
            packed_kernel=self.packed_kernel,
            **dict(self.buffers.named_buffers()),
        )


def load_dfly_draft(
    path: str,
    spec: DFlySpec,
    device: torch.device,
    *,
    packed_kernel: bool = True,
    expert_path: Optional[str] = None,
) -> DFlyDraftModel:
    """Load the draft model from the safetensors shards under ``path``.

    Every source tensor is reconciled by name, shape and stored dtype before
    anything is allocated on ``device``. The returned model lists the disposition
    of each in ``load_ledger``; its shared modules are not yet attached.

    ``packed_kernel=False`` keeps the experts on the eager torch reference, which
    also keeps the draft block out of CUDA graphs.

    ``expert_path`` names a directory of the routed experts converted to EXL3
    (``dfly_expert_dir.py``): they replace the checkpoint's, which are skipped.
    With draft CPU experts on, only the resident set of each layer goes to ``device``.
    """
    _check_loadable(spec)
    if expert_path is not None:
        check_expert_dir(expert_path, spec)
    model = _build_empty_model(spec, packed_kernel=packed_kernel)
    expected = _expected_tensors(spec, model)
    if expert_path is not None:
        for name, want in expected.items():
            if want.index is not None:
                expected[name] = msgspec.structs.replace(
                    want, destination=None, index=None
                )
        for layer in model.layers:
            delattr(layer.ffn, _EXPERT_BUFFERS)
    sources = _read_sources(path)
    _reconcile(expected=expected, sources=sources)

    state = _load_state(model=model, expected=expected, sources=sources, device=device)
    model.load_state_dict(state, strict=True, assign=True)
    if expert_path is not None:
        _attach_exl3_experts(model, path=expert_path, spec=spec, device=device)
    model.requires_grad_(False)
    model.load_ledger = tuple(
        DFlyTensorEntry(
            source=name,
            destination=expected[name].destination,
            index=expected[name].index,
            disposition="skip" if expected[name].destination is None else "load",
        )
        for name in sources
    )
    return model.eval()


def _attach_exl3_experts(
    model: DFlyDraftModel, *, path: str, spec: DFlySpec, device: torch.device
) -> None:
    config = stream_config().draft
    for index, layer in enumerate(model.layers):
        tier = {}
        if config.cpu_experts:
            tier = {
                "resident_ids": resident_for(index, config=config),
                "cpu_experts": draft.DRAFT_CPU_EXPERTS,
            }
        slab_device = torch.device("cpu") if config.cpu_experts else device
        experts = DFlyExl3Experts(
            slabs=load_expert_slabs(path, spec, index, slab_device),
            top_k=spec.num_experts_per_tok,
            swiglu_limit=spec.swiglu_limit,
            device=device,
            layer_id=index,
            **tier,
        )
        layer.ffn.routed_experts = experts
        # The model's buffers account for the experts' GPU memory.
        held = nn.Module()
        for name, slab in experts.moe.tensors.items():
            held.register_buffer(name, slab, persistent=False)
        layer.ffn.add_module(_EXPERT_BUFFERS, held)


def _check_loadable(spec: DFlySpec) -> None:
    num_paired = len(spec.target_kv_layers)
    checks = (
        ("dense_dtype", spec.dense_dtype == "bfloat16"),
        ("num_layers", spec.num_layers == num_paired),
        ("target_index_layers", len(spec.target_index_layers) == num_paired),
        # One FP4 scale covers 32 input columns.
        ("hidden_size", spec.hidden_size % 32 == 0),
        ("moe_intermediate_size", spec.moe_intermediate_size % 32 == 0),
        ("o_groups", spec.num_attention_heads * spec.head_dim % spec.o_groups == 0),
        ("num_experts", spec.num_experts_per_tok <= spec.num_experts),
    )
    for field, holds in checks:
        if not holds:
            raise ValueError(
                f"DFLY draft cannot be loaded: unsupported {field} in {spec}"
            )


def _expert_buffers(spec: DFlySpec) -> nn.Module:
    hidden, inter = spec.hidden_size, spec.moe_intermediate_size
    module = nn.Module()
    for proj, rows, columns in (
        ("w1", inter, hidden),
        ("w3", inter, hidden),
        ("w2", hidden, inter),
    ):
        for name, width in ((proj, columns // 2), (f"{proj}_scale", columns // 32)):
            shape = (spec.num_experts, rows, width)
            module.register_buffer(name, torch.empty(shape, dtype=torch.uint8))
    return module


def _build_empty_model(spec: DFlySpec, *, packed_kernel: bool) -> DFlyDraftModel:
    """The draft model on the meta device, packed expert banks included."""
    shape = DFlyAttentionShape(
        hidden_size=spec.hidden_size,
        num_heads=spec.num_attention_heads,
        head_dim=spec.head_dim,
        rope_dim=spec.qk_rope_head_dim,
        q_lora_rank=spec.q_lora_rank,
        o_groups=spec.o_groups,
        o_lora_rank=spec.o_lora_rank,
        rms_eps=spec.rms_norm_eps,
        rope=DFlyRopeConfig(
            theta=spec.rope_theta,
            original_seq_len=spec.rope_original_seq_len,
            factor=spec.rope_factor,
            beta_fast=spec.rope_beta_fast,
            beta_slow=spec.rope_beta_slow,
        ),
    )
    with torch.device("meta"):
        buffers = [_expert_buffers(spec) for _ in range(spec.num_layers)]
        model = DFlyDraftModel(
            shape=shape,
            hc_mult=spec.hc_mult,
            sinkhorn_iters=spec.hc_sinkhorn_iters,
            hc_eps=spec.hc_eps,
            num_experts=spec.num_experts,
            expert_top_k=spec.num_experts_per_tok,
            expert_intermediate_size=spec.moe_intermediate_size,
            routed_scaling_factor=spec.routed_scaling_factor,
            swiglu_limit=spec.swiglu_limit,
            correction_intermediate_size=spec.hidden_correction_intermediate_size,
            max_block_slots=spec.max_block_slots,
            block_size=spec.block_size,
            mask_token_id=spec.mask_token_id,
            routed_experts=[
                _BufferedExperts(
                    buffers=module,
                    swiglu_limit=spec.swiglu_limit,
                    packed_kernel=packed_kernel,
                )
                for module in buffers
            ],
        )
    for layer, module in zip(model.layers, buffers):
        layer.ffn.add_module(_EXPERT_BUFFERS, module)
    return model


def _expected_tensors(
    spec: DFlySpec, model: DFlyDraftModel
) -> Dict[str, _ExpectedTensor]:
    """Checkpoint name -> what it must look like and where it goes."""
    expected = {}
    for key, value in model.state_dict().items():
        owner, _, leaf = key.rpartition(".")
        if owner.endswith(_EXPERT_BUFFERS):
            prefix = owner.removesuffix(_EXPERT_BUFFERS)
            proj, _, is_scale = leaf.partition("_")
            dtype = "F8_E8M0" if is_scale else "I8"
            suffix = "scale" if is_scale else "weight"
            for expert in range(spec.num_experts):
                source = f"{_SOURCE_PREFIX}{prefix}experts.{expert}.{proj}.{suffix}"
                expected[source] = _ExpectedTensor(
                    dtype=dtype,
                    shape=tuple(value.shape[1:]),
                    destination=key,
                    index=expert,
                )
            continue
        source = key.replace("hc_attn.", "hc_attn_").replace("hc_ffn.", "hc_ffn_")
        expected[_SOURCE_PREFIX + source] = _ExpectedTensor(
            dtype="F32" if key.endswith(_FP32_NAMES) else "BF16",
            shape=tuple(value.shape),
            destination=key,
            index=None,
        )
    for layer in range(spec.num_layers):
        expected[f"{_SOURCE_PREFIX}layers.{layer}.ffn.gate.bias_vl"] = _ExpectedTensor(
            dtype="F32", shape=(spec.num_experts,), destination=None, index=None
        )
    return expected


def _read_sources(path: str) -> Dict[str, _SourceTensor]:
    shards = sorted(glob.glob(os.path.join(glob.escape(path), "*.safetensors")))
    if not shards:
        raise ValueError(f"DFLY draft has no safetensors shards under {path}")
    sources: Dict[str, _SourceTensor] = {}
    for shard in shards:
        data_start, header = read_safetensors_header(shard)
        for name, entry in header.items():
            if name in sources:
                raise ValueError(
                    f"DFLY draft tensor {name} is in both {sources[name].shard} "
                    f"and {shard}"
                )
            start, end = entry["data_offsets"]
            sources[name] = _SourceTensor(
                shard=shard,
                dtype=entry["dtype"],
                shape=tuple(entry["shape"]),
                start=data_start + start,
                end=data_start + end,
            )
    return sources


def _reconcile(
    *,
    expected: Dict[str, _ExpectedTensor],
    sources: Dict[str, _SourceTensor],
) -> None:
    unexpected = sorted(sources.keys() - expected.keys())
    # A skipped tensor may be absent: nothing reads it.
    missing = sorted(
        name
        for name in expected.keys() - sources.keys()
        if expected[name].destination is not None
    )
    for problem, names in (("unexpected", unexpected), ("missing", missing)):
        if names:
            raise ValueError(
                f"DFLY draft checkpoint has {len(names)} {problem} tensor(s): "
                f"{', '.join(names[:_MAX_NAMES_IN_ERROR])}"
            )
    for name, source in sources.items():
        want = expected[name]
        if (source.dtype, source.shape) != (want.dtype, want.shape):
            raise ValueError(
                f"DFLY draft tensor {name} is {source.dtype}{list(source.shape)}, "
                f"expected {want.dtype}{list(want.shape)}"
            )


def _load_state(
    *,
    model: DFlyDraftModel,
    expected: Dict[str, _ExpectedTensor],
    sources: Dict[str, _SourceTensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Read every loaded tensor onto ``device``, stacking the expert ones."""
    shapes = {key: value.shape for key, value in model.state_dict().items()}
    state: Dict[str, torch.Tensor] = {}
    shard_bytes: Dict[str, np.memmap] = {}
    for name, source in sources.items():
        want = expected[name]
        if want.destination is None:
            continue
        if source.shard not in shard_bytes:
            shard_bytes[source.shard] = np.memmap(source.shard, np.uint8, "r")
        raw = np.array(shard_bytes[source.shard][source.start : source.end])
        tensor = torch.from_numpy(raw).view(_STORED_DTYPES[source.dtype])
        tensor = tensor.reshape(source.shape)
        if want.index is None:
            state[want.destination] = tensor.to(device)
            continue
        if want.destination not in state:
            state[want.destination] = torch.empty(
                shapes[want.destination], dtype=tensor.dtype, device=device
            )
        state[want.destination][want.index].copy_(tensor)
    return state
