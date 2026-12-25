"""DFly2 loader contracts on synthetic shards carrying the released tensor names."""

import json
import os
import re
import struct
import tempfile
import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.cpu_experts import draft
from sglang.srt.layers.moe.cpu_experts.draft_resident import write_resident_set
from sglang.srt.speculative.dfly_components.dfly_config import DFlySpec
from sglang.srt.speculative.dfly_components.dfly_expert_dir import (
    DFlyExpertDirSpec,
    expert_tensor_name,
    write_expert_dir_spec,
    write_expert_layer,
)
from sglang.srt.speculative.dfly_components.dfly_loader import load_dfly_draft
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

# Small enough to write many checkpoints; FP4 needs widths in multiples of 64.
SPEC = DFlySpec(
    block_size=6,
    causal_block=False,
    target_kv_layers=(28, 32, 36),
    target_index_layers=(28, 32, 36),
    index_topk=8,
    window_size=4,
    mask_token_id=95,
    rope_theta=160000,
    rope_original_seq_len=65536,
    rope_factor=16,
    rope_beta_fast=32,
    rope_beta_slow=1,
    mtp_fusion="slot0",
    hidden_correction_intermediate_size=96,
    attentive_source_layer=-1,
    attentive_block_keys=True,
    attentive_block_mode="gated",
    attentive_block_kv_in="hidden_embed",
    max_block_slots=16,
    dense_dtype="bfloat16",
    num_layers=3,
    hidden_size=64,
    num_attention_heads=2,
    head_dim=32,
    qk_rope_head_dim=8,
    q_lora_rank=16,
    o_groups=2,
    o_lora_rank=24,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    hc_eps=1e-6,
    rms_norm_eps=1e-20,
    vocab_size=96,
    moe_intermediate_size=128,
    num_experts=4,
    num_experts_per_tok=3,
    routed_scaling_factor=1.5,
    swiglu_limit=10.0,
)

SKIPPED_SUFFIX = ".ffn.gate.bias_vl"


def _layer_schema(spec):
    hidden = spec.hidden_size
    heads = spec.num_attention_heads
    latent = spec.head_dim
    inter = spec.moe_intermediate_size
    o_width = spec.o_groups * spec.o_lora_rank
    schema = {
        "attn.wq_a.weight": ("BF16", (spec.q_lora_rank, hidden)),
        "attn.q_norm.weight": ("BF16", (spec.q_lora_rank,)),
        "attn.wq_b.weight": ("BF16", (heads * latent, spec.q_lora_rank)),
        "attn.wkv.weight": ("BF16", (latent, hidden)),
        "attn.kv_norm.weight": ("BF16", (latent,)),
        "attn.wo_a.weight": ("BF16", (o_width, heads * latent // spec.o_groups)),
        "attn.wo_b.weight": ("BF16", (hidden, o_width)),
        "attn.attn_sink": ("F32", (heads,)),
        "attn_norm.weight": ("BF16", (hidden,)),
        "ffn_norm.weight": ("BF16", (hidden,)),
        "ffn.gate.weight": ("BF16", (spec.num_experts, hidden)),
        "ffn.gate.bias": ("F32", (spec.num_experts,)),
        "ffn.gate.bias_vl": ("F32", (spec.num_experts,)),
        "ffn.shared_experts.w1.weight": ("BF16", (inter, hidden)),
        "ffn.shared_experts.w2.weight": ("BF16", (hidden, inter)),
        "ffn.shared_experts.w3.weight": ("BF16", (inter, hidden)),
    }
    for name in ("attn", "ffn"):
        hc_width = spec.hc_mult * (spec.hc_mult + 2)
        schema[f"hc_{name}_fn"] = ("F32", (hc_width, spec.hc_mult * hidden))
        schema[f"hc_{name}_base"] = ("F32", (hc_width,))
        schema[f"hc_{name}_scale"] = ("F32", (3,))
    for expert in range(spec.num_experts):
        for proj, rows, columns in (
            ("w1", inter, hidden),
            ("w3", inter, hidden),
            ("w2", hidden, inter),
        ):
            prefix = f"ffn.experts.{expert}.{proj}"
            schema[f"{prefix}.weight"] = ("I8", (rows, columns // 2))
            schema[f"{prefix}.scale"] = ("F8_E8M0", (rows, columns // 32))
    return schema


def _schema(spec):
    hidden = spec.hidden_size
    heads = spec.num_attention_heads
    latent = spec.head_dim
    inter = spec.hidden_correction_intermediate_size
    o_width = spec.o_groups * spec.o_lora_rank
    schema = {
        f"model.layers.{layer}.{name}": value
        for layer in range(spec.num_layers)
        for name, value in _layer_schema(spec).items()
    }
    schema.update(
        {
            "model.final_norm.weight": ("BF16", (hidden,)),
            "model.mtp_fusion.enorm.weight": ("BF16", (hidden,)),
            "model.mtp_fusion.hnorm.weight": ("BF16", (hidden,)),
            "model.mtp_fusion.gate": ("BF16", (hidden,)),
            "model.mtp_fusion.eh_proj.weight": ("BF16", (hidden, 2 * hidden)),
        }
    )
    correction = {
        "hidden_norm.weight": ("BF16", (hidden,)),
        "embed_norm.weight": ("BF16", (hidden,)),
        "gate_proj.weight": ("BF16", (inter, 2 * hidden)),
        "up_proj.weight": ("BF16", (inter, 2 * hidden)),
        "down_proj.weight": ("BF16", (hidden, inter)),
        "attention.q_in.weight": ("BF16", (spec.q_lora_rank, 2 * hidden)),
        "attention.q_norm.weight": ("BF16", (spec.q_lora_rank,)),
        "attention.wq_b.weight": ("BF16", (heads * latent, spec.q_lora_rank)),
        "attention.kv_in.weight": ("BF16", (latent, 2 * hidden)),
        "attention.kv_norm.weight": ("BF16", (latent,)),
        "attention.wo_a.weight": ("BF16", (o_width, heads * latent // spec.o_groups)),
        "attention.wo_b.weight": ("BF16", (hidden, o_width)),
        "attention.attn_sink": ("F32", (heads,)),
        "attention.block_sink": ("F32", (heads,)),
        "attention.block_rel_bias": ("F32", (heads, spec.max_block_slots)),
        "attention.block_gate_bias": ("F32", (heads, spec.max_block_slots)),
        "attention.block_gate.weight": ("BF16", (heads, 2 * hidden)),
    }
    schema.update(
        {f"model.hidden_correction.{name}": value for name, value in correction.items()}
    )
    return schema


def _raw_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _payload(dtype, shape, generator):
    if dtype in ("BF16", "F32"):
        values = torch.randn(shape, generator=generator)
        return _raw_bytes(values.bfloat16() if dtype == "BF16" else values)
    low, high = (0, 256) if dtype == "I8" else (120, 128)
    return torch.randint(
        low, high, shape, dtype=torch.uint8, generator=generator
    ).reshape(-1)


def _checkpoint(schema):
    generator = torch.Generator().manual_seed(0)
    return {
        name: (dtype, shape, _payload(dtype, shape, generator))
        for name, (dtype, shape) in schema.items()
    }


def _write_shard(path, tensors):
    # Written by hand so the stored dtype strings do not depend on the writer library.
    header, offset = {}, 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + data.numel()],
        }
        offset += data.numel()
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for _, _, data in tensors.values():
            f.write(data.numpy().tobytes())


def _load(*shards, **kwargs):
    with tempfile.TemporaryDirectory() as path:
        for i, shard in enumerate(shards, start=1):
            name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
            _write_shard(os.path.join(path, name), shard)
        return load_dfly_draft(path, SPEC, torch.device("cpu"), **kwargs)


def _split(tensors, parts):
    names = list(tensors)
    return [{n: tensors[n] for n in names[i::parts]} for i in range(parts)]


# One representative of every naming family; layer 1 stands for the per-layer ones.
FAMILIES = [
    f"model.layers.1.{name}"
    for name in _layer_schema(SPEC)
    if not re.search(r"experts\.[1-9]\d*\.", name) and name != SKIPPED_SUFFIX[1:]
] + [name for name in _schema(SPEC) if not name.startswith("model.layers.")]


class TestDFlyLoaderAccounting(CustomTestCase):
    def test_every_tensor_is_accounted_for_and_placed_unchanged(self):
        tensors = _checkpoint(_schema(SPEC))

        model = _load(*_split(tensors, 3))

        ledger = model.load_ledger
        self.assertEqual(sorted(e.source for e in ledger), sorted(tensors))
        skipped = {e.source for e in ledger if e.disposition == "skip"}
        self.assertEqual(
            skipped,
            {f"model.layers.{i}{SKIPPED_SUFFIX}" for i in range(SPEC.num_layers)},
        )

        loaded = [e for e in ledger if e.disposition == "load"]
        self.assertEqual(len({(e.destination, e.index) for e in loaded}), len(loaded))
        state = model.state_dict()
        for entry in loaded:
            dtype, _, data = tensors[entry.source]
            placed = state[entry.destination]
            if entry.index is not None:
                placed = placed[entry.index]
            expected_dtype = {"BF16": torch.bfloat16, "F32": torch.float32}.get(dtype)
            if expected_dtype is not None:
                self.assertEqual(placed.dtype, expected_dtype, entry.source)
            self.assertTrue(torch.equal(_raw_bytes(placed), data), entry.source)

        self.assertFalse(
            [k for k in state if k.startswith(("embed_tokens.", "lm_head."))]
        )

    def test_missing_tensor_is_named(self):
        complete = _checkpoint(_schema(SPEC))
        for name in FAMILIES:
            with self.subTest(name=name):
                tensors = {n: t for n, t in complete.items() if n != name}
                with self.assertRaisesRegex(ValueError, re.escape(name)):
                    _load(tensors)

    def test_unexpected_tensor_is_named(self):
        complete = _checkpoint(_schema(SPEC))
        for name in (
            "model.layers.3.attn_norm.weight",
            f"model.layers.0.ffn.experts.{SPEC.num_experts}.w1.weight",
            "model.layers.0.ffn.gate.weight_vl",
            "model.layers.0.ffn.gate.tid2eid",
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.confidence_head.weight",
        ):
            with self.subTest(name=name):
                extra = _checkpoint({name: ("BF16", (4,))})
                with self.assertRaisesRegex(ValueError, re.escape(name)):
                    _load({**complete, **extra})

    def test_duplicate_across_shards_is_named(self):
        complete = _checkpoint(_schema(SPEC))
        for name in (
            "model.final_norm.weight",
            "model.layers.2.ffn.experts.3.w2.scale",
            f"model.layers.0{SKIPPED_SUFFIX}",
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, re.escape(name)):
                    _load(complete, {name: complete[name]})

    def test_wrong_shape_is_named(self):
        complete = _checkpoint(_schema(SPEC))
        for name in (
            "model.layers.0.attn.wq_b.weight",
            "model.layers.0.attn.wo_a.weight",
            "model.layers.1.hc_ffn_fn",
            "model.layers.2.ffn.experts.1.w1.weight",
            "model.layers.2.ffn.experts.1.w2.scale",
            "model.hidden_correction.gate_proj.weight",
        ):
            with self.subTest(name=name):
                dtype, shape, data = complete[name]
                # Same byte count, so only the declared shape can give it away.
                wrong = (shape[1], shape[0])
                self.assertNotEqual(wrong, shape)
                with self.assertRaisesRegex(ValueError, re.escape(name)):
                    _load({**complete, name: (dtype, wrong, data)})

    def test_wrong_stored_dtype_is_named(self):
        complete = _checkpoint(_schema(SPEC))
        cases = (
            ("model.layers.0.attn.attn_sink", "BF16"),
            ("model.layers.0.ffn.gate.bias", "BF16"),
            ("model.layers.1.ffn.experts.0.w1.weight", "BF16"),
            ("model.layers.1.ffn.experts.0.w3.scale", "F32"),
            ("model.final_norm.weight", "I8"),
        )
        for name, dtype in cases:
            with self.subTest(name=name, dtype=dtype):
                shape = complete[name][1]
                wrong = _checkpoint({name: (dtype, shape)})
                with self.assertRaisesRegex(ValueError, re.escape(name)):
                    _load({**complete, **wrong})


class TestDFlyLoaderExperts(CustomTestCase):
    def test_experts_ask_for_the_packed_kernel_unless_told_otherwise(self):
        for kwargs, expected in (({}, True), ({"packed_kernel": False}, False)):
            with self.subTest(**kwargs):
                model = _load(_checkpoint(_schema(SPEC)), **kwargs)
                for layer in model.layers:
                    self.assertIs(layer.ffn.routed_experts.packed_kernel, expected)
                self.assertFalse(model.can_capture(bs=1), "on the CPU")


EXL3_BITS = 4


def _write_expert_dir(path, *, num_layers=3, num_experts=4, hidden=64, bits=EXL3_BITS):
    """A converted directory at SPEC's geometry; returns its tensors by name."""
    generator = torch.Generator().manual_seed(1)
    inter, written = SPEC.moe_intermediate_size, {}
    for layer in range(num_layers):
        experts = []
        for expert in range(num_experts):
            tensors = {}
            for proj, (rows, columns) in (
                ("w1", (hidden, inter)),
                ("w3", (hidden, inter)),
                ("w2", (inter, hidden)),
            ):
                tensors[f"{proj}.suh"] = torch.randn(rows, generator=generator).half()
                tensors[f"{proj}.svh"] = torch.randn(columns, generator=generator).half()
                tensors[f"{proj}.mul1"] = torch.tensor(1, dtype=torch.int32)
                shape = (rows // 16, columns // 16, 16 * EXL3_BITS)
                tensors[f"{proj}.trellis"] = torch.randint(
                    -(2**15), 2**15, shape, generator=generator, dtype=torch.int16
                )
            for name, tensor in tensors.items():
                written[expert_tensor_name(layer, expert, *name.split("."))] = tensor
            experts.append(tensors)
        write_expert_layer(path, layer, experts)
    spec = DFlyExpertDirSpec(num_layers=num_layers, num_experts=num_experts, bits=bits)
    write_expert_dir_spec(path, spec, source={})
    return written


class TestDFlyLoaderExl3Experts(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = directory.name

    def test_the_packed_experts_are_skipped_and_the_rest_loads_as_without_a_directory(
        self,
    ):
        _write_expert_dir(self.path)
        tensors = _checkpoint(_schema(SPEC))
        packed, model = _load(tensors), _load(tensors, expert_path=self.path)

        def is_expert(source):
            return ".ffn.experts." in source

        self.assertEqual(
            sorted(entry.source for entry in model.load_ledger), sorted(tensors)
        )
        for entry, before in zip(model.load_ledger, packed.load_ledger):
            if is_expert(entry.source):
                self.assertEqual((entry.disposition, entry.destination), ("skip", None))
            else:
                self.assertEqual(entry, before)
        want = {
            key: value
            for key, value in packed.state_dict().items()
            if ".expert_buffers." not in key
        }
        state = model.state_dict()
        self.assertEqual(sorted(state), sorted(want))
        for key, value in want.items():
            self.assertTrue(torch.equal(state[key], value), key)

    def test_each_expert_lands_in_its_layer_row_and_part(self):
        written = _write_expert_dir(self.path)
        model = _load(_checkpoint(_schema(SPEC)), expert_path=self.path)
        parts = {"w1": ("w13", 0), "w3": ("w13", 1), "w2": ("w2", 0)}
        for name, tensor in written.items():
            _, layer, _, _, expert, projection, kind = name.split(".")
            if kind == "mul1":
                continue
            prefix, part = parts[projection]
            slabs = model.layers[int(layer)].ffn.routed_experts.moe.tensors
            placed = slabs[f"{prefix}_{kind}"][int(expert), part]
            self.assertTrue(torch.equal(placed, tensor), name)

    def test_the_models_buffers_count_the_experts_bytes(self):
        written = _write_expert_dir(self.path)
        model = _load(_checkpoint(_schema(SPEC)), expert_path=self.path)
        counted = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
        self.assertEqual(
            counted,
            sum(
                tensor.numel() * tensor.element_size()
                for name, tensor in written.items()
                if not name.endswith(".mul1")
            ),
        )

    def test_a_directory_that_does_not_fit_the_drafter_is_refused(self):
        for label, kwargs, cause in (
            ("layers", {"num_layers": 2}, "num_layers"),
            ("experts", {"num_experts": 5}, "num_experts"),
            ("bits", {"bits": 3}, "trellis"),
            ("width", {"hidden": 128}, "w1.suh"),
        ):
            with self.subTest(label), tempfile.TemporaryDirectory() as path:
                _write_expert_dir(path, **kwargs)
                with self.assertRaisesRegex(ValueError, cause):
                    _load(_checkpoint(_schema(SPEC)), expert_path=path)

    def test_with_cpu_experts_only_the_resident_set_reaches_the_device(self):
        written = _write_expert_dir(self.path)
        resident = {0: [1, 3], 1: [0], 2: [0, 1, 2]}
        resident_path = os.path.join(self.path, "resident.json")
        write_resident_set(resident_path, resident, n=3, source="")
        registry = draft.DraftCpuExpertsRegistry()
        with (
            mock.patch.object(draft, "DRAFT_CPU_EXPERTS", registry),
            envs.SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS.override(True),
            envs.SGLANG_EXPERT_STREAM_DRAFT_RESIDENT_PATH.override(resident_path),
        ):
            model = _load(_checkpoint(_schema(SPEC)), expert_path=self.path)

        def suh(layer, expert):
            return written[expert_tensor_name(layer, expert, "w2", "suh")]

        for layer, ids in resident.items():
            with self.subTest(layer=layer):
                slab = model.layers[layer].ffn.routed_experts.moe.tensors["w2_suh"]
                want = torch.stack([suh(layer, expert) for expert in ids])
                self.assertTrue(torch.equal(slab[:, 0], want))
                on_host = registry._layers[layer]
                self.assertEqual(
                    on_host.on_cpu.tolist(), [expert not in ids for expert in range(4)]
                )
                self.assertEqual(on_host.act_limit, SPEC.swiglu_limit)
                want = torch.stack([suh(layer, expert) for expert in range(4)])
                self.assertTrue(torch.equal(on_host.slabs["w2_suh"][:, 0], want))

        # Six of the twelve experts are resident, so the buffers hold half the bytes.
        counted = sum(b.numel() * b.element_size() for b in model.buffers())
        everything = sum(
            tensor.numel() * tensor.element_size()
            for name, tensor in written.items()
            if not name.endswith(".mul1")
        )
        self.assertEqual(counted, everything // 2)


if __name__ == "__main__":
    unittest.main()
