"""Unit tests for srt/speculative/dfly_components/dfly_expert_dir.py"""

import os
import tempfile
import unittest

import torch
from safetensors import safe_open

from sglang.srt.layers.moe.exl3_expert_layout import build_exl3_expert_layout
from sglang.srt.speculative.dfly_components.dfly_expert_dir import (
    DFlyExpertDirSpec,
    expert_tensor_name,
    layer_shard_name,
    read_expert_dir_spec,
    read_expert_layer,
    write_expert_dir_spec,
    write_expert_layer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HIDDEN, INTER, BITS = 32, 16, 4
NUM_LAYERS, NUM_EXPERTS = 2, 3


def make_expert(seed: int) -> dict[str, torch.Tensor]:
    """One expert's 12 tensors in the quantiser's shapes and types, with distinct values."""
    generator = torch.Generator().manual_seed(seed)
    expert = {}
    for projection, (k, n) in {"w1": (HIDDEN, INTER), "w3": (HIDDEN, INTER), "w2": (INTER, HIDDEN)}.items():
        expert[f"{projection}.suh"] = torch.randn(k, generator=generator).half()
        expert[f"{projection}.svh"] = torch.randn(n, generator=generator).half()
        expert[f"{projection}.trellis"] = torch.randint(
            -(2**15), 2**15, (k // 16, n // 16, 16 * BITS), generator=generator, dtype=torch.int16
        )
        expert[f"{projection}.mul1"] = torch.tensor(seed + 7, dtype=torch.int32)
    return expert


class ExpertDirTestCase(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = directory.name
        self.experts = {
            layer: [make_expert(10 * layer + expert) for expert in range(NUM_EXPERTS)]
            for layer in range(NUM_LAYERS)
        }
        for layer, experts in self.experts.items():
            write_expert_layer(self.path, layer, experts)
        self.spec = DFlyExpertDirSpec(num_layers=NUM_LAYERS, num_experts=NUM_EXPERTS, bits=BITS)
        write_expert_dir_spec(self.path, self.spec, source={"checkpoint": "tiny"})


class TestWriteAndRead(ExpertDirTestCase):
    def test_a_layer_reads_back_every_tensor_it_was_given(self):
        for layer, experts in self.experts.items():
            tensors = read_expert_layer(self.path, layer)
            self.assertEqual(len(tensors), 12 * NUM_EXPERTS)
            for expert, written in enumerate(experts):
                for suffix, tensor in written.items():
                    projection, part = suffix.split(".")
                    got = tensors[expert_tensor_name(layer, expert, projection, part)]
                    self.assertEqual(got.dtype, tensor.dtype, suffix)
                    self.assertEqual(got.shape, tensor.shape, suffix)
                    self.assertTrue(torch.equal(got, tensor), suffix)

    def test_the_spec_reads_back(self):
        self.assertEqual(read_expert_dir_spec(self.path), self.spec)

    def test_tensor_names_follow_the_checkpoint_scheme(self):
        self.assertEqual(expert_tensor_name(2, 17, "w3", "trellis"), "layers.2.ffn.experts.17.w3.trellis")

    def test_safetensors_opens_a_shard(self):
        """The shards are written by hand, so the library must still accept them."""
        with safe_open(os.path.join(self.path, layer_shard_name(1)), framework="pt") as shard:
            name = expert_tensor_name(1, 2, "w2", "trellis")
            self.assertTrue(torch.equal(shard.get_tensor(name), self.experts[1][2]["w2.trellis"]))

    def test_the_exl3_expert_layout_reads_the_directory(self):
        """Each expert's tensors are back to back in one file, as the expert engine's row readers need."""
        layout = build_exl3_expert_layout(self.path)

        self.assertEqual((layout.num_layers, layout.num_experts), (NUM_LAYERS, NUM_EXPERTS))
        self.assertEqual(layout.uniform_geometry.trellis_bits("w2"), BITS)
        row_bytes = sum(tensor.numel() * tensor.element_size() for tensor in self.experts[0][0].values())
        self.assertEqual(layout.row_bytes, row_bytes)


class TestRefusals(ExpertDirTestCase):
    def test_a_layer_whose_experts_differ_in_shape_is_refused(self):
        experts = [make_expert(0), make_expert(1)]
        experts[1]["w2.suh"] = torch.zeros(INTER + 16).half()

        with self.assertRaisesRegex(ValueError, r"expert 1.*w2\.suh"):
            write_expert_layer(self.path, 0, experts)

    def test_an_expert_missing_a_tensor_is_refused(self):
        expert = make_expert(0)
        del expert["w3.mul1"]

        with self.assertRaisesRegex(ValueError, r"expert 0.*w3\.mul1"):
            write_expert_layer(self.path, 0, [expert])

    def test_a_layer_outside_the_spec_is_refused(self):
        with self.assertRaisesRegex(ValueError, f"layer {NUM_LAYERS}.*{NUM_LAYERS} layers"):
            read_expert_layer(self.path, NUM_LAYERS)

    def test_a_directory_without_its_spec_is_refused(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaisesRegex(ValueError, "dfly_exl3_experts.json"):
                read_expert_dir_spec(empty)


if __name__ == "__main__":
    unittest.main()
