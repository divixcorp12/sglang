"""The DFLY draft's EXL3 expert bank on the GPU, against dense experts decoded from
the same EXL3 tensors.

Random valid EXL3 experts at the drafter's geometry; no checkpoint is read.
"""

import os
import unittest
from unittest import mock

import pytest
import torch

from sglang.srt.layers.quantization.exl3.ops import (
    exl3_dense_weight,
    random_exl3_tensors,
)
from sglang.test.test_utils import CustomTestCase

HIDDEN, INTERMEDIATE, BITS = 5120, 2304, 4
NUM_EXPERTS, TOP_K = 8, 3
SWIGLU_LIMIT = 10.0
CUDA = torch.device("cuda")

# The CPU expert kernel's compiler in production (arm_env.EXL3_CPU_CXX). The
# toolchain keeps the first CXX it reads: set it before any test builds a module.
EXL3_CPU_CXX = "/opt/rh/gcc-toolset-15/root/usr/bin/g++"
if os.path.isfile(EXL3_CPU_CXX):
    os.environ.setdefault("CXX", EXL3_CPU_CXX)

# Relative L2 error. The bar of the DSpark draft's own comparison with dense experts
# (test_exl3_draft_moe_gpu.py): both paths hold fp16 intermediates.
TOLERANCE = 2e-2


def random_experts(*, num_experts=NUM_EXPERTS):
    """Per expert, its w1, w3 and w2 on the GPU."""
    shapes = ((HIDDEN, INTERMEDIATE), (HIDDEN, INTERMEDIATE), (INTERMEDIATE, HIDDEN))
    return [
        tuple(
            random_exl3_tensors(*shape, BITS, device=CUDA, seed=3 * expert + part)
            for part, shape in enumerate(shapes)
        )
        for expert in range(num_experts)
    ]


def stack_slabs(experts):
    """The [expert, part, ...] slabs of a DSpark draft stage, on the host."""
    slabs = {}
    for kind in ("trellis", "suh", "svh"):
        w1, w3, w2 = (
            torch.stack([getattr(tensors, kind) for tensors in part])
            for part in zip(*experts)
        )
        slabs[f"w13_{kind}"] = torch.stack([w1, w3], dim=1).cpu()
        slabs[f"w2_{kind}"] = w2.unsqueeze(1).cpu()
    return slabs


def random_inputs(*, num_tokens, seed, scale=0.05):
    generator = torch.Generator().manual_seed(seed)
    x = scale * torch.randn(num_tokens, HIDDEN, generator=generator)
    order = torch.rand(num_tokens, NUM_EXPERTS, generator=generator)
    # Unnormalized, so renormalizing inside the bank would show.
    weights = 1.5 * torch.rand(num_tokens, TOP_K, generator=generator)
    return (
        x.to(CUDA, torch.bfloat16),
        order.argsort(-1)[:, :TOP_K].cuda(),
        weights.cuda(),
    )


def dense_reference(experts, x, expert_ids, weights):
    """The routed sum in fp32 over the decoded weights, whether the clamp acted, and the
    lowest gate."""
    out = torch.zeros(len(x), HIDDEN, device=CUDA)
    clamped, lowest_gate = False, float("inf")
    for expert in expert_ids.unique().tolist():
        tokens, slots = (expert_ids == expert).nonzero(as_tuple=True)
        w1, w3, w2 = (exl3_dense_weight(tensors).float() for tensors in experts[expert])
        gate, value = x[tokens].float() @ w1, x[tokens].float() @ w3
        clamped |= bool(
            (gate > SWIGLU_LIMIT).any() and (value.abs() > SWIGLU_LIMIT).any()
        )
        lowest_gate = min(lowest_gate, gate.min().item())
        middle = torch.nn.functional.silu(gate.clamp(max=SWIGLU_LIMIT))
        middle = middle * value.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        out.index_add_(0, tokens, (middle @ w2) * weights[tokens, slots, None].float())
    return out, clamped, lowest_gate


def draft_cpu_settings():
    """Production's EXL3 CPU kernel build, on production's CPU expert cores."""
    cores = sorted(os.sched_getaffinity(0) & set(range(6, 16)))
    return mock.patch.dict(
        os.environ,
        {
            "SGLANG_EXL3_MOE_CPU_PIN": "0",
            "SGLANG_EXL3_CPU_ACT_RESIDUAL": "1",
            "SGLANG_EXL3_CPU_ACT_BLOCK": "128",
            "SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES": ",".join(map(str, cores)),
        },
    )


@unittest.skipUnless(
    torch.cuda.is_available() and os.environ.get("SGLANG_EXL3_SRC"),
    "needs a GPU and SGLANG_EXL3_SRC",
)
class TestDFlyExl3Experts(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.experts = random_experts()
        cls.slabs = stack_slabs(cls.experts)

    def bank(self):
        from sglang.srt.speculative.dfly_components.dfly_exl3 import DFlyExl3Experts

        return DFlyExl3Experts(
            slabs=self.slabs, top_k=TOP_K, swiglu_limit=SWIGLU_LIMIT, device=CUDA
        )

    def assert_matches_dense(self, bank, *, num_tokens, scale):
        x, expert_ids, weights = random_inputs(
            num_tokens=num_tokens, seed=num_tokens, scale=scale
        )
        out = bank.apply(x, expert_ids, weights)
        self.assertEqual((out.dtype, out.shape), (x.dtype, x.shape))
        reference, clamped, _ = dense_reference(self.experts, x, expert_ids, weights)
        error = ((out.float() - reference).norm() / reference.norm()).item()
        print(
            f"dfly_exl3_experts tokens={num_tokens} scale={scale} clamped={clamped}:"
            f" relative error {error:.3e}, tolerance {TOLERANCE:.1e}"
        )
        self.assertLessEqual(error, TOLERANCE)
        return clamped

    def test_apply_matches_dense_experts_from_the_same_tensors(self):
        bank = self.bank()
        # Batch 1, 3 and 8 of six-token blocks; the last two exceed one fused call.
        for num_tokens in (6, 18, 48):
            with self.subTest(num_tokens=num_tokens):
                self.assert_matches_dense(bank, num_tokens=num_tokens, scale=0.05)

    def test_the_swiglu_clamp_acts_as_in_the_dense_experts(self):
        self.assertTrue(self.assert_matches_dense(self.bank(), num_tokens=6, scale=1.0))

    def test_an_output_outlives_the_next_call(self):
        bank = self.bank()
        first = bank.apply(*random_inputs(num_tokens=6, seed=1))
        before = first.clone()
        bank.apply(*random_inputs(num_tokens=6, seed=2))
        self.assertTrue(torch.equal(first, before))

    def test_a_captured_apply_replays_new_inputs(self):
        for num_tokens in (6, 48):
            with self.subTest(num_tokens=num_tokens):
                bank = self.bank()
                static = random_inputs(num_tokens=num_tokens, seed=10)
                self.assertTrue(bank.can_capture(static[0], num_selected=TOP_K))
                bank.apply(*static)  # the warm-up builds the fused buffers
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = bank.apply(*static)
                for seed in (11, 12):
                    fresh = random_inputs(num_tokens=num_tokens, seed=seed)
                    for buffer, value in zip(static, fresh):
                        buffer.copy_(value)
                    graph.replay()
                    self.assertTrue(torch.equal(out, bank.apply(*fresh)))


@unittest.skipUnless(
    torch.cuda.is_available() and os.environ.get("SGLANG_EXL3_SRC"),
    "needs a GPU and SGLANG_EXL3_SRC",
)
class TestDFlyTieredExperts(CustomTestCase):
    """A resident set on the GPU and the other experts on a draft-only CPU engine."""

    RESIDENT = (1, 5)

    @classmethod
    def setUpClass(cls):
        cls.experts = random_experts()
        cls.slabs = stack_slabs(cls.experts)
        settings = draft_cpu_settings()
        settings.start()
        cls.addClassCleanup(settings.stop)

    def setUp(self):
        from sglang.srt.layers.moe.cpu_experts.draft import DraftCpuExpertsRegistry

        self.registry = DraftCpuExpertsRegistry()
        self.addCleanup(self.registry.close)

    def bank(self, **tier):
        from sglang.srt.speculative.dfly_components.dfly_exl3 import DFlyExl3Experts

        return DFlyExl3Experts(
            slabs=self.slabs,
            top_k=TOP_K,
            swiglu_limit=SWIGLU_LIMIT,
            device=CUDA,
            **tier,
        )

    def tiered(self, *, layer_id=0, resident_ids=RESIDENT):
        return self.bank(
            layer_id=layer_id, resident_ids=resident_ids, cpu_experts=self.registry
        )

    def jobs(self):
        torch.cuda.synchronize()
        return self.registry.runtime().stats()["jobs"]

    def compare(self, all_gpu, tiered, *, num_tokens, scale):
        """The tiered bank's relative error and the number of CPU jobs it ran."""
        inputs = random_inputs(num_tokens=num_tokens, seed=num_tokens, scale=scale)
        before = self.jobs() if self.registry._runtime else 0
        out = tiered.apply(*inputs)
        jobs = self.jobs() - before
        want = all_gpu.apply(*inputs).float()
        error = ((out.float() - want).norm() / want.norm()).item()
        print(
            f"dfly_tiered_experts tokens={num_tokens} scale={scale} cpu_jobs={jobs}:"
            f" relative error {error:.3e}, tolerance {TOLERANCE:.1e}"
        )
        return error, jobs

    def test_apply_matches_the_bank_with_every_expert_on_the_gpu(self):
        all_gpu, tiered = self.bank(), self.tiered()
        for num_tokens in (6, 18, 48):
            with self.subTest(num_tokens=num_tokens):
                error, jobs = self.compare(
                    all_gpu, tiered, num_tokens=num_tokens, scale=0.05
                )
                self.assertLessEqual(error, TOLERANCE)
                # One CPU job for each fused call of at most 16 tokens.
                self.assertEqual(jobs, -(-num_tokens // 16))

    # A bug of the shared EXL3 CPU kernel, not of the bank: for a gate below about
    # -88.72, exp(-gate) overflows fp32 in silu_mul (csrc/exl3/optimized/phases.hpp)
    # and the gate comes out as the clamp limit instead of about 0. When the kernel is
    # fixed, keep only the tolerance check; see benchmarks/dsv41_baseline/dfly/report.md.
    # Not a decorator: CustomTestCase rewraps every error, so a marker would accept a
    # crash as well.
    def test_apply_matches_the_all_gpu_bank_when_gates_overflow_exp(self):
        error, _ = self.compare(self.bank(), self.tiered(), num_tokens=6, scale=1.0)
        if error > TOLERANCE:
            pytest.xfail(f"silu_mul overflows below -88.72: relative error {error:.3f}")
        self.fail("silu_mul is fixed: replace this expected failure with the check")

    def test_the_swiglu_clamp_acts_on_the_cpu_as_in_the_dense_experts(self):
        x, _, weights = random_inputs(num_tokens=6, seed=6, scale=0.2)
        expert_ids = torch.tensor([[0, 2, 3], [4, 6, 7]] * 3, device=CUDA)
        self.assertFalse(set(self.RESIDENT) & set(expert_ids.flatten().tolist()))
        out = self.tiered().apply(x, expert_ids, weights)
        reference, clamped, lowest_gate = dense_reference(
            self.experts, x, expert_ids, weights
        )
        error = ((out.float() - reference).norm() / reference.norm()).item()
        print(
            f"dfly_cpu_experts scale=0.2 clamped={clamped} lowest_gate={lowest_gate:.1f}:"
            f" relative error {error:.3e}, tolerance {TOLERANCE:.1e}"
        )
        self.assertTrue(clamped)
        # Lower gates hit the kernel bug of the expected failure above.
        self.assertGreater(lowest_gate, -88.72)
        self.assertLessEqual(error, TOLERANCE)

    def test_the_cpu_is_idle_when_every_routed_expert_is_resident(self):
        bank = self.tiered(resident_ids=range(NUM_EXPERTS))
        bank.apply(*random_inputs(num_tokens=6, seed=1))
        self.assertEqual(self.jobs(), 0)

    def test_captured_layers_replay_new_inputs(self):
        """Two layers in one graph, as in the draft block, and a graph for each batch size."""
        layers = [self.tiered(), self.tiered(layer_id=1, resident_ids=(0, 2, 7))]

        def block(x, expert_ids, weights):
            for layer in layers:
                x = x + layer.apply(x, expert_ids, weights)
            return x

        captured = {}
        for num_tokens in (6, 48):
            static = random_inputs(num_tokens=num_tokens, seed=10)
            block(*static)  # the warm-up starts the CPU engine
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = block(*static)
            captured[num_tokens] = graph, static, out
        for seed in (11, 12, 13):
            for num_tokens, (graph, static, out) in captured.items():
                with self.subTest(seed=seed, num_tokens=num_tokens):
                    fresh = random_inputs(num_tokens=num_tokens, seed=seed)
                    for buffer, value in zip(static, fresh):
                        buffer.copy_(value)
                    before = self.jobs()
                    graph.replay()
                    self.assertGreater(self.jobs(), before)
                    self.assertTrue(torch.equal(out, block(*fresh)))


if __name__ == "__main__":
    unittest.main()
