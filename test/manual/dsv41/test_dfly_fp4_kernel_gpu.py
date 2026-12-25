"""The packed FP4 expert kernel against ``DFlyExpertBank``'s eager torch path, on a GPU."""

import unittest

import msgspec
import torch

from sglang.srt.speculative.dfly_components.dfly_fp4 import (
    DFlyExpertBank,
    decode_fp4_packed,
)
from sglang.test.test_utils import CustomTestCase

# The released drafter's geometry; the kernel's row and column splits depend on it.
HIDDEN = 5120
INTERMEDIATE = 2304
NUM_EXPERTS = 12
TOP_K = 3
SWIGLU_LIMIT = 10.0

# Fixed before the kernel existed. FP32: the CPU tests' bound on max |error| over max
# |reference|, also applied per output to the sum of its terms' magnitudes. BF16: both
# paths round an FP32 result once, so they may differ by one step, at most 2 ** -7 of it.
FP32_TOLERANCE = 1e-5
BF16_TOLERANCE = 2.0**-7

# E8M0 bytes that put part, not all, of the gate and value dots past the clamp.
TYPICAL_SCALES = (119, 125)


def random_bank(
    *, seed, hidden=HIDDEN, intermediate=INTERMEDIATE, scales=TYPICAL_SCALES
):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def draw(low, high, shape):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=generator
        )

    packed = {}
    for name, rows, columns in (
        ("w1", intermediate, hidden),
        ("w3", intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        packed[name] = draw(0, 256, (NUM_EXPERTS, rows, columns // 2))
        packed[f"{name}_scale"] = draw(*scales, (NUM_EXPERTS, rows, columns // 32))
    return DFlyExpertBank(**packed, swiglu_limit=SWIGLU_LIMIT)


def random_inputs(*, num_tokens, seed, hidden=HIDDEN, dtype=torch.float32):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(num_tokens, hidden, device="cuda", generator=generator).to(dtype)
    order = torch.rand(num_tokens, NUM_EXPERTS, device="cuda", generator=generator)
    # Unnormalized, so renormalizing inside the kernel is visible.
    weights = 1.5 * torch.rand(num_tokens, TOP_K, device="cuda", generator=generator)
    return x, order.argsort(dim=-1)[:, :TOP_K], weights


def middle_and_dots(bank, x, expert):
    w1 = decode_fp4_packed(bank.w1[expert], bank.w1_scale[expert])
    w3 = decode_fp4_packed(bank.w3[expert], bank.w3_scale[expert])
    gate, value = x.float() @ w1.T, x.float() @ w3.T
    limit = bank.swiglu_limit
    middle = torch.nn.functional.silu(gate.clamp(max=limit))
    return middle * value.clamp(-limit, limit), gate, value


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestPackedExpertKernel(CustomTestCase):
    def assert_kernel_ran(self, x, expert_ids):
        from sglang.kernels.ops.moe.mxfp4_packed_moe import can_run_mxfp4_packed_moe

        self.assertTrue(
            can_run_mxfp4_packed_moe(x, num_routes=expert_ids.numel()),
            "the bank would fall back to the reference and compare it with itself",
        )

    def compare(self, case, bank, x, expert_ids, weights):
        self.assertFalse(bank.packed_kernel)
        self.assert_kernel_ran(x, expert_ids)
        packed = msgspec.structs.replace(bank, packed_kernel=True)
        reference = bank.apply(x, expert_ids, weights)
        out = packed.apply(x, expert_ids, weights)
        self.assertEqual(out.dtype, x.dtype)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(bool(torch.isfinite(reference).all()))
        reference, out = reference.double(), out.double()
        error = ((out - reference).abs().max() / reference.abs().max()).item()
        tolerance = FP32_TOLERANCE if x.dtype == torch.float32 else BF16_TOLERANCE
        print(f"dfly_fp4_kernel {case}: error {error:.3e}, tolerance {tolerance:.1e}")
        self.assertLessEqual(error, tolerance)

    def test_matches_the_reference_on_the_drafters_geometry(self):
        bank = random_bank(seed=0)
        self.assertEqual((bank.w1[0] & 0x0F).unique().numel(), 16)
        for dtype in (torch.float32, torch.bfloat16):
            for num_tokens in (1, 6, 48):
                with self.subTest(dtype=dtype, num_tokens=num_tokens):
                    x, expert_ids, weights = random_inputs(
                        num_tokens=num_tokens, seed=num_tokens, dtype=dtype
                    )
                    case = f"random {dtype} tokens={num_tokens}"
                    self.compare(case, bank, x, expert_ids, weights)

    def test_the_random_cases_cross_the_swiglu_clamp(self):
        """Guards the case above: without dots on both sides of the limit it would
        pass a kernel with no clamp."""
        bank = random_bank(seed=0)
        x, expert_ids, _ = random_inputs(num_tokens=6, seed=6)
        _, gate, value = middle_and_dots(bank, x, int(expert_ids[0, 0]))
        for dots in (gate, value, -value):
            share = (dots > SWIGLU_LIMIT).float().mean().item()
            self.assertGreater(share, 0.02)
            self.assertLess(share, 0.98)

    def test_matches_the_reference_when_the_width_ends_inside_a_warp_step(self):
        bank = random_bank(seed=1, hidden=96, intermediate=1120)
        x, expert_ids, weights = random_inputs(num_tokens=5, seed=1, hidden=96)
        self.compare("narrow", bank, x, expert_ids, weights)

    def test_tokens_may_share_all_some_or_no_experts(self):
        bank = random_bank(seed=2)
        x, _, weights = random_inputs(num_tokens=4, seed=2)
        routes = {
            "all shared": [[7, 0, 11]] * 4,
            "shared in other slots": [[0, 1, 2], [2, 3, 0], [4, 2, 1], [3, 4, 2]],
            "distinct": [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
            "repeated within a token": [[5, 5, 5], [5, 1, 1], [1, 5, 1], [0, 0, 5]],
        }
        for case, ids in routes.items():
            with self.subTest(case=case):
                expert_ids = torch.tensor(ids, device="cuda")
                self.compare(case, bank, x, expert_ids, weights)

    def test_extreme_scales_match_relative_to_each_outputs_own_terms(self):
        """Scales from 2 ** -126 to 2 ** 100, so one output's error must not hide
        behind another's magnitude."""
        bank = random_bank(seed=3)
        generator = torch.Generator(device="cuda").manual_seed(3)
        for name in ("w1_scale", "w3_scale", "w2_scale"):
            scale = getattr(bank, name)
            scale[:, 0::4], scale[:, 1::4], scale[:, 2::4] = 1, 27, 227
            if name == "w2_scale":
                scale[:, 3::4] = 127
            else:
                scale[:, 3::4].random_(1, 228, generator=generator)
        x, expert_ids, weights = random_inputs(num_tokens=6, seed=3)
        self.assert_kernel_ran(x, expert_ids)
        reference = bank.apply(x, expert_ids, weights).double()
        out = msgspec.structs.replace(bank, packed_kernel=True).apply(
            x, expert_ids, weights
        )
        self.assertTrue(bool(torch.isfinite(reference).all()))

        magnitude = torch.zeros_like(reference)
        for token, ids in enumerate(expert_ids.tolist()):
            for slot, expert in enumerate(ids):
                middle, _, _ = middle_and_dots(bank, x[token], expert)
                w2 = decode_fp4_packed(bank.w2[expert], bank.w2_scale[expert])
                terms = w2.abs().double() @ middle.abs().double()
                magnitude[token] += weights[token, slot].double() * terms
        error = ((out.double() - reference).abs() / magnitude).max().item()
        print(
            f"dfly_fp4_kernel extreme scales: error {error:.3e} of the terms,"
            f" tolerance {FP32_TOLERANCE:.1e}"
        )
        self.assertLessEqual(error, FP32_TOLERANCE)

    def test_a_captured_graph_follows_new_experts(self):
        """The grouping of routes by expert must be redone at replay, not baked in."""
        bank = msgspec.structs.replace(random_bank(seed=4), packed_kernel=True)
        static = random_inputs(num_tokens=6, seed=40)
        self.assert_kernel_ran(static[0], static[1])
        bank.apply(*static)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = bank.apply(*static)
        for seed in (41, 42):
            fresh = random_inputs(num_tokens=6, seed=seed)
            for buffer, value in zip(static, fresh):
                buffer.copy_(value)
            graph.replay()
            self.assertTrue(torch.equal(out, bank.apply(*fresh)))

    def test_more_routes_than_the_kernel_takes_use_the_reference(self):
        from sglang.kernels.ops.moe.mxfp4_packed_moe import (
            MAX_ROUTES,
            can_run_mxfp4_packed_moe,
        )

        bank = random_bank(seed=5, hidden=64, intermediate=96)
        x, expert_ids, weights = random_inputs(
            num_tokens=MAX_ROUTES // TOP_K + 1, seed=5, hidden=64
        )
        self.assertFalse(can_run_mxfp4_packed_moe(x, num_routes=expert_ids.numel()))
        packed = msgspec.structs.replace(bank, packed_kernel=True)
        self.assertTrue(
            torch.equal(
                packed.apply(x, expert_ids, weights), bank.apply(x, expert_ids, weights)
            )
        )


if __name__ == "__main__":
    unittest.main()
