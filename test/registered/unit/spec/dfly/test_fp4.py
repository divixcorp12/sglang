"""Unit tests for srt/speculative/dfly_components/dfly_fp4.py"""

import math
import unittest

import msgspec
import torch

from sglang.srt.speculative.dfly_components.dfly_fp4 import (
    DFlyExpertBank,
    decode_fp4_packed,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# OCP E2M1: bit 3 is the sign, bits 0..2 index the magnitude.
E2M1_VALUES = (
    (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    + (-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
)
CODE_ONE = 2
CODE_MINUS_ONE = 10
SWIGLU_LIMIT = 10.0

# Maximum |output - reference| relative to max |reference|.
FLOAT32_TOLERANCE = 1e-5
BFLOAT16_TOLERANCE = 3e-2
# Maximum absolute error of the hand-computed clamp fixture.
CLAMP_TOLERANCE = 2e-5


def reference_decode(
    weight_i8: torch.Tensor, scale_e8m0: torch.Tensor
) -> torch.Tensor:
    """Scalar table lookup of one packed [out, in / 2] matrix, in float64."""
    rows = []
    for byte_row, scale_row in zip(weight_i8.tolist(), scale_e8m0.tolist()):
        row = []
        for byte in byte_row:
            unsigned = byte % 256
            for code in (unsigned % 16, unsigned // 16):
                exponent = scale_row[len(row) // 32] - 127
                row.append(E2M1_VALUES[code] * 2.0**exponent)
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float64)


def reference_expert(
    x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    """Dense SwiGLU expert with the DFly clamp, for routed and shared experts."""
    gate = x @ w1.T
    gate = torch.where(gate > SWIGLU_LIMIT, SWIGLU_LIMIT, gate)
    value = (x @ w3.T).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    return (gate * torch.sigmoid(gate) * value) @ w2.T


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack [..., in] E2M1 codes to uint8 [..., in / 2], even column low."""
    return (codes[..., 0::2] + 16 * codes[..., 1::2]).to(torch.uint8)


def random_packed(
    *, num_experts: int, out_features: int, in_features: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randint(
        0,
        256,
        (num_experts, out_features, in_features // 2),
        dtype=torch.uint8,
        generator=generator,
    )
    # 2**-4 .. 2**-2 puts part of the pre-activations beyond the clamp.
    scale = torch.randint(
        123,
        126,
        (num_experts, out_features, in_features // 32),
        dtype=torch.uint8,
        generator=generator,
    )
    return weight, scale


class TestDecodeFp4Packed(CustomTestCase):
    def assert_decodes_to(self, weight_i8, scale_e8m0, expected):
        decoded = decode_fp4_packed(weight_i8, scale_e8m0)
        self.assertTrue(decoded.is_floating_point())
        self.assertEqual(decoded.shape, expected.shape)
        torch.testing.assert_close(decoded.double(), expected, rtol=0.0, atol=0.0)

    def test_every_byte_value_decodes_low_nibble_first(self):
        # 256 bytes hold all 16 codes in both positions, half of them negative
        # as int8.
        weight = torch.arange(256, dtype=torch.uint8).view(torch.int8)
        weight = weight.reshape(1, 256)
        scale = torch.full((1, 16), 127, dtype=torch.uint8)
        expected = torch.tensor(
            [
                [
                    E2M1_VALUES[code]
                    for byte in range(256)
                    for code in (byte % 16, byte // 16)
                ]
            ],
            dtype=torch.float64,
        )
        self.assert_decodes_to(weight, scale, expected)

    def test_each_scale_covers_32_columns_of_its_own_row(self):
        exponent_bytes = ((126, 128, 130), (131, 125, 127))
        weight = torch.full((2, 48), CODE_ONE * 17, dtype=torch.int8)
        scale = torch.tensor(exponent_bytes, dtype=torch.uint8)
        expected = torch.tensor(
            [
                [2.0 ** (byte - 127) for byte in row for _ in range(32)]
                for row in exponent_bytes
            ],
            dtype=torch.float64,
        )
        self.assert_decodes_to(weight, scale, expected)

    def test_scale_byte_is_a_biased_exponent(self):
        for exponent_byte in (0, 1, 63, 126, 127, 128, 191, 254):
            for code, sign in ((CODE_ONE, 1.0), (CODE_MINUS_ONE, -1.0)):
                with self.subTest(exponent_byte=exponent_byte, sign=sign):
                    weight = torch.full((1, 16), code * 17, dtype=torch.uint8)
                    scale = torch.tensor([[exponent_byte]], dtype=torch.uint8)
                    expected = torch.full(
                        (1, 32),
                        sign * 2.0 ** (exponent_byte - 127),
                        dtype=torch.float64,
                    )
                    self.assert_decodes_to(weight.view(torch.int8), scale, expected)


class TestDFlyExpertBank(CustomTestCase):
    NUM_EXPERTS = 5
    HIDDEN = 64
    INTERMEDIATE = 96

    @classmethod
    def setUpClass(cls):
        shapes = {
            "w1": (cls.INTERMEDIATE, cls.HIDDEN),
            "w3": (cls.INTERMEDIATE, cls.HIDDEN),
            "w2": (cls.HIDDEN, cls.INTERMEDIATE),
        }
        packed = {}
        cls.dense = {}
        for seed, (name, (out_features, in_features)) in enumerate(shapes.items()):
            weight, scale = random_packed(
                num_experts=cls.NUM_EXPERTS,
                out_features=out_features,
                in_features=in_features,
                seed=seed,
            )
            packed[name] = weight
            packed[f"{name}_scale"] = scale
            cls.dense[name] = [
                reference_decode(expert_weight, expert_scale)
                for expert_weight, expert_scale in zip(weight, scale)
            ]
        cls.bank = DFlyExpertBank(**packed, swiglu_limit=SWIGLU_LIMIT)
        cls.x = torch.randn(
            4, cls.HIDDEN, generator=torch.Generator().manual_seed(11)
        )
        # Expert 2 is shared by all tokens in different slots and expert 4 is
        # unused by the first two.
        cls.expert_ids = torch.tensor([[0, 1, 2], [2, 3, 0], [4, 2, 1], [3, 4, 2]])
        # Unnormalized, so renormalizing inside the bank is visible.
        cls.weights = torch.tensor(
            [[0.9, 0.4, 0.2], [0.1, 0.7, 0.5], [1.3, 0.0, 0.2], [0.6, 0.3, 0.8]]
        )

    def reference_apply(self, x):
        outputs = []
        for token, ids, weights in zip(
            x.double(), self.expert_ids.tolist(), self.weights.double()
        ):
            outputs.append(
                sum(
                    weight
                    * reference_expert(
                        token,
                        self.dense["w1"][expert],
                        self.dense["w3"][expert],
                        self.dense["w2"][expert],
                    )
                    for expert, weight in zip(ids, weights)
                )
            )
        return torch.stack(outputs)

    def test_apply_matches_dense_decode_of_selected_experts(self):
        for dtype, tolerance in (
            (torch.float32, FLOAT32_TOLERANCE),
            (torch.bfloat16, BFLOAT16_TOLERANCE),
        ):
            with self.subTest(dtype=dtype):
                x = self.x.to(dtype)
                out = self.bank.apply(x, self.expert_ids, self.weights)
                expected = self.reference_apply(x)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(out.shape, expected.shape)
                error = (out.double() - expected).abs().max() / expected.abs().max()
                print(
                    f"dfly_fp4 apply {dtype}: max relative error {error.item():.3e},"
                    f" tolerance {tolerance:.0e}"
                )
                self.assertLessEqual(error.item(), tolerance)

    def test_a_packed_kernel_bank_off_the_gpu_uses_the_torch_path(self):
        """The served default asks for the GPU kernel; a CPU bank must still work."""
        bank = msgspec.structs.replace(self.bank, packed_kernel=True)
        self.assertFalse(bank.can_capture(self.x, num_selected=3))
        out = bank.apply(self.x, self.expert_ids, self.weights)
        expected = self.bank.apply(self.x, self.expert_ids, self.weights)
        self.assertTrue(torch.equal(out, expected))

    def test_swiglu_clamps_gate_above_and_value_on_both_sides(self):
        identity = torch.eye(32, dtype=torch.long)
        w1 = pack_codes(identity * CODE_ONE)[None]
        w3 = pack_codes(identity * CODE_MINUS_ONE)[None]
        scale = torch.full((1, 32, 1), 127, dtype=torch.uint8)
        bank = DFlyExpertBank(
            w1=w1,
            w1_scale=scale,
            w3=w3,
            w3_scale=scale,
            w2=w1,
            w2_scale=scale,
            swiglu_limit=SWIGLU_LIMIT,
        )
        inputs = [20.0, -20.0, 5.0, -5.0]
        x = torch.zeros(1, 32)
        x[0, : len(inputs)] = torch.tensor(inputs)
        out = bank.apply(
            x, torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1)
        )

        def silu(value):
            return value / (1.0 + math.exp(-value))

        # A gate clamped below as well would give 4.5e-3 instead of 4e-7 at -20.
        expected = torch.zeros(1, 32)
        expected[0, : len(inputs)] = torch.tensor(
            [
                silu(10.0) * -10.0,
                silu(-20.0) * 10.0,
                silu(5.0) * -5.0,
                silu(-5.0) * 5.0,
            ]
        )
        torch.testing.assert_close(out, expected, rtol=0.0, atol=CLAMP_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
