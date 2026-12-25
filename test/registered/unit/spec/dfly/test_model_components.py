"""DFly2 draft components against the test-local reference on random weights."""

import unittest

import model_reference as ref
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BATCH = 2


def _randn(seed, *shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _positions(slots=ref.BLOCK):
    return torch.tensor([[3], [70001]]) + torch.arange(slots)


class TestDFlyFusion(CustomTestCase):
    def test_slot_zero_fusion(self):
        """Turns red if the norms, the concat order or the gate are swapped."""
        model, weights, _ = ref.build_model()
        for dtype, tol in ((torch.float32, ref.FP32_TOL), (torch.bfloat16, ref.BF16_TOL)):
            if dtype == torch.bfloat16:
                weights = ref.cast_dense_to_bf16(model, weights)
            embed = _randn(1, BATCH, ref.HIDDEN).to(dtype)
            target = _randn(2, BATCH, ref.HIDDEN).to(dtype)
            ref.assert_close(
                self,
                f"fusion[{dtype}]",
                model.mtp_fusion.fuse(embed=embed, target_hidden=target),
                ref.fuse(weights, embed, target),
                tol,
            )


class TestDFlyHyperConnection(CustomTestCase):
    def test_coefficients_stay_fp32_on_bf16_streams(self):
        """Turns red on a wrong pre/post/comb split or scale, a transposed comb, a
        different sinkhorn schedule, or mixing carried out in BF16."""
        model, weights, _ = ref.build_model()
        weights = ref.cast_dense_to_bf16(model, weights)
        streams = _randn(3, BATCH, ref.BLOCK, ref.HC_MULT, ref.HIDDEN).bfloat16()
        actual = model.layers[0].hc_attn.coefficients(streams)
        expected = ref.hc_coefficients(weights, "layers.0.hc_attn", streams)
        for name, got, want in zip(("pre", "post", "comb"), actual, expected):
            ref.assert_close(self, f"hc_{name}", got, want, ref.FP32_TOL)

    def test_collapse_and_expand(self):
        """Turns red if expand reads comb as [from, to] or post scales the residual."""
        model, _, _ = ref.build_model()
        hc = model.layers[0].hc_attn
        streams = _randn(4, BATCH, ref.BLOCK, ref.HC_MULT, ref.HIDDEN).bfloat16()
        out = _randn(5, BATCH, ref.BLOCK, ref.HIDDEN).bfloat16()
        pre = _randn(6, BATCH, ref.BLOCK, ref.HC_MULT)
        post = _randn(7, BATCH, ref.BLOCK, ref.HC_MULT)
        comb = _randn(8, BATCH, ref.BLOCK, ref.HC_MULT, ref.HC_MULT)
        ref.assert_close(
            self,
            "hc_collapse",
            hc.collapse(streams=streams, pre=pre),
            ref.collapse(streams, pre),
            ref.BF16_TOL,
        )
        ref.assert_close(
            self,
            "hc_expand",
            hc.expand(out=out, residual=streams, post=post, comb=comb),
            ref.expand(out, streams, post, comb),
            ref.BF16_TOL,
        )


class TestDFlyAttention(CustomTestCase):
    def setUp(self):
        self.model, self.weights, _ = ref.build_model()
        self.attn = self.model.layers[1].attn
        self.prefix = "layers.1.attn"
        self.x = _randn(9, BATCH, ref.BLOCK, ref.HIDDEN)
        keys, mask = ref.random_context(torch.Generator().manual_seed(10), BATCH)
        self.keys, self.mask = keys[:, 1], mask[:, 1]

    def test_rope_and_inverse(self):
        """Turns red on wrong YaRN frequencies, channel pairing, rotated span or an
        inverse that is not the conjugate."""
        x = _randn(11, BATCH, ref.BLOCK, ref.HEADS, ref.HEAD_DIM)
        positions = _positions()
        for inverse in (False, True):
            ref.assert_close(
                self,
                f"rope[inverse={inverse}]",
                self.attn.rotate(x=x, positions=positions, inverse=inverse),
                ref.rotate(x, positions, inverse=inverse),
                ref.FP32_TOL,
            )

    def test_query_and_block_keys(self):
        positions = _positions()
        ref.assert_close(
            self,
            "attn_query",
            self.attn.query(x=self.x, positions=positions),
            ref.attention_query(self.weights, self.prefix, self.x, positions),
            ref.FP32_TOL,
        )
        ref.assert_close(
            self,
            "attn_block_keys",
            self.attn.block_keys(x=self.x, positions=positions),
            ref.attention_block_keys(self.weights, self.prefix, self.x, positions),
            ref.FP32_TOL,
        )

    def test_masked_keys_and_zero_sink(self):
        """Turns red if masked entries are read or the sink leaves the denominator."""
        query = _randn(12, BATCH, ref.BLOCK, ref.HEADS, ref.HEAD_DIM)
        sink = self.weights[f"{self.prefix}.attn_sink"]
        expected = ref.context_read(query, self.keys, self.mask, sink)
        poisoned = self.keys.masked_fill(~self.mask[..., None], 100.0)
        ref.assert_close(
            self,
            "attn_attend",
            self.attn.attend(query=query, keys=poisoned, mask=self.mask),
            expected,
            ref.FP32_TOL,
        )

    def test_grouped_output_projection(self):
        """Turns red if wo_a's groups are read in head-major or transposed order."""
        o = _randn(13, BATCH, ref.BLOCK, ref.HEADS, ref.HEAD_DIM)
        ref.assert_close(
            self,
            "attn_output",
            self.attn.project_output(o),
            ref.project_output(
                o,
                self.weights[f"{self.prefix}.wo_a.weight"],
                self.weights[f"{self.prefix}.wo_b.weight"],
            ),
            ref.FP32_TOL,
        )

    def test_attention_forward(self):
        positions = _positions()
        for dtype, tol in ((torch.float32, ref.FP32_TOL), (torch.bfloat16, ref.BF16_TOL)):
            weights = self.weights
            if dtype == torch.bfloat16:
                weights = ref.cast_dense_to_bf16(self.model, weights)
            x, keys = self.x.to(dtype), self.keys.to(dtype)
            ref.assert_close(
                self,
                f"attention[{dtype}]",
                self.attn(
                    x=x,
                    positions=positions,
                    context_keys=keys,
                    context_mask=self.mask,
                ),
                ref.attention(weights, self.prefix, x, positions, keys, self.mask),
                tol,
            )


class TestDFlyMoE(CustomTestCase):
    def test_bias_selects_but_does_not_weight(self):
        """Turns red if the selection bias enters the weights, is ignored for
        selection, or the weights are not normalized before the 1.5 scale."""
        model, _, _ = ref.build_model()
        moe = model.layers[0].ffn
        logits = torch.tensor([3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])
        with torch.no_grad():
            moe.gate.weight.zero_()
            moe.gate.weight[:, 0] = logits
            moe.gate.bias.zero_()
            moe.gate.bias[5:] = 10.0
        x = torch.zeros(1, ref.HIDDEN)
        x[0, 0] = 1.0
        ids, weights = moe.route(x)
        order = ids[0].argsort()
        self.assertEqual(ids[0][order].tolist(), [5, 6, 7])
        scores = torch.log1p(torch.exp(logits[5:])).sqrt()
        ref.assert_close(
            self,
            "router_weights",
            weights[0][order],
            scores / scores.sum() * ref.ROUTED_SCALE,
            ref.FP32_TOL,
        )

    def test_shared_expert_is_clamped(self):
        """AngelSpec's config alone confirms the shared-expert clamp. Turns red if
        either SwiGLU branch of the shared expert is left unclamped."""
        model, weights, _ = ref.build_model()
        x = 40.0 * _randn(14, 8, ref.HIDDEN)
        up = ref.linear(x, weights["layers.0.ffn.shared_experts.w1.weight"])
        gate = ref.linear(x, weights["layers.0.ffn.shared_experts.w3.weight"])
        self.assertGreater(up.max().item(), ref.SWIGLU_LIMIT)
        self.assertLess(gate.min().item(), -ref.SWIGLU_LIMIT)
        ref.assert_close(
            self,
            "shared_expert",
            model.layers[0].ffn.shared(x),
            ref.shared_expert(weights, "layers.0.ffn", x),
            ref.COMPOSED_TOL,
        )

    def test_router_and_experts(self):
        model, weights, experts = ref.build_model()
        x = _randn(15, BATCH, ref.BLOCK, ref.HIDDEN)
        ref.assert_close(
            self,
            "moe",
            model.layers[2].ffn(x),
            ref.moe(weights, "layers.2.ffn", experts[2], x),
            ref.FP32_TOL,
        )


class TestDFlyLayer(CustomTestCase):
    def test_delayed_collapse_with_carried_pre_mix(self):
        """Turns red if a collapse uses the current pre-mix instead of the delayed
        one, or the layer returns the attention pre-mix."""
        model, weights, experts = ref.build_model()
        streams = _randn(16, BATCH, ref.BLOCK, ref.HC_MULT, ref.HIDDEN)
        pre_mix = _randn(17, BATCH, ref.BLOCK, ref.HC_MULT).sigmoid()
        keys, mask = ref.random_context(torch.Generator().manual_seed(18), BATCH)
        positions = _positions()
        actual = model.layers[1](
            streams=streams,
            pre_mix=pre_mix,
            positions=positions,
            context_keys=keys[:, 1],
            context_mask=mask[:, 1],
        )
        expected = ref.layer(
            weights, 1, experts[1], streams, pre_mix, positions, keys[:, 1], mask[:, 1]
        )
        for name, got, want in zip(("streams", "pre_mix"), actual, expected):
            ref.assert_close(self, f"layer_{name}", got, want, ref.COMPOSED_TOL)


class TestDFlyCorrection(CustomTestCase):
    SLOT = 2

    def setUp(self):
        self.model, self.weights, _ = ref.build_model()
        self.correction = self.model.hidden_correction
        self.hidden = _randn(19, BATCH, ref.HIDDEN)
        self.previous = _randn(20, BATCH, ref.HIDDEN)
        self.inputs = ref.correction_inputs(self.weights, self.hidden, self.previous)
        self.positions = _positions()[:, self.SLOT]
        self.earlier_keys = _randn(21, BATCH, self.SLOT, ref.HEAD_DIM)
        self.prefix_keys = _randn(22, BATCH, self.SLOT + 1, ref.HEAD_DIM)
        keys, mask = ref.random_context(torch.Generator().manual_seed(23), BATCH)
        self.keys, self.mask = keys[:, -1], mask[:, -1]

    def test_inputs_and_mlp(self):
        """Turns red if the hidden and previous-embedding halves are swapped."""
        ref.assert_close(
            self,
            "correction_inputs",
            self.correction.correction_inputs(
                hidden=self.hidden, previous_embedding=self.previous
            ),
            self.inputs,
            ref.FP32_TOL,
        )
        ref.assert_close(
            self,
            "correction_mlp",
            self.correction.mlp(self.inputs),
            ref.correction_mlp(self.weights, self.inputs),
            ref.FP32_TOL,
        )

    def test_query_and_block_key(self):
        attentive = self.correction.attention
        ref.assert_close(
            self,
            "correction_query",
            attentive.query(inputs=self.inputs, positions=self.positions),
            ref.correction_query(self.weights, self.inputs, self.positions),
            ref.FP32_TOL,
        )
        ref.assert_close(
            self,
            "correction_block_key",
            attentive.block_key(inputs=self.inputs, positions=self.positions),
            ref.correction_block_key(self.weights, self.inputs, self.positions),
            ref.FP32_TOL,
        )

    def test_context_and_gated_prefix_reads(self):
        """Turns red if the relative bias runs s-t backwards, the gate takes another
        slot's bias, or the two reads share a sink."""
        attentive = self.correction.attention
        query = _randn(24, BATCH, ref.HEADS, ref.HEAD_DIM)
        ref.assert_close(
            self,
            "correction_context_read",
            attentive.context_read(
                query=query, context_keys=self.keys, context_mask=self.mask
            ),
            ref.correction_context_read(self.weights, query, self.keys, self.mask),
            ref.FP32_TOL,
        )
        ref.assert_close(
            self,
            "correction_block_read",
            attentive.block_read(
                query=query, prefix_keys=self.prefix_keys, inputs=self.inputs
            ),
            ref.correction_block_read(
                self.weights, query, self.prefix_keys, self.inputs
            ),
            ref.FP32_TOL,
        )

    def test_corrected_hidden_and_appended_key(self):
        """Turns red if the slot's own key is missing from the prefix or the delta
        drops the MLP, the attentive read or the hidden residual."""
        context = dict(context_keys=self.keys, context_mask=self.mask)
        actual, actual_keys = self.correction(
            hidden=self.hidden,
            previous_embedding=self.previous,
            positions=self.positions,
            prefix_keys=self.earlier_keys,
            **context,
        )
        expected, expected_keys = ref.correct_slot(
            self.weights,
            self.hidden,
            self.previous,
            self.positions,
            self.earlier_keys,
            self.keys,
            self.mask,
        )
        ref.assert_close(
            self, "correction_keys", actual_keys, expected_keys, ref.FP32_TOL
        )
        ref.assert_close(self, "corrected", actual, expected, ref.FP32_TOL)


if __name__ == "__main__":
    unittest.main()
