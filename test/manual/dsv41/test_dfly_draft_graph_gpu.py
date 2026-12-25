"""The DFLY draft block replayed from its CUDA graph, against the same block run eagerly.

A tiny drafter with packed FP4 experts drafts through the real proposer, request
state and sampler; only the context read is a fake.
"""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
import torch
from torch import nn

from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
    get_or_create_global_graph_memory_pool,
)
from sglang.srt.speculative.dfly_components.dfly_fp4 import (
    DFlyExpertBank,
    decode_fp4_packed,
)
from sglang.srt.speculative.dfly_components.dfly_loader import _FP32_NAMES
from sglang.srt.speculative.dfly_components.dfly_model import (
    DFlyAttentionShape,
    DFlyDraftModel,
    DFlyRopeConfig,
)
from sglang.srt.speculative.dfly_components.dfly_proposer import DFlyBlockProposer
from sglang.srt.speculative.dfly_components.dfly_state import DFlyRequestState
from sglang.test.test_utils import CustomTestCase

HIDDEN = 64
EXPERT_DIM = 32
NUM_EXPERTS = 8
TOP_K = 3
NUM_LAYERS = 3
HEAD_DIM = 16
BLOCK_SIZE = 6
VOCAB_SIZE = 512
NUM_KEYS = 9
TOPK_WIDTH = 4
CONTEXT_LEN = 4096
CAPTURED = (1, 2, 4)
CUDA = torch.device("cuda")

# (atol, rtol) of the CPU suite's composed-model comparison (model_reference.py).
REFERENCE_TOLERANCE = (1e-4, 1e-4)

GREEDY, SAMPLED = (0.8, 1), (0.8, 50)


def draw_bank(generator):
    packed = {}
    for name, rows, columns in (
        ("w1", EXPERT_DIM, HIDDEN),
        ("w3", EXPERT_DIM, HIDDEN),
        ("w2", HIDDEN, EXPERT_DIM),
    ):
        for suffix, span, width in (("", (0, 256), 2), ("_scale", (123, 126), 32)):
            packed[name + suffix] = torch.randint(
                *span, (NUM_EXPERTS, rows, columns // width), generator=generator
            ).to(CUDA, torch.uint8)
    return DFlyExpertBank(**packed, swiglu_limit=10.0, packed_kernel=True)


class GatheredDenseExperts:
    """A bank of another weight format: the same maths over dense weights, gathered
    by expert id in fixed shapes."""

    def __init__(self, bank):
        self.limit = bank.swiglu_limit
        self.w1, self.w3, self.w2 = (
            decode_fp4_packed(getattr(bank, name), getattr(bank, f"{name}_scale"))
            for name in ("w1", "w3", "w2")
        )

    def can_capture(self, x, *, num_selected):
        return True

    def apply(self, x, expert_ids, weights):
        w1, w3, w2 = (w[expert_ids] for w in (self.w1, self.w3, self.w2))
        gate = torch.einsum("tkih,th->tki", w1, x.float()).clamp(max=self.limit)
        value = torch.einsum("tkih,th->tki", w3, x.float())
        middle = nn.functional.silu(gate) * value.clamp(-self.limit, self.limit)
        out = torch.einsum("tkhi,tki,tk->th", w2, middle, weights.float())
        return out.to(x.dtype)


def build_model(*, dense_dtype=torch.bfloat16):
    generator = torch.Generator().manual_seed(0)
    model = DFlyDraftModel(
        shape=DFlyAttentionShape(
            hidden_size=HIDDEN,
            num_heads=4,
            head_dim=HEAD_DIM,
            rope_dim=8,
            q_lora_rank=6,
            o_groups=2,
            o_lora_rank=3,
            rms_eps=1e-20,
            rope=DFlyRopeConfig(
                theta=160000.0,
                original_seq_len=65536,
                factor=16.0,
                beta_fast=32.0,
                beta_slow=1.0,
            ),
        ),
        hc_mult=4,
        sinkhorn_iters=20,
        hc_eps=1e-6,
        num_experts=NUM_EXPERTS,
        expert_top_k=TOP_K,
        expert_intermediate_size=EXPERT_DIM,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        correction_intermediate_size=10,
        max_block_slots=16,
        block_size=BLOCK_SIZE,
        mask_token_id=VOCAB_SIZE - 1,
        routed_experts=[draw_bank(generator) for _ in range(NUM_LAYERS)],
    )
    embed_tokens = nn.Embedding(VOCAB_SIZE, HIDDEN)
    lm_head = nn.Linear(HIDDEN, VOCAB_SIZE, bias=False)
    named = [
        *model.named_parameters(),
        ("embed_tokens.weight", embed_tokens.weight),
        ("lm_head.weight", lm_head.weight),
    ]
    for name, parameter in named:
        values = torch.randn(parameter.shape, generator=generator)
        if "norm.weight" in name:
            values = 1 + 0.1 * values
        elif name != "embed_tokens.weight":
            values = values * (2 / math.sqrt(parameter.shape[-1]))
        dtype = torch.float32 if name.endswith(_FP32_NAMES) else dense_dtype
        parameter.data = values.to(CUDA, dtype)
        parameter.requires_grad_(False)
    model.attach_shared_modules(embed_tokens, lm_head)
    return model.eval()


class FakeContextReader:
    """Random keys that follow the anchors, with holes in the mask."""

    def __init__(self, *, num_keys=NUM_KEYS, dtype=torch.bfloat16):
        self.num_keys, self.dtype = num_keys, dtype

    def __call__(self, req_pool_indices, anchors, topk, topk_lens):
        shape = (len(anchors), NUM_LAYERS, self.num_keys)
        generator = torch.Generator().manual_seed(int(anchors.sum()))
        keys = torch.randn(*shape, HEAD_DIM, generator=generator)
        mask = torch.ones(shape, dtype=torch.bool)
        mask[:, :, 1] = False
        mask[-1, :, -2:] = False
        return keys.to(CUDA, self.dtype), mask.to(CUDA)


class Drafter:
    """A proposer with its own request state and noise counter, seeded alike."""

    def __init__(self, model, *, reader=None, hidden_dtype=torch.bfloat16):
        self.model = model
        self.state = DFlyRequestState(
            num_rows=16,
            hidden_size=HIDDEN,
            num_paired_layers=NUM_LAYERS,
            topk_width=TOPK_WIDTH,
            hidden_dtype=hidden_dtype,
            device=CUDA,
        )
        self.reader = reader or FakeContextReader()
        self.proposer = DFlyBlockProposer(
            draft_model=model,
            state=self.state,
            gather_context=lambda *args: self.reader(*args),
            context_len=CONTEXT_LEN,
            random_seed=7,
            device=CUDA,
        )

    def draft(self, *, step, params):
        """One step whose inputs follow ``step``; ``params`` is (temperature,
        top_k) per entry. Returns clones: a replay reuses its outputs."""
        bs = len(params)
        rows = list(range(1, bs + 1))
        rids = [f"r{row}" for row in rows]
        anchors = [100 * step + 7 * row for row in rows]
        generator = torch.Generator().manual_seed(step)
        claim = dict(rows=rows, request_ids=rids, anchors=[a - 1 for a in anchors])
        self.state.claim(**claim)
        self.state.publish(
            **claim,
            new_anchors=anchors,
            capture_rows=rows,
            target_hidden=torch.randn(16, HIDDEN, generator=generator).to(
                CUDA, self.state.target_hidden.dtype
            ),
            topk=torch.zeros(NUM_LAYERS, 16, TOPK_WIDTH, dtype=torch.int32).cuda(),
            topk_lens=torch.ones(NUM_LAYERS, 16, dtype=torch.int32).cuda(),
        )
        temperatures, top_ks = zip(*params)
        proposal = self.proposer.propose(
            batch=SimpleNamespace(
                reqs=[SimpleNamespace(rid=rid) for rid in rids],
                req_pool_indices=torch.tensor(rows, device=CUDA),
                req_pool_indices_cpu=torch.tensor(rows),
                seq_lens=torch.tensor(anchors, device=CUDA),
                seq_lens_cpu=torch.tensor(anchors),
            ),
            draft_input=SimpleNamespace(
                bonus_tokens=torch.randint(
                    0, VOCAB_SIZE, (bs,), generator=generator
                ).cuda()
            ),
            verify_window=SimpleNamespace(),
            bs=bs,
            device=CUDA,
            sampling_info=SimpleNamespace(
                temperatures=torch.tensor(temperatures, device=CUDA),
                top_ks=torch.tensor(top_ks, device=CUDA),
            ),
        )
        assert proposal.verify_lens is None, "every row must be live"
        return proposal.draft_block

    def draft_copy(self, **kwargs):
        block = self.draft(**kwargs)
        return block.draft_tokens.clone(), block.corrected_logits.clone()


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestDFlyDraftGraph(CustomTestCase):
    def setUp(self):
        self.model = build_model()
        self.graphed, self.eager = Drafter(self.model), Drafter(self.model)
        self.addCleanup(self.graphed.proposer.release_graphs)

    def capture(self, batch_sizes=CAPTURED):
        """Capture, then watch the eager draft block: a replay never calls it."""
        captured = self.graphed.proposer.capture_graphs(batch_sizes)
        patcher = mock.patch.object(
            self.model, "draft_block", wraps=self.model.draft_block
        )
        self.eager_calls = patcher.start()
        self.addCleanup(patcher.stop)
        return captured

    def draft_graphed(self, *, replays, **kwargs):
        self.eager_calls.reset_mock()
        tokens, logits = self.graphed.draft_copy(**kwargs)
        self.assertEqual(self.eager_calls.call_count, 0 if replays else 1)
        return tokens, logits

    def assert_same_draft(self, actual, expected):
        self.assertEqual(actual[0].tolist(), expected[0].tolist())
        self.assertEqual(actual[1].dtype, expected[1].dtype)
        self.assertTrue(torch.equal(actual[1], expected[1]))

    def test_replays_equal_the_eager_block_step_after_step(self):
        self.assertEqual(self.capture(), CAPTURED)
        cases = {
            "greedy": [GREEDY],
            "sampled": [SAMPLED, SAMPLED],
            "mixed": [GREEDY, SAMPLED, GREEDY, SAMPLED],
        }
        for case, params in cases.items():
            with self.subTest(case=case):
                previous = None
                for step in (1, 2, 3):
                    kwargs = dict(step=step, params=params)
                    replayed = self.draft_graphed(replays=True, **kwargs)
                    self.assert_same_draft(replayed, self.eager.draft_copy(**kwargs))
                    if previous is not None:
                        self.assertFalse(torch.equal(replayed[1], previous[1]))
                        self.assertNotEqual(replayed[0].tolist(), previous[0].tolist())
                    previous = replayed

    def test_replays_draw_new_noise_for_the_same_inputs(self):
        self.capture()
        hot = [(50.0, 50)] * 4
        first, _ = self.draft_graphed(replays=True, step=1, params=hot)
        second, _ = self.draft_graphed(replays=True, step=1, params=hot)
        self.assertNotEqual(first.tolist(), second.tolist())

    def test_replays_match_the_torch_reference_experts(self):
        fp32 = dict(dtype=torch.float32)
        kernel, reference = (build_model(dense_dtype=torch.float32) for _ in range(2))
        for layer in reference.layers:
            layer.ffn.routed_experts = msgspec.structs.replace(
                layer.ffn.routed_experts, packed_kernel=False
            )
        graphed, eager = (
            Drafter(model, reader=FakeContextReader(**fp32), hidden_dtype=torch.float32)
            for model in (kernel, reference)
        )
        self.addCleanup(graphed.proposer.release_graphs)
        self.assertEqual(graphed.proposer.capture_graphs(CAPTURED), CAPTURED)
        atol, rtol = REFERENCE_TOLERANCE
        for params in ([GREEDY], [SAMPLED] * 4):
            tokens, logits = graphed.draft_copy(step=1, params=params)
            want_tokens, want_logits = eager.draft_copy(step=1, params=params)
            error = (logits - want_logits).abs()
            print(
                f"dfly_draft_graph bs={len(params)}: max abs error"
                f" {error.max().item():.3e}, max logit"
                f" {want_logits.abs().max().item():.3e}, atol={atol} rtol={rtol}"
            )
            self.assertTrue(bool((error <= atol + rtol * want_logits.abs()).all()))
            self.assertEqual(tokens.tolist(), want_tokens.tolist())

    def test_a_shape_without_a_graph_drafts_eagerly(self):
        self.capture()
        three = dict(step=1, params=[GREEDY] * 3)
        self.assert_same_draft(
            self.draft_graphed(replays=False, **three), self.eager.draft_copy(**three)
        )
        wider = FakeContextReader(num_keys=NUM_KEYS + 2)
        self.graphed.reader = self.eager.reader = wider
        two = dict(step=2, params=[GREEDY] * 2)
        self.assert_same_draft(
            self.draft_graphed(replays=False, **two), self.eager.draft_copy(**two)
        )

    def test_experts_that_read_ids_on_the_host_are_not_captured(self):
        ffn = self.model.layers[1].ffn
        ffn.routed_experts = msgspec.structs.replace(
            ffn.routed_experts, packed_kernel=False
        )
        self.assertEqual(self.capture(), ())
        self.draft_graphed(replays=False, step=1, params=[GREEDY])

    def test_a_bank_of_another_format_replays_without_graph_changes(self):
        fp32 = dict(dtype=torch.float32)
        reference, self.model = (
            build_model(dense_dtype=torch.float32) for _ in range(2)
        )
        for packed, dense in zip(reference.layers, self.model.layers):
            bank = packed.ffn.routed_experts
            dense.ffn.routed_experts = GatheredDenseExperts(bank)
            packed.ffn.routed_experts = msgspec.structs.replace(
                bank, packed_kernel=False
            )
        self.graphed, eager, fp4 = (
            Drafter(model, reader=FakeContextReader(**fp32), hidden_dtype=torch.float32)
            for model in (self.model, self.model, reference)
        )
        self.addCleanup(self.graphed.proposer.release_graphs)
        self.assertEqual(self.capture(), CAPTURED)
        atol, rtol = REFERENCE_TOLERANCE
        for step in (1, 2):
            kwargs = dict(step=step, params=[GREEDY, SAMPLED])
            replayed = self.draft_graphed(replays=True, **kwargs)
            self.assert_same_draft(replayed, eager.draft_copy(**kwargs))
            tokens, logits = fp4.draft_copy(**kwargs)
            error = (replayed[1] - logits).abs()
            print(f"dfly_draft_graph dense bank: {error.max().item():.3e}")
            self.assertTrue(bool((error <= atol + rtol * logits.abs()).all()))
            self.assertEqual(replayed[0].tolist(), tokens.tolist())

    def test_a_draft_outlives_another_graph_of_the_shared_pool(self):
        """The target's verify graph replays between a draft and its acceptance."""
        verify = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            verify,
            pool=get_or_create_global_graph_memory_pool(torch.cuda),
            stream=get_or_create_global_graph_capture_stream(),
        ):
            for exponent in range(8, 25):
                torch.full((2**exponent,), 171, dtype=torch.uint8, device=CUDA)
        self.addCleanup(verify.reset)
        self.capture()

        block = self.graphed.draft(step=1, params=[SAMPLED] * 4)
        verify.replay()

        expected = self.eager.draft_copy(step=1, params=[SAMPLED] * 4)
        self.assert_same_draft((block.draft_tokens, block.corrected_logits), expected)

    def test_released_graphs_draft_eagerly_until_the_next_capture(self):
        self.capture((2,))
        self.graphed.proposer.release_graphs()
        for replays in (False, True):
            if replays:
                self.assertEqual(self.graphed.proposer.capture_graphs((2,)), (2,))
            kwargs = dict(step=1, params=[SAMPLED] * 2)
            self.assert_same_draft(
                self.draft_graphed(replays=replays, **kwargs),
                self.eager.draft_copy(**kwargs),
            )


if __name__ == "__main__":
    unittest.main()
