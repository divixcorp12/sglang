"""Unit tests for srt/speculative/dfly_components/dfly_worker.py

The target forward, the draft loader and the context read are fakes; the
proposer, the capture, the request state, the verify executor and the accept are
real. Every verify row's hidden state and picks name their step and row.
"""

import json
import os
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Callable
from unittest import mock

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dfly_components import dfly_worker
from sglang.srt.speculative.dfly_components.dfly_routes import read_draft_inputs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BLOCK_SIZE = 6
NUM_DRAFTS = BLOCK_SIZE - 1
MASK_TOKEN_ID = 250
VOCAB_SIZE = 256
HIDDEN_SIZE = 4
TOPK_WIDTH = 16
PAIRED_LAYERS = (28, 32, 36)
DRAFTS = [101, 102, 103, 104, 105]
CPU = torch.device("cpu")


def setUpModule():
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))


def verify_marker(step: int, row: int) -> int:
    # Small enough to stay exact if the state keeps hidden states in bf16.
    return step * 16 + row


class FakeDraft(nn.Module):
    block_size = BLOCK_SIZE
    mask_token_id = MASK_TOKEN_ID

    def __init__(self):
        super().__init__()
        self.layers: list = []
        self.shared: tuple = ()
        self.seen = {}

    def attach_shared_modules(self, embed_tokens, lm_head):
        self.shared = (embed_tokens, lm_head)

    def draft_block(
        self,
        bonus_tokens,
        target_hidden,
        anchors,
        context_keys,
        context_mask,
        sample_fn,
    ):
        for anchor, hidden in zip(anchors.tolist(), target_hidden[:, 0].tolist()):
            self.seen[anchor] = hidden
        tokens, logits = [], []
        for slot, token in enumerate(DRAFTS, start=1):
            step_logits = torch.zeros((len(bonus_tokens), VOCAB_SIZE))
            step_logits[:, token] = 1000.0
            logits.append(step_logits)
            tokens.append(sample_fn(logits=step_logits, slot=slot))
        return torch.stack(tokens, dim=1), torch.stack(logits, dim=1)


class FakeContextReader:
    def __init__(self):
        self.picks = {}
        self.num_reads = 0

    def __call__(self, pool, backend, req_pool_indices, anchors, topk, topk_lens):
        self.num_reads += 1
        for entry, anchor in enumerate(anchors.tolist()):
            self.picks[anchor] = (
                topk[:, entry, 0].tolist(),
                topk_lens[:, entry].tolist(),
            )
        bs = len(anchors)
        keys = torch.zeros((bs, len(PAIRED_LAYERS), 2, 2))
        return keys, torch.ones((bs, len(PAIRED_LAYERS), 2), dtype=torch.bool)


class FakeTarget:
    """Target worker: plain prefill, or a verify that records its picks."""

    def __init__(self):
        self.step = 0
        self.predictions = torch.empty(0, dtype=torch.int64)
        self.during_verify: Callable[[], None] = lambda: None
        self.prefill_kwargs: dict = {}
        self.backend = SimpleNamespace(dfly_topk_capture=None)
        self.hot_cache = mock.Mock(narrow_graph_gather=False)
        self.hot_cache.take_verify_overflow.return_value = False
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        model = nn.Module()
        model.lm_head = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)
        model.get_input_embeddings = lambda: self.embed_tokens
        self.model_runner = SimpleNamespace(
            model=model,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    model_type="deepseek_v41", vocab_size=VOCAB_SIZE
                ),
                vocab_size=VOCAB_SIZE,
                context_len=1000,
            ),
            attn_backend=self.backend,
            expert_hot_cache_manager=self.hot_cache,
            decode_cuda_graph_runner=SimpleNamespace(eager_only=nullcontext),
            ngram_embedding_manager=mock.Mock(),
            spec_algorithm=SimpleNamespace(),
            token_to_kv_pool=object(),
            req_to_token_pool=ReqToTokenPool(
                size=4, max_context_len=8, device="cpu", enable_memory_saver=False
            ),
            req_pool_size=4,
            capture_tail_hooks=[],
        )
        self.device = CPU
        self.random_seed = 7

    def forward_batch_generation(self, batch, **kwargs):
        # The verify executor forwards a prepared batch, with ``batch=None``.
        if batch is not None and batch.forward_mode.is_extend():
            self.prefill_kwargs = kwargs
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=None, hidden_states=None
                ),
                next_token_ids=torch.tensor([33, 44]),
                new_seq_lens=None,
                can_run_cuda_graph=False,
            )

        self.step += 1
        rows = self.predictions.numel()
        markers = torch.tensor([verify_marker(self.step, row) for row in range(rows)])
        capture = self.backend.dfly_topk_capture
        for index, layer_id in enumerate(capture.paired_layer_ids):
            picks = markers[:, None] * 100 + index
            capture.record(
                layer_id=layer_id,
                page_indices=picks.expand(rows, TOPK_WIDTH).int(),
                topk_lens=(1 + (markers + index) % TOPK_WIDTH).int(),
            )
        self.during_verify()
        return SimpleNamespace(
            logits_output=SimpleNamespace(
                next_token_logits=torch.nn.functional.one_hot(
                    self.predictions.reshape(-1), VOCAB_SIZE
                ).float(),
                hidden_states=markers[:, None].expand(rows, HIDDEN_SIZE).float(),
            ),
            can_run_cuda_graph=False,
        )


def saved_picks(step: int, row: int) -> tuple[list[int], list[int]]:
    marker = verify_marker(step, row)
    layers = range(len(PAIRED_LAYERS))
    return (
        [marker * 100 + layer for layer in layers],
        [1 + (marker + layer) % TOPK_WIDTH for layer in layers],
    )


def predictions(*per_entry: tuple[list[int], int]) -> torch.Tensor:
    """Each entry's target tokens: its accepted ones, then ``diverge`` onwards."""
    return torch.tensor(
        [
            matched + [diverge] * (BLOCK_SIZE - len(matched))
            for matched, diverge in per_entry
        ]
    )


def decode_batch(entries):
    """``entries`` are ``(rid, row, anchor, bonus)``."""
    rids, rows, anchors, bonus_tokens = zip(*entries)
    draft_input = DFlashDraftInputV2.create_idle_input(device=CPU)
    draft_input.bonus_tokens = torch.tensor(bonus_tokens)
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_idle=lambda: False, is_extend=lambda: False, is_decode=lambda: True
        ),
        is_extend_in_batch=False,
        spec_info=draft_input,
        reqs=[SimpleNamespace(rid=rid) for rid in rids],
        req_pool_indices=torch.tensor(rows),
        req_pool_indices_cpu=torch.tensor(rows),
        seq_lens=torch.tensor(anchors),
        seq_lens_cpu=torch.tensor(anchors),
        seq_lens_sum=sum(anchors),
        sampling_info=None,
        has_grammar=False,
        return_logprob=False,
        forward_iter=0,
        spec_verify_tier_num_tokens=0,
        global_num_tokens=None,
        batch_size=lambda: len(rids),
    )


def fake_verify_window(*, bs, verify_num_draft_tokens, **kwargs):
    rows = bs * verify_num_draft_tokens
    return SimpleNamespace(
        positions_2d=torch.arange(rows).view(bs, verify_num_draft_tokens),
        verify_cache_loc=torch.arange(rows),
        verify_cache_loc_2d=torch.arange(rows).view(bs, verify_num_draft_tokens),
        kv_loc_plan=None,
    )


class WorkerTestCase(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with open(os.path.join(directory.name, "config.json"), "w") as config:
            json.dump({}, config)
        self.server_args = SimpleNamespace(
            speculative_draft_model_path=directory.name,
            speculative_dfly_expert_path=None,
        )
        # A launched process has its rank written; a unit test has to state it.
        rank = get_parallel().override(tp_rank=0)
        rank.__enter__()
        self.addCleanup(rank.__exit__, None, None, None)
        self.spec = SimpleNamespace(
            block_size=BLOCK_SIZE,
            mask_token_id=MASK_TOKEN_ID,
            target_kv_layers=PAIRED_LAYERS,
            index_topk=TOPK_WIDTH,
            hidden_size=HIDDEN_SIZE,
        )
        self.draft = FakeDraft()
        self.reader = FakeContextReader()
        self.target = FakeTarget()
        self.load = self.patch(dfly_worker, "load_dfly_draft", return_value=self.draft)
        self.check = self.patch(dfly_worker, "check_against_target")
        self.patch(dfly_worker.DFlySpec, "from_config", return_value=self.spec)
        self.patch(dfly_worker, "gather_dfly_context", new=self.reader)
        self.patch(dfly_worker, "alloc_verify_window", new=fake_verify_window)
        self.patch(
            dfly_worker,
            "get_dp_tp_group",
            return_value=SimpleNamespace(world_size=1, rank_in_group=0),
        )
        self.patch(
            DFlashVerifyInput,
            "prepare_for_verify",
            new=lambda verify_input, batch, target_worker: (verify_input, None),
        )

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def build_worker(self):
        return dfly_worker.DFlyWorker(
            server_args=self.server_args,
            gpu_id=0,
            nccl_port=0,
            target_worker=self.target,
        )

    def decode(self, worker, entries, target_tokens):
        self.target.predictions = target_tokens
        return worker.forward_batch_generation(decode_batch(entries))


class TestInit(WorkerTestCase):
    def test_draft_shares_the_target_modules_by_reference(self):
        self.build_worker()

        embed_tokens, lm_head = self.draft.shared
        self.assertIs(embed_tokens, self.target.embed_tokens)
        self.assertIs(lm_head, self.target.model_runner.model.lm_head)

    def test_unusable_target_head_fails_the_launch(self):
        self.target.model_runner.model.lm_head = None

        with self.assertRaisesRegex(RuntimeError, "lm_head"):
            self.build_worker()

    def test_geometry_mismatch_fails_before_the_draft_loads(self):
        self.check.side_effect = ValueError("hidden_size")

        with self.assertRaisesRegex(ValueError, "hidden_size"):
            self.build_worker()
        self.load.assert_not_called()

    def test_verify_stays_static_when_ragged_verify_is_requested(self):
        # A planner that honoured the mode would refuse this head-less draft.
        with mock.patch.dict(os.environ, {"SGLANG_RAGGED_VERIFY_MODE": "compact"}):
            worker = self.build_worker()

        self.assertEqual(worker.speculative_num_draft_tokens, BLOCK_SIZE)

    def test_draft_weights_are_not_reported_as_preloaded(self):
        # The scheduler adds preloaded bytes to the free memory read before the
        # draft loaded, so counting them would reserve them twice.
        self.draft.register_buffer("experts", torch.zeros(1024))

        worker = self.build_worker()

        self.assertEqual(worker.preloaded_weights_bytes, 0)

    def test_the_draft_loads_the_launchs_expert_directory(self):
        for path, source in ((None, "FP4"), ("/converted", "EXL3 from /converted")):
            with self.subTest(path=path):
                self.server_args.speculative_dfly_expert_path = path
                with self.assertLogs(dfly_worker.logger, "INFO") as logs:
                    self.build_worker()
                self.assertEqual(self.load.call_args.kwargs, {"expert_path": path})
                (line,) = [m for m in logs.output if "Initialized DFLY draft" in m]
                self.assertIn(f"experts={source}", line)


    def test_there_is_no_draft_runner_pool_or_attention_backend(self):
        worker = self.build_worker()
        worker.alloc_memory_pool()
        worker.init_attention_backends()
        worker.init_cuda_graphs()

        self.assertIsNone(worker.draft_worker)
        self.assertEqual(worker.weight_update_runners(), [])
        self.assertIsNone(worker.primary_draft_kv_pool)
        self.assertEqual(worker.spec_v2_attn_backends, (self.target.backend,))

    def test_draft_routes_are_recorded_only_when_a_path_is_set(self):
        experts = SimpleNamespace(apply=lambda x, expert_ids, weights: x)
        self.draft.layers = [SimpleNamespace(ffn=SimpleNamespace(routed_experts=experts))]
        self.build_worker()
        self.assertIs(self.draft.layers[0].ffn.routed_experts, experts)

        path = os.path.join(self.server_args.speculative_draft_model_path, "routes")
        with envs.SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH.override(path):
            self.build_worker()
        ffn = self.draft.layers[0].ffn
        ffn.routed_experts.apply(torch.ones((1, 4)), torch.tensor([[2, 0, 1]]), None)

        with open(path) as lines:
            self.assertEqual(lines.read(), '{"layer": 0, "ids": [[2, 0, 1]]}\n')

    def test_draft_inputs_are_recorded_only_when_a_directory_is_set(self):
        experts = SimpleNamespace(apply=lambda x, expert_ids, weights: x)
        self.draft.layers = [SimpleNamespace(ffn=SimpleNamespace(routed_experts=experts))]
        self.build_worker()
        self.assertIs(self.draft.layers[0].ffn.routed_experts, experts)

        directory = os.path.join(self.server_args.speculative_draft_model_path, "inputs")
        with envs.SGLANG_DEBUG_DFLY_DRAFT_INPUTS_DIR.override(directory):
            self.build_worker()
        ffn = self.draft.layers[0].ffn
        ffn.routed_experts.apply(torch.ones((1, 4), dtype=torch.bfloat16), torch.tensor([[2, 0, 1]]), None)

        rows, ids = read_draft_inputs(directory, 0)
        self.assertEqual((rows.tolist(), ids.tolist()), ([[1.0, 1.0, 1.0, 1.0]], [[2, 0, 1]]))



class TestDraftGraphs(WorkerTestCase):
    """When the draft block gets CUDA graphs. The capture itself needs a GPU:
    test/manual/dsv41/test_dfly_draft_graph_gpu.py."""

    def setUp(self):
        super().setUp()
        self.config = SimpleNamespace(bs=[1, 2, 4], backend=Backend.BREAKABLE)
        exec_config = SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=self.config))
        )
        self.patch(dfly_worker, "get_exec", return_value=exec_config)
        self.draft_config = SimpleNamespace(disable_graph=False)
        self.patch(
            dfly_worker,
            "stream_config",
            return_value=SimpleNamespace(draft=self.draft_config),
        )
        self.free_memory = self.patch(
            dfly_worker, "get_available_gpu_memory", return_value=8.0
        )
        self.worker = self.build_worker()
        self.worker.device = torch.device("cuda")
        self.proposer = self.worker._proposer = mock.Mock()
        self.proposer.capture_graphs.return_value = (1, 2, 4)

    def test_captures_the_decode_batch_sizes(self):
        self.worker.init_cuda_graphs()

        self.proposer.capture_graphs.assert_called_once_with([1, 2, 4])

    def test_the_draft_stays_eager_when_graphs_are_off_or_do_not_fit(self):
        cases = {
            "decode graphs disabled": (self.config, "backend", Backend.DISABLED),
            "draft graph disabled": (self.draft_config, "disable_graph", True),
            "under 1 GB free": (self.free_memory, "return_value", 0.9),
        }
        for case, setting in cases.items():
            with self.subTest(case=case), mock.patch.object(*setting):
                self.worker.init_cuda_graphs()
                self.proposer.capture_graphs.assert_not_called()

    def test_the_draft_stays_eager_while_its_routes_are_recorded(self):
        """The recorder reads every call's expert ids on the host, which a captured graph never replays."""
        with envs.SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH.override("routes.jsonl"):
            self.worker.init_cuda_graphs()

        self.proposer.capture_graphs.assert_not_called()

    def test_exl3_experts_are_prepared_at_startup_even_for_an_eager_draft(self):
        # Their host engine takes long to start: a first request must not pay for it.
        self.server_args.speculative_dfly_expert_path = "/converted"
        experts = mock.Mock()
        self.draft.layers = [SimpleNamespace(ffn=SimpleNamespace(routed_experts=experts))]
        for recording in ("", os.path.join(self.server_args.speculative_draft_model_path, "r")):
            with (
                self.subTest(recording=bool(recording)),
                envs.SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH.override(recording),
            ):
                experts.reset_mock()
                worker = self.build_worker()
                worker.device = torch.device("cuda")
                worker._proposer = self.proposer
                experts.prepare.assert_not_called()
                worker.init_cuda_graphs()
                experts.prepare.assert_called_once_with()


    def test_the_draft_stays_eager_while_its_inputs_are_recorded(self):
        with envs.SGLANG_DEBUG_DFLY_DRAFT_INPUTS_DIR.override("inputs"):
            self.worker.init_cuda_graphs()

        self.proposer.capture_graphs.assert_not_called()


    def test_release_drops_the_draft_graphs(self):
        """The startup calibration tears its trial capture down through this."""
        self.worker.release_cuda_graphs()

        self.proposer.release_graphs.assert_called_once_with()


class TestPrefill(WorkerTestCase):
    def test_prefill_is_a_plain_target_forward(self):
        worker = self.build_worker()
        published = []
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_idle=lambda: False,
                is_extend=lambda: True,
                is_decode=lambda: False,
            ),
            is_extend_in_batch=False,
            seq_lens=torch.tensor([7, 9]),
        )

        result = worker.forward_batch_generation(batch, on_publish=published.append)

        self.assertIn(
            self.target.prefill_kwargs.get("capture_hidden_mode"),
            (None, CaptureHiddenMode.NULL),
        )
        self.assertEqual(self.reader.num_reads, 0)
        self.assertEqual(self.draft.seen, {})
        self.assertEqual(
            self.target.backend.dfly_topk_capture.topk_lens.count_nonzero().item(), 0
        )
        self.assertEqual(result.next_draft_input.bonus_tokens.tolist(), [33, 44])
        self.assertEqual(result.new_seq_lens.tolist(), [7, 9])
        self.assertEqual([lens.tolist() for lens in published], [[7, 9]])


class TestDecodeStateHandoff(WorkerTestCase):
    def test_first_step_commits_only_the_anchor(self):
        worker = self.build_worker()

        result = self.decode(
            worker,
            [("a", 1, 10, 5)],
            predictions(([], MASK_TOKEN_ID)),
        )

        self.assertEqual(result.accept_lens.tolist(), [1])
        self.assertEqual(result.new_seq_lens.tolist(), [11])
        self.assertEqual(
            result.next_draft_input.bonus_tokens.tolist(), [MASK_TOKEN_ID]
        )

    def test_next_step_reads_each_requests_last_committed_row(self):
        worker = self.build_worker()
        self.decode(
            worker,
            [("a", 1, 10, 5), ("b", 0, 20, 6)],
            predictions(([], 60), ([], 61)),
        )
        # Verify rows 6..11 belong to "b"; "a" accepts two drafts, "b" four.
        second = self.decode(
            worker,
            [("a", 1, 11, 60), ("b", 0, 21, 61)],
            predictions((DRAFTS[:2], 200), (DRAFTS[:4], 201)),
        )

        self.assertEqual(second.accept_lens.tolist(), [3, 5])
        self.assertEqual(second.new_seq_lens.tolist(), [14, 26])
        self.assertEqual(second.next_draft_input.bonus_tokens.tolist(), [200, 201])
        self.assertEqual(self.draft.seen[11], verify_marker(1, 0))
        self.assertEqual(self.draft.seen[21], verify_marker(1, BLOCK_SIZE))
        self.assertEqual(self.reader.picks[21], saved_picks(1, BLOCK_SIZE))

        # Batch order swapped: the state follows the request, not the entry.
        self.decode(
            worker,
            [("b", 0, 26, 201), ("a", 1, 14, 200)],
            predictions(([], 62), ([], 63)),
        )

        self.assertEqual(self.draft.seen[14], verify_marker(2, 2))
        self.assertEqual(self.draft.seen[26], verify_marker(2, BLOCK_SIZE + 4))
        self.assertEqual(self.reader.picks[14], saved_picks(2, 2))
        self.assertEqual(self.reader.picks[26], saved_picks(2, BLOCK_SIZE + 4))

    def test_a_request_on_the_pools_last_row_decodes(self):
        worker = self.build_worker()
        last_row = max(self.target.model_runner.req_to_token_pool.free_slots)

        result = self.decode(
            worker, [("a", last_row, 10, 5)], predictions(([], MASK_TOKEN_ID))
        )

        self.assertEqual(result.accept_lens.tolist(), [1])

    def assert_next_step_is_warm_up(self, worker, rid: str) -> None:
        result = self.decode(worker, [(rid, 1, 11, 60)], predictions((DRAFTS, 200)))
        self.assertEqual(result.accept_lens.tolist(), [1])

    def test_finished_request_leaves_no_saved_state(self):
        worker = self.build_worker()
        self.decode(worker, [("a", 1, 10, 5)], predictions(([], 60)))

        worker.note_request_finished(rid="a", natural_stop=True)

        # The same id and length again: only the cleared row makes this warm up.
        self.assert_next_step_is_warm_up(worker, "a")

    def test_abort_during_the_verify_is_not_undone_by_its_completion(self):
        worker = self.build_worker()
        self.target.during_verify = lambda: worker.note_request_finished(
            rid="a", natural_stop=False
        )
        self.decode(worker, [("a", 1, 10, 5)], predictions(([], 60)))
        self.target.during_verify = lambda: None

        self.assert_next_step_is_warm_up(worker, "a")


class TestTargetHotCache(WorkerTestCase):
    def test_accepted_drafts_and_bonus_tokens_are_committed(self):
        worker = self.build_worker()

        worker.on_verify_complete_cpu([2, 0], batch_size=2)

        self.target.hot_cache.on_speculative_commit.assert_called_once_with(4)


if __name__ == "__main__":
    unittest.main()
