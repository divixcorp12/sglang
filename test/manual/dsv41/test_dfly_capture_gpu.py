"""The DSV4 backend's top-k capture, eager and inside a CUDA graph.

The indexer is replaced by a tensor copy into the per-ratio sparse buffers, which
every ratio-1 layer overwrites in turn, as in the target.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.dfly_components.dfly_context import DFlyTopkCapture
from sglang.test.test_utils import CustomTestCase

PAIRED_LAYERS = (28, 32, 36)
# 20 is the paired layers' KV source: a ratio-1 layer the draft does not pair with.
RUN_LAYERS = (20, *PAIRED_LAYERS)
TOPK_WIDTH = 512
ROWS = 12
MAX_ROWS = 16
CAPTURE_ROWS = (tuple(range(6)), tuple(range(6, 12)))


def _make_picks(seed: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return {
        layer_id: (
            torch.randint(
                0,
                1 << 20,
                (ROWS, TOPK_WIDTH),
                generator=generator,
                device="cuda",
                dtype=torch.int32,
            ),
            torch.randint(
                1,
                TOPK_WIDTH + 1,
                (ROWS,),
                generator=generator,
                device="cuda",
                dtype=torch.int32,
            ),
        )
        for layer_id in RUN_LAYERS
    }


def _make_target(capture: DFlyTopkCapture | None) -> SimpleNamespace:
    indices = torch.full((ROWS, TOPK_WIDTH), -1, device="cuda", dtype=torch.int32)
    lengths = torch.zeros(ROWS, device="cuda", dtype=torch.int32)
    sources = _make_picks(0)
    backend = object.__new__(DeepseekV4AttnBackend)
    backend.low_ratios = ()  # no low_ratio_prefill_graph
    backend.dfly_topk_capture = capture
    backend.forward_metadata = SimpleNamespace(
        low_ratio_req_indices=torch.zeros(ROWS, device="cuda", dtype=torch.int64),
        low_ratio_pos_i64=torch.arange(ROWS, device="cuda", dtype=torch.int64),
        core_attn_metadata=SimpleNamespace(
            sparse_page_indices=lambda compress_ratio: indices,
            sparse_topk_lengths=lambda compress_ratio: lengths,
        ),
    )

    def run_indexer(layer, x, q_lora, req, pos, forward_batch):
        picks, pick_lengths = sources[layer.layer_id]
        indices.copy_(picks)
        lengths.copy_(pick_lengths)

    backend._low_ratio_index_topk = run_indexer
    return SimpleNamespace(
        backend=backend, sources=sources, indices=indices, lengths=lengths
    )


def _run_layers(target: SimpleNamespace, mode: ForwardMode) -> list[torch.Tensor]:
    """Run every layer and return what each left for its attention."""
    x = torch.zeros(ROWS, 8, device="cuda")
    positions = target.backend.forward_metadata.low_ratio_pos_i64
    forward_batch = SimpleNamespace(
        forward_mode=mode, encoder_swa_replay=False, attn_cp_metadata=None
    )
    outputs = []
    for layer_id in RUN_LAYERS:
        target.backend.forward_low_ratio_sources(
            layer=SimpleNamespace(
                layer_id=layer_id,
                compress_ratio=1,
                compressor=None,
                indexer=object(),
            ),
            x=x,
            q_lora=x,
            positions=positions,
            forward_batch=forward_batch,
        )
        outputs.append(torch.cat([target.indices, target.lengths[:, None]], dim=1))
    return outputs


def _make_capture() -> DFlyTopkCapture:
    return DFlyTopkCapture(
        paired_layer_ids=PAIRED_LAYERS,
        max_rows=MAX_ROWS,
        topk_width=TOPK_WIDTH,
        device=torch.device("cuda"),
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestDFlyTopkCaptureGPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        override = get_context().override_server_args(page_size=256)
        override.install()
        cls.addClassCleanup(override.restore)

    def assert_captured(self, capture, sources):
        for index, layer_id in enumerate(PAIRED_LAYERS):
            picks, lengths = sources[layer_id]
            self.assertTrue(torch.equal(capture.topk[index, :ROWS], picks), layer_id)
            self.assertTrue(
                torch.equal(capture.topk_lens[index, :ROWS], lengths), layer_id
            )
        self.assertFalse(capture.topk_lens[:, ROWS:].any())

    def test_eager_verify_captures_each_paired_layers_picks(self):
        capture = _make_capture()
        target = _make_target(capture)
        capture.begin_attempt(capture_rows=CAPTURE_ROWS)

        _run_layers(target, ForwardMode.TARGET_VERIFY)

        self.assert_captured(capture, target.sources)

    def test_graph_replay_captures_what_eager_captures(self):
        eager_capture, graph_capture = _make_capture(), _make_capture()
        eager = _make_target(eager_capture)
        captured = _make_target(graph_capture)
        graph_capture.begin_attempt(capture_rows=CAPTURE_ROWS)
        _run_layers(captured, ForwardMode.TARGET_VERIFY)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _run_layers(captured, ForwardMode.TARGET_VERIFY)

        # A replay runs no Python, so only recorded copies can see these values.
        for seed in (1, 2):
            fresh = _make_picks(seed)
            for target in (eager, captured):
                for layer_id, (picks, lengths) in fresh.items():
                    target.sources[layer_id][0].copy_(picks)
                    target.sources[layer_id][1].copy_(lengths)
            eager_capture.begin_attempt(capture_rows=CAPTURE_ROWS)
            _run_layers(eager, ForwardMode.TARGET_VERIFY)
            graph_capture.begin_attempt(capture_rows=CAPTURE_ROWS)
            graph.replay()
            torch.cuda.synchronize()

            self.assert_captured(graph_capture, fresh)
            self.assertTrue(torch.equal(graph_capture.topk, eager_capture.topk))
            self.assertTrue(
                torch.equal(graph_capture.topk_lens, eager_capture.topk_lens)
            )

    def test_unset_capture_and_non_verify_modes_write_nothing(self):
        capture = _make_capture()
        capture.topk.fill_(-7)
        capture.topk_lens.fill_(-7)
        unset = _run_layers(_make_target(None), ForwardMode.TARGET_VERIFY)

        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            with self.subTest(mode=mode):
                outputs = _run_layers(_make_target(capture), mode)

                for output, expected in zip(outputs, unset):
                    self.assertTrue(torch.equal(output, expected))
                self.assertTrue((capture.topk == -7).all())
                self.assertTrue((capture.topk_lens == -7).all())

        verify = _run_layers(_make_target(_make_capture()), ForwardMode.TARGET_VERIFY)
        for output, expected in zip(verify, unset):
            self.assertTrue(torch.equal(output, expected))


if __name__ == "__main__":
    unittest.main()
