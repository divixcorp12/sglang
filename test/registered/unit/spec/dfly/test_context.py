"""Unit tests for srt/speculative/dfly_components/dfly_context.py

CPU fixtures: the pool and the dequantizer are fakes whose keys name the buffer
and slot they came from. They prove bookkeeping and index validation, not parity
with the target attention kernel.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.speculative.dfly_components import dfly_context
from sglang.srt.speculative.dfly_components.dfly_context import (
    DFlyTopkCapture,
    gather_dfly_context,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAIRED_LAYERS = (28, 32, 36)
TOPK_WIDTH = 512
WINDOW = 128
KEY_DIM = 512
PAGE_SIZE = 64
NUM_PAGES = 16
EXTRA_TAGS = {layer: 10 + i for i, layer in enumerate(PAIRED_LAYERS)}
WINDOW_TAGS = {layer: 20 + i for i, layer in enumerate(PAIRED_LAYERS)}


def build_capture(*, max_rows: int = 12, topk_width: int = 8) -> DFlyTopkCapture:
    return DFlyTopkCapture(
        paired_layer_ids=PAIRED_LAYERS,
        max_rows=max_rows,
        topk_width=topk_width,
        device=torch.device("cpu"),
    )


def layer_picks(*, step: int, layer_index: int, num_rows: int, width: int):
    """Picks and lengths naming their step, layer, verify row and column."""
    rows = torch.arange(num_rows)
    picks = step * 100_000 + layer_index * 10_000 + rows[:, None] * 100
    picks = (picks + torch.arange(width)[None, :]).int()
    lengths = (1 + (step + layer_index + rows) % width).int()
    return picks, lengths


def record_all(capture, *, step: int, num_rows: int, width: int = 8) -> None:
    for layer_index, layer_id in enumerate(PAIRED_LAYERS):
        picks, lengths = layer_picks(
            step=step, layer_index=layer_index, num_rows=num_rows, width=width
        )
        capture.record(layer_id=layer_id, page_indices=picks, topk_lens=lengths)


class TestDFlyTopkCapture(CustomTestCase):
    def test_record_keeps_paired_layers_rows_apart(self):
        capture = build_capture()
        self.assertEqual(capture.topk.shape, (3, 12, 8))
        self.assertEqual(capture.topk_lens.shape, (3, 12))
        self.assertEqual(capture.topk.dtype, torch.int32)
        self.assertEqual(capture.topk_lens.dtype, torch.int32)

        capture.begin_attempt(capture_rows=[range(6)])
        record_all(capture, step=1, num_rows=6, width=16)
        for layer_index in range(3):
            picks, lengths = layer_picks(
                step=1, layer_index=layer_index, num_rows=6, width=16
            )
            torch.testing.assert_close(capture.topk[layer_index, :6], picks[:, :8])
            torch.testing.assert_close(capture.topk_lens[layer_index, :6], lengths)

        before = (capture.topk.clone(), capture.topk_lens.clone())
        picks, lengths = layer_picks(step=2, layer_index=0, num_rows=6, width=8)
        capture.record(layer_id=20, page_indices=picks, topk_lens=lengths)
        torch.testing.assert_close(capture.topk, before[0])
        torch.testing.assert_close(capture.topk_lens, before[1])

    def test_completion_carries_the_batch_mapping_and_hidden_rows(self):
        capture = build_capture()
        rows = [list(range(6, 12)), list(range(6))]
        generation = capture.begin_attempt(capture_rows=rows)
        hidden = torch.arange(12 * 4).reshape(12, 4).float()
        completion = capture.complete_attempt(
            generation=generation, target_hidden=hidden
        )
        self.assertEqual(completion.generation, generation)
        self.assertEqual(completion.capture_rows, tuple(map(tuple, rows)))
        torch.testing.assert_close(completion.target_hidden, hidden)
        with self.assertRaises(RuntimeError):
            capture.complete_attempt(generation=generation, target_hidden=hidden)

    def test_abandoned_attempt_cannot_complete(self):
        capture = build_capture()
        hidden = torch.zeros(6, 4)
        generation = capture.begin_attempt(capture_rows=[range(6)])
        capture.invalidate_attempt(generation=generation)
        with self.assertRaises(RuntimeError):
            capture.complete_attempt(generation=generation, target_hidden=hidden)

    def test_only_the_newest_attempt_can_complete(self):
        capture = build_capture()
        hidden = torch.zeros(6, 4)
        first = capture.begin_attempt(capture_rows=[range(6)])
        second = capture.begin_attempt(capture_rows=[range(6)])
        self.assertGreater(second, first)
        with self.assertRaises(RuntimeError):
            capture.complete_attempt(generation=first, target_hidden=hidden)
        # Late cleanup of a superseded attempt must not abandon its successor.
        capture.invalidate_attempt(generation=first)
        completion = capture.complete_attempt(generation=second, target_hidden=hidden)
        self.assertEqual(completion.generation, second)

    def test_retry_never_exposes_the_failed_attempts_lengths(self):
        capture = build_capture()
        failed = capture.begin_attempt(capture_rows=[range(12)])
        record_all(capture, step=1, num_rows=12)
        capture.invalidate_attempt(generation=failed)

        capture.begin_attempt(capture_rows=[range(6)])
        record_all(capture, step=2, num_rows=6)
        for layer_index in range(3):
            picks, lengths = layer_picks(
                step=2, layer_index=layer_index, num_rows=6, width=8
            )
            torch.testing.assert_close(capture.topk[layer_index, :6], picks)
            torch.testing.assert_close(capture.topk_lens[layer_index, :6], lengths)
        self.assertEqual(int(capture.topk_lens[:, 6:].abs().sum()), 0)


class FakeDequantizer:
    """Keys hold ``(buffer tag, slot // 256, slot % 256)``; records every read."""

    def __init__(self) -> None:
        self.reads: list[tuple[int, int, KVLayout]] = []

    def __call__(
        self, quant_k_cache, page_table_1_flattened, page_size, out=None, layout=None
    ):
        tag = int(quant_k_cache.view(torch.uint8)[0, 0])
        slots = page_table_1_flattened.to(torch.int64)
        self.reads.extend((tag, slot, KVLayout.parse(layout)) for slot in slots.tolist())
        if out is None:
            out = torch.empty((slots.numel(), 1, KEY_DIM), dtype=torch.bfloat16)
        out.zero_()
        out[:, 0, 0] = tag
        out[:, 0, 1] = slots // 256
        out[:, 0, 2] = slots % 256
        return out


def tagged_buffer(tag: int) -> torch.Tensor:
    return torch.full((NUM_PAGES, 32), tag, dtype=torch.uint8)


class FakePool:
    def __init__(self, *, full_to_swa=None, request_window=None) -> None:
        self.full_to_swa_index_mapping = full_to_swa
        self.request_window = request_window

    def get_extra_key_buffer(self, layer_id: int) -> torch.Tensor:
        return tagged_buffer(EXTRA_TAGS[layer_id])

    def get_extra_key_page_size(self, layer_id: int) -> int:
        return PAGE_SIZE

    def get_extra_key_layout(self, layer_id: int) -> KVLayout:
        return KVLayout.V41_FP4

    def get_swa_key_buffer_radix(self, layer_id: int) -> torch.Tensor:
        if self.request_window is not None:
            raise AssertionError("the ring's staging buffer belongs to a forward")
        return tagged_buffer(WINDOW_TAGS[layer_id])

    def get_swa_key_page_size(self) -> int:
        return PAGE_SIZE

    def get_swa_key_layout(self) -> KVLayout:
        return KVLayout.V41

    def _swa_local_layer_id(self, layer_id: int) -> int:
        return layer_id


def build_backend(req_to_token=None):
    return SimpleNamespace(
        req_to_token=req_to_token,
        dfly_topk_capture=SimpleNamespace(paired_layer_ids=PAIRED_LAYERS),
    )


def build_picks(entries):
    """``entries[layer][batch]`` is ``(picks within length, stale tail)``."""
    bs = len(entries[0])
    topk = torch.full((len(PAIRED_LAYERS), bs, TOPK_WIDTH), -1, dtype=torch.int32)
    lengths = torch.zeros((len(PAIRED_LAYERS), bs), dtype=torch.int32)
    for layer_index, per_batch in enumerate(entries):
        for batch_index, (picks, stale) in enumerate(per_batch):
            row = picks + stale
            topk[layer_index, batch_index, : len(row)] = torch.tensor(
                row, dtype=torch.int32
            )
            lengths[layer_index, batch_index] = len(picks)
    return topk, lengths


def read_keys(keys, mask, batch_index: int, layer_index: int):
    live = keys[batch_index, layer_index][mask[batch_index, layer_index]].float()
    return sorted(
        (int(key[0]), int(key[1]) * 256 + int(key[2])) for key in live
    )


class TestGatherDFlyContext(CustomTestCase):
    def setUp(self):
        self.dequantizer = FakeDequantizer()
        patcher = mock.patch.object(
            dfly_context, "dequantize_k_cache_paged_v41", self.dequantizer
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def gather(self, pool, backend, *, rows, anchors, topk, lengths):
        return gather_dfly_context(
            pool,
            backend,
            torch.tensor(rows, dtype=torch.int64),
            torch.tensor(anchors, dtype=torch.int64),
            topk,
            lengths,
        )

    def assert_context(self, keys, mask, expected) -> None:
        """``expected[batch][layer]`` is the sorted ``(tag, slot)`` list."""
        shape = (len(expected), len(PAIRED_LAYERS), TOPK_WIDTH + WINDOW)
        self.assertEqual(keys.shape, shape + (KEY_DIM,))
        self.assertEqual(keys.dtype, torch.bfloat16)
        self.assertEqual(mask.shape, shape)
        self.assertEqual(mask.dtype, torch.bool)
        for batch_index, per_layer in enumerate(expected):
            for layer_index, slots in enumerate(per_layer):
                with self.subTest(batch=batch_index, layer=layer_index):
                    self.assertEqual(
                        read_keys(keys, mask, batch_index, layer_index), slots
                    )
        allowed = {key for per_layer in expected for keys_ in per_layer for key in keys_}
        read = {(tag, slot) for tag, slot, _ in self.dequantizer.reads}
        self.assertLessEqual(read, allowed)
        for tag, _, layout in self.dequantizer.reads:
            is_extra = tag in EXTRA_TAGS.values()
            self.assertEqual(layout, KVLayout.V41_FP4 if is_extra else KVLayout.V41)

    def page_table_fixture(self):
        num_rows, max_len = 3, 200
        req_to_token = torch.arange(num_rows * max_len).reshape(num_rows, max_len)
        full_to_swa = torch.arange(num_rows * max_len) + 3
        return req_to_token.int(), full_to_swa.int()

    def test_picks_and_window_come_from_each_entrys_own_request(self):
        req_to_token, full_to_swa = self.page_table_fixture()
        unavailable = [-1, NUM_PAGES * PAGE_SIZE]
        topk, lengths = build_picks(
            [
                [
                    ([5 + 100 * i, 6 + 100 * i] + unavailable, [900, 901]),
                    ([7 + 100 * i], [902]),
                ]
                for i in range(3)
            ]
        )
        keys, mask = self.gather(
            FakePool(full_to_swa=full_to_swa),
            build_backend(req_to_token),
            rows=[2, 0],
            anchors=[150, 40],
            topk=topk,
            lengths=lengths,
        )

        def window(tag, row, first, end):
            return [(tag, row * 200 + pos + 3) for pos in range(first, end)]

        expected = [
            [
                sorted(
                    [(EXTRA_TAGS[layer], slot + 100 * i) for slot in picks]
                    + window(WINDOW_TAGS[layer], row, first, end)
                )
                for i, layer in enumerate(PAIRED_LAYERS)
            ]
            for picks, row, first, end in (([5, 6], 2, 22, 150), ([7], 0, 0, 40))
        ]
        self.assert_context(keys, mask, expected)

    def test_unmapped_window_positions_are_masked_and_never_read(self):
        req_to_token, full_to_swa = self.page_table_fixture()
        full_to_swa[[1, 2]] = -1
        topk, lengths = build_picks([[([], [])] for _ in PAIRED_LAYERS])
        keys, mask = self.gather(
            FakePool(full_to_swa=full_to_swa),
            build_backend(req_to_token),
            rows=[0],
            anchors=[4],
            topk=topk,
            lengths=lengths,
        )
        expected = [[[(WINDOW_TAGS[layer], 3), (WINDOW_TAGS[layer], 6)]
                     for layer in PAIRED_LAYERS]]
        self.assert_context(keys, mask, expected)

    def test_request_ring_wraps_and_masks_stale_slots(self):
        capacity, num_rows = 192, 3
        tags = torch.full((max(PAIRED_LAYERS) + 1, num_rows * capacity), -1)
        for row, end in ((2, 300), (0, 50)):
            for pos in range(max(0, end - capacity), end):
                tags[:, row * capacity + pos % capacity] = pos
        # Row 0's slot for position 10 still holds another request's token.
        tags[:, 10] = 10 + capacity
        request_window = SimpleNamespace(
            capacity=capacity,
            page_size=PAGE_SIZE,
            tags=tags,
            state=SimpleNamespace(
                kv_layout=KVLayout.V41,
                kv_buffer={
                    layer: tagged_buffer(WINDOW_TAGS[layer]) for layer in PAIRED_LAYERS
                },
            ),
        )
        topk, lengths = build_picks([[([], []), ([], [])] for _ in PAIRED_LAYERS])
        keys, mask = self.gather(
            FakePool(request_window=request_window),
            build_backend(),
            rows=[2, 0],
            anchors=[300, 50],
            topk=topk,
            lengths=lengths,
        )
        positions = (
            [2 * capacity + pos % capacity for pos in range(172, 300)],
            [pos for pos in range(50) if pos != 10],
        )
        expected = [
            [
                sorted((WINDOW_TAGS[layer], slot) for slot in slots)
                for layer in PAIRED_LAYERS
            ]
            for slots in positions
        ]
        self.assert_context(keys, mask, expected)

    def test_impossible_captured_length_is_refused_before_any_read(self):
        req_to_token, full_to_swa = self.page_table_fixture()
        for length in (-1, TOPK_WIDTH + 1):
            with self.subTest(length=length):
                topk, lengths = build_picks([[([5], [])] for _ in PAIRED_LAYERS])
                lengths[1, 0] = length
                with self.assertRaises(ValueError):
                    self.gather(
                        FakePool(full_to_swa=full_to_swa),
                        build_backend(req_to_token),
                        rows=[0],
                        anchors=[10],
                        topk=topk,
                        lengths=lengths,
                    )
                self.assertEqual(self.dequantizer.reads, [])


if __name__ == "__main__":
    unittest.main()
