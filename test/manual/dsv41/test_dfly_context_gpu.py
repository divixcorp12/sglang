"""gather_dfly_context against the SM120 target attention kernel on a tiny DSV4.1 pool.

The kernel reads the pool through its own index lists; the draft reads the same
pool through gather_dfly_context and attends densely. Same query, same key set,
so the two outputs must agree. Each case first checks the kernel against a dense
reference over directly dequantized rows, so a failure past that point is the
gather's.
"""

import json
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
    dequantize_k_cache_paged_v41,
)
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.flash_mla_sm120 import flash_mla_with_kvcache_sm120
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.dsv41_request_window import RequestWindow
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.dfly_components.dfly_context import gather_dfly_context
from sglang.test.test_utils import CustomTestCase

# 40 layers with the target's paired layers 28/32/36 all reading source layer 20.
RATIOS = [0] * 2 + [2] * 18 + [1] * 20
KV_SOURCE_LAYERS = (2, 8, 14, 20)
PAIRED_LAYERS = (28, 32, 36)

NUM_HEADS = 64
KEY_DIM = 512
ROPE_DIM = 64
WINDOW = 128
TOPK_WIDTH = 512
NUM_SLOTS = 4
MAX_POSITIONS = 512
FULL_SIZE = 4096
EXTRA_PAGE = 256
SWA_PAGE = 128
NUM_LATENTS = 2048
RING_DRAFTS = 5
SOFTMAX_SCALE = KEY_DIM**-0.5

REQ_SLOTS = (2, 0, 3)
# Short context, a ring that has wrapped, and one position past a full window.
ANCHORS = (40, 300, 129)
# [paired layer][batch entry]
TOPK_LENGTHS = ((512, 37, 200), (100, 512, 1), (5, 64, 512))
STALE_TAIL = 8

# Largest |draft - target| over the largest |reference| of a request. Fixed before
# the gather existed: the kernel emits bf16 (2^-8 per value).
MAX_RELATIVE_ERROR = 2e-2


def _make_pool(compressed_layout: str) -> DeepSeekV4TokenToKVPool:
    pool = DeepSeekV4TokenToKVPool(
        max_num_reqs=NUM_SLOTS,
        swa_size=FULL_SIZE,
        c4_size=0,
        c128_size=0,
        c4_state_pool_size=0,
        c128_state_pool_size=0,
        page_size=EXTRA_PAGE,
        swa_page_size=SWA_PAGE,
        dtype=torch.float8_e4m3fn,
        c4_state_dtype=torch.float32,
        c128_state_dtype=torch.float32,
        qk_nope_head_dim=KEY_DIM - ROPE_DIM,
        qk_rope_head_dim=ROPE_DIM,
        indexer_head_dim=128,
        layer_num=len(RATIOS),
        device="cuda",
        enable_memory_saver=False,
        compression_ratios=RATIOS,
        kv_source_layers=KV_SOURCE_LAYERS,
        full_size=FULL_SIZE,
        kv_layout=KVLayout.V41,
        compressed_kv_layout=compressed_layout,
    )
    return pool


def _attach_request_window(pool: DeepSeekV4TokenToKVPool) -> RequestWindow:
    def make_window_pool(size, layers):
        return pool._make_kv_pool(
            size=size,
            page_size=SWA_PAGE,
            dtype=torch.float8_e4m3fn,
            layer_num=layers,
            device="cuda",
            enable_memory_saver=False,
            global_page_size=SWA_PAGE,
            kv_layout=KVLayout.V41,
        )

    pool.request_window = RequestWindow(
        make_window_pool,
        num_slots=NUM_SLOTS,
        layers=len(RATIOS),
        page_size=SWA_PAGE,
        capacity=WINDOW + RING_DRAFTS,
    )
    return pool.request_window


def _make_backend(pool, req_to_token) -> DeepseekV4AttnBackend:
    backend = object.__new__(DeepseekV4AttnBackend)
    backend.device = torch.device("cuda")
    backend.page_size = EXTRA_PAGE
    backend.token_to_kv_pool = pool
    backend.req_to_token = req_to_token
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.forward_metadata = None
    backend.dfly_topk_capture = SimpleNamespace(paired_layer_ids=PAIRED_LAYERS)
    return backend


def _random_keys(num: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(
        num, KEY_DIM, generator=generator, device="cuda", dtype=torch.float32
    ).to(torch.bfloat16)


def _pool_views(pool: DeepSeekV4TokenToKVPool, layer_id: int):
    """The (pages, page_size, 1, bytes) views the target's attention reads."""
    if pool.request_window is not None:
        swa = pool.request_window.state.kv_buffer[pool._swa_local_layer_id(layer_id)]
    else:
        swa = pool.get_swa_key_buffer_radix(layer_id)
    swa_page = pool.get_swa_key_page_size()
    swa_bytes = pool.get_swa_key_bytes_per_token()
    extra = pool.get_extra_key_buffer(layer_id)
    extra_page = pool.get_extra_key_page_size(layer_id)
    extra_bytes = pool.get_extra_key_bytes_per_token(layer_id)
    return (
        swa[:, : swa_page * swa_bytes].view(swa.shape[0], swa_page, 1, swa_bytes),
        extra[:, : extra_page * extra_bytes].view(
            extra.shape[0], extra_page, 1, extra_bytes
        ),
    )


def _build_fixture(*, compressed_layout: str, request_window: bool) -> SimpleNamespace:
    generator = torch.Generator(device="cuda").manual_seed(20261224)
    pool = _make_pool(compressed_layout)

    mapping = torch.randperm(FULL_SIZE, generator=generator, device="cuda")
    pool.register_mapping(mapping)
    req_to_token = (
        torch.randperm(FULL_SIZE, generator=generator, device="cuda")[
            : NUM_SLOTS * MAX_POSITIONS
        ]
        .view(NUM_SLOTS, MAX_POSITIONS)
        .to(torch.int32)
    )

    latent_locs = torch.arange(
        EXTRA_PAGE, EXTRA_PAGE + NUM_LATENTS, device="cuda", dtype=torch.int32
    )
    # The three paired layers share the source layer's compressed storage.
    source = PAIRED_LAYERS[0]
    capacity = pool.get_extra_key_buffer(source).shape[0] * EXTRA_PAGE
    assert int(latent_locs[-1]) < capacity, (int(latent_locs[-1]), capacity)
    pool.set_extra_key_buffer_fused(
        source, latent_locs, _random_keys(NUM_LATENTS, generator)
    )

    window_locs: list[list[torch.Tensor]] = [[] for _ in ANCHORS]
    if request_window:
        window = _attach_request_window(pool)
        for batch, (slot, anchor) in enumerate(zip(REQ_SLOTS, ANCHORS)):
            positions = torch.arange(max(0, anchor - 150), anchor, device="cuda")
            locs = slot * window.capacity + positions % window.capacity
            for layer_id in PAIRED_LAYERS:
                local = pool._swa_local_layer_id(layer_id)
                fused_store_cache(
                    input=_random_keys(positions.numel(), generator),
                    cache=window.state.kv_buffer[local],
                    indices=locs.to(torch.int32),
                    page_size=SWA_PAGE,
                    type="flashmla",
                    layout=KVLayout.V41,
                )
                window.tags[local, locs] = positions
            # An older occupant of the same ring row: not this position's latent.
            stale_position = anchor - 3
            stale_loc = slot * window.capacity + stale_position % window.capacity
            for layer_id in PAIRED_LAYERS:
                local = pool._swa_local_layer_id(layer_id)
                window.tags[local, stale_loc] = stale_position - window.capacity
            live = torch.arange(max(0, anchor - WINDOW), anchor, device="cuda")
            live = live[live != stale_position]
            window_locs[batch] = (slot * window.capacity + live % window.capacity).to(
                torch.int32
            )
    else:
        swa_locs = mapping[req_to_token.flatten().long()].to(torch.int32)
        for layer_id in PAIRED_LAYERS:
            pool.set_swa_key_buffer_radix_fused(
                layer_id, swa_locs, _random_keys(swa_locs.numel(), generator)
            )
        for batch, (slot, anchor) in enumerate(zip(REQ_SLOTS, ANCHORS)):
            tokens = req_to_token[slot, max(0, anchor - WINDOW) : anchor]
            window_locs[batch] = mapping[tokens.long()].to(torch.int32)

    bs = len(ANCHORS)
    topk = torch.full(
        (len(PAIRED_LAYERS), bs, TOPK_WIDTH), -1, device="cuda", dtype=torch.int32
    )
    topk_lens = torch.tensor(TOPK_LENGTHS, device="cuda", dtype=torch.int32)
    kernel_topk = topk.clone()
    for layer in range(len(PAIRED_LAYERS)):
        for batch in range(bs):
            length = TOPK_LENGTHS[layer][batch]
            order = torch.randperm(NUM_LATENTS, generator=generator, device="cuda")
            picks = latent_locs[order]
            stored = min(TOPK_WIDTH, length + STALE_TAIL)
            topk[layer, batch, :stored] = picks[:stored]
            kernel_topk[layer, batch, :length] = picks[:length]

    query = torch.randn(
        bs, 1, NUM_HEADS, KEY_DIM, generator=generator, device="cuda"
    ).to(torch.bfloat16)
    attn_sink = torch.randn(NUM_HEADS, generator=generator, device="cuda")

    return SimpleNamespace(
        pool=pool,
        backend=_make_backend(pool, req_to_token),
        compressed_layout=KVLayout.V41_FP4
        if compressed_layout == "fp4"
        else KVLayout.V41,
        window_locs=window_locs,
        topk=topk,
        kernel_topk=kernel_topk,
        topk_lens=topk_lens,
        query=query,
        attn_sink=attn_sink,
        req_pool_indices=torch.tensor(REQ_SLOTS, device="cuda", dtype=torch.int64),
        anchors=torch.tensor(ANCHORS, device="cuda", dtype=torch.int64),
    )


def _target_attention(fixture, layer_index: int) -> torch.Tensor:
    """[bs, heads, 512] from the target's kernel over its own index lists."""
    swa, extra = _pool_views(fixture.pool, PAIRED_LAYERS[layer_index])
    bs = len(ANCHORS)
    swa_indices = torch.zeros((bs, 1, WINDOW), device="cuda", dtype=torch.int32)
    swa_lengths = torch.zeros(bs, device="cuda", dtype=torch.int32)
    for batch, locs in enumerate(fixture.window_locs):
        swa_indices[batch, 0, : locs.numel()] = locs
        swa_lengths[batch] = locs.numel()
    out = flash_mla_with_kvcache_sm120(
        q=fixture.query.clone(),
        k_cache=swa,
        head_dim_v=KEY_DIM,
        softmax_scale=SOFTMAX_SCALE,
        indices=swa_indices,
        topk_length=swa_lengths,
        attn_sink=fixture.attn_sink,
        extra_k_cache=extra,
        extra_indices_in_kvcache=fixture.kernel_topk[layer_index].unsqueeze(1),
        extra_topk_length=fixture.topk_lens[layer_index],
    )[0]
    return out.squeeze(1).float()


def _dense_attention(query, keys, attn_sink) -> torch.Tensor:
    """softmax over [keys, sink] with the sink contributing no value."""
    query, keys = query.double(), keys.double()
    logits = query @ keys.T * SOFTMAX_SCALE
    logits = torch.cat([logits, attn_sink.double()[:, None]], dim=1)
    return (logits.softmax(dim=1)[:, :-1] @ keys).float()


def _direct_keys(fixture, layer_index: int, batch: int) -> torch.Tensor:
    swa, extra = _pool_views(fixture.pool, PAIRED_LAYERS[layer_index])
    length = TOPK_LENGTHS[layer_index][batch]
    latents = dequantize_k_cache_paged_v41(
        extra.reshape(extra.shape[0], -1).contiguous(),
        fixture.kernel_topk[layer_index, batch, :length],
        extra.shape[1],
        layout=fixture.compressed_layout,
    )
    window = dequantize_k_cache_paged_v41(
        swa.reshape(swa.shape[0], -1).contiguous(),
        fixture.window_locs[batch],
        swa.shape[1],
        layout=KVLayout.V41,
    )
    return torch.cat([latents, window]).squeeze(1).float()


def _relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return float((actual - reference).abs().amax() / reference.abs().amax())


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12,
    "the SM120 target attention kernel is required",
)
class TestDFlyContextParityGPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        override = get_context().override_server_args(page_size=EXTRA_PAGE)
        override.install()
        cls.addClassCleanup(override.restore)

    def _check_parity(self, *, compressed_layout: str, request_window: bool):
        fixture = _build_fixture(
            compressed_layout=compressed_layout, request_window=request_window
        )
        bs = len(ANCHORS)
        target = [_target_attention(fixture, i) for i in range(len(PAIRED_LAYERS))]
        oracle_error = 0.0
        for layer_index in range(len(PAIRED_LAYERS)):
            for batch in range(bs):
                reference = _dense_attention(
                    fixture.query[batch, 0],
                    _direct_keys(fixture, layer_index, batch),
                    fixture.attn_sink,
                )
                oracle_error = max(
                    oracle_error,
                    _relative_error(target[layer_index][batch], reference),
                )
        self.assertLessEqual(oracle_error, MAX_RELATIVE_ERROR)

        buffers = [
            buffer
            for layer_id in PAIRED_LAYERS
            for buffer in _pool_views(fixture.pool, layer_id)
        ]
        before = [buffer.view(torch.uint8).clone() for buffer in buffers]
        topk, topk_lens = fixture.topk.clone(), fixture.topk_lens.clone()

        keys, mask = gather_dfly_context(
            fixture.pool,
            fixture.backend,
            fixture.req_pool_indices,
            fixture.anchors,
            fixture.topk,
            fixture.topk_lens,
        )

        for buffer, saved in zip(buffers, before):
            self.assertTrue(torch.equal(buffer.view(torch.uint8), saved))
        self.assertTrue(torch.equal(fixture.topk, topk))
        self.assertTrue(torch.equal(fixture.topk_lens, topk_lens))
        self.assertEqual(
            keys.shape, (bs, len(PAIRED_LAYERS), TOPK_WIDTH + WINDOW, KEY_DIM)
        )
        self.assertEqual(mask.shape, keys.shape[:3])
        expected_counts = [
            [
                TOPK_LENGTHS[layer][batch] + fixture.window_locs[batch].numel()
                for layer in range(len(PAIRED_LAYERS))
            ]
            for batch in range(bs)
        ]
        self.assertEqual(mask.sum(dim=-1).tolist(), expected_counts)

        max_error = 0.0
        for layer_index in range(len(PAIRED_LAYERS)):
            for batch in range(bs):
                draft = _dense_attention(
                    fixture.query[batch, 0],
                    keys[batch, layer_index][mask[batch, layer_index]],
                    fixture.attn_sink,
                )
                max_error = max(
                    max_error, _relative_error(draft, target[layer_index][batch])
                )
        print(
            json.dumps(
                {
                    "dfly_context_parity": {
                        "compressed_layout": compressed_layout,
                        "request_window": request_window,
                        "max_relative_error": max_error,
                        "kernel_vs_dense_relative_error": oracle_error,
                        "tolerance": MAX_RELATIVE_ERROR,
                    }
                }
            )
        )
        self.assertLessEqual(max_error, MAX_RELATIVE_ERROR)

    def test_paged_window_fp8_latents(self):
        self._check_parity(compressed_layout="fp8", request_window=False)

    def test_paged_window_fp4_latents(self):
        self._check_parity(compressed_layout="fp4", request_window=False)

    def test_request_rings_fp8_latents(self):
        self._check_parity(compressed_layout="fp8", request_window=True)

    def test_request_rings_fp4_latents(self):
        self._check_parity(compressed_layout="fp4", request_window=True)

    def test_empty_and_invalid_entries_are_masked(self):
        fixture = _build_fixture(compressed_layout="fp4", request_window=False)
        topk = torch.full_like(fixture.topk, -1)
        topk_lens = torch.zeros_like(fixture.topk_lens)
        # One real pick, one padding value and one location no pool holds.
        topk[:, 0, 0] = EXTRA_PAGE
        topk[:, 0, 2] = 2**30
        topk_lens[:, 0] = 3
        topk[:, 1, :] = EXTRA_PAGE

        _, mask = gather_dfly_context(
            fixture.pool,
            fixture.backend,
            fixture.req_pool_indices,
            torch.zeros_like(fixture.anchors),
            topk,
            topk_lens,
        )

        self.assertEqual(
            mask.sum(dim=-1).tolist(),
            [[1] * len(PAIRED_LAYERS)] + [[0] * len(PAIRED_LAYERS)] * 2,
        )


if __name__ == "__main__":
    unittest.main()
