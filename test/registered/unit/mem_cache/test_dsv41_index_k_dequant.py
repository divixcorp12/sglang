"""DSV4.1 torch prefill indexer: the memory-bounded key readback and scoring are bit-identical to the one-shot forms."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.layers.quantization.fp8 import DSV4_DEQUANT_FP4_TABLE
from sglang.srt.mem_cache import deepseek_v4_memory_pool as memory_pool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 64
NUM_PAGES = 5
BLOCK = 16


def make_pool() -> SimpleNamespace:
    gen = torch.Generator().manual_seed(0)
    buf = torch.randint(
        0, 256, (NUM_PAGES, PAGE_SIZE * 68), dtype=torch.uint8, generator=gen
    )
    # ue8m0 exponents near the bias keep every product finite in bf16.
    buf[:, PAGE_SIZE * 64 :] = buf[:, PAGE_SIZE * 64 :] % 16 + 119
    return SimpleNamespace(
        use_fp4_indexer=True,
        index_k_with_scale_buffer=[buf],
        start_layer=0,
        size=NUM_PAGES * PAGE_SIZE,
        page_size=PAGE_SIZE,
        index_head_dim=128,
    )


def one_shot_dequant(pool: SimpleNamespace, slots: torch.Tensor) -> torch.Tensor:
    buf = pool.index_k_with_scale_buffer[0]
    page, off = slots // PAGE_SIZE, slots % PAGE_SIZE
    payload = buf[:, : PAGE_SIZE * 64].view(NUM_PAGES, PAGE_SIZE, 64)[page, off]
    exps = buf[:, PAGE_SIZE * 64 :].view(NUM_PAGES, PAGE_SIZE, 4)[page, off]
    codes = torch.stack([payload & 0x0F, payload >> 4], dim=-1).flatten(1).long()
    scales = torch.exp2(exps.float() - 127).repeat_interleave(32, dim=-1)
    return (DSV4_DEQUANT_FP4_TABLE[codes] * scales).to(torch.bfloat16)


@pytest.mark.parametrize("n", [0, 1, BLOCK - 1, BLOCK, BLOCK + 1, 5 * BLOCK + 3])
def test_blocks_match_the_one_shot_dequant(n):
    pool = make_pool()
    slots = torch.randperm(pool.size, generator=torch.Generator().manual_seed(n))[:n]
    with patch.object(memory_pool, "_INDEX_K_DEQUANT_ROWS", BLOCK):
        got = memory_pool.DeepSeekV4IndexerPool.get_index_k_dequant(pool, 0, slots)
    assert got.dtype == torch.bfloat16 and got.shape == (n, 128)
    assert torch.equal(got, one_shot_dequant(pool, slots))


def test_no_slots_reads_the_whole_pool():
    pool = make_pool()
    with patch.object(memory_pool, "_INDEX_K_DEQUANT_ROWS", BLOCK):
        got = memory_pool.DeepSeekV4IndexerPool.get_index_k_dequant(pool, 0)
    assert torch.equal(got, one_shot_dequant(pool, torch.arange(pool.size)))


def test_in_place_scores_match_and_leave_the_inputs_alone():
    gen = torch.Generator().manual_seed(1)
    q = torch.randn(3, 32, 128, generator=gen).to(torch.bfloat16)
    k = torch.randn(50, 128, generator=gen).to(torch.bfloat16)
    weights = torch.randn(3, 32, generator=gen).to(torch.bfloat16)
    inputs = [t.clone() for t in (q, k, weights)]
    s = torch.einsum("bhd,nd->bhn", q, k)
    expected = (s.relu() * weights.unsqueeze(-1)).sum(dim=1).float()
    assert torch.equal(DeepseekV41Indexer.scores(None, q, k, weights), expected)
    assert all(torch.equal(a, b) for a, b in zip((q, k, weights), inputs))
