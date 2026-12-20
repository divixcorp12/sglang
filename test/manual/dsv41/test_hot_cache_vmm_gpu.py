"""VmmHotCacheBacking on the GPU: tensors on per-tensor VMM reservations, and release_tail frees trailing granules.

Checks that the tensors take the requested shapes and dtypes and are writable; that after release_tail the kept rows
keep their addresses and contents; that cudaMemGetInfo's free memory rises by the released bytes; and that the same
holds in a child process with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True while torch allocates around it (two
VMM users in one process). Small sizes: a few hundred MiB at most.
"""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SPECS = [("w13", 26, (2, 320, 144, 48), torch.int16), ("suh", 26, (2, 5120), torch.float16)]


def _check(keep: int) -> dict:
    from sglang.srt.layers.moe.hot_cache_vmm import VmmHotCacheBacking, tail_release

    dev = torch.device("cuda", torch.cuda.current_device())
    backing = VmmHotCacheBacking(dev, SPECS)
    out = {}
    for name, rows, shape, dtype in SPECS:
        t = backing.tensors[name]
        assert t.shape == (rows,) + shape and t.dtype == dtype and t.is_cuda
        for i in range(rows):
            t[i].fill_(i + 1)
    before = {n: (t.data_ptr(), t[:keep].clone()) for n, t in backing.tensors.items()}
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info()[0]
    freed = backing.release_tail(keep)
    free1 = torch.cuda.mem_get_info()[0]
    assert "suh" not in backing._reservations  # below MIN_VMM_GRANULES: on torch.empty
    expect = sum(
        tail_release(row_bytes=backing.row_bytes[n], rows=r, keep_rows=keep, granularity=backing.granularity).nbytes
        for n, r, _, _ in SPECS
        if n in backing._reservations
    )
    assert freed == expect > 0
    for n, t in backing.tensors.items():
        assert t.data_ptr() == before[n][0]
        assert torch.equal(t[:keep], before[n][1])  # kept rows still backed, contents intact
    out["freed"], out["free_rise"] = freed, free1 - free0
    backing.close()
    return out


def test_release_frees_trailing_granules_and_keeps_the_rest():
    out = _check(keep=20)
    # Free memory rises by the released granules (other processes may move it a little).
    assert abs(out["free_rise"] - out["freed"]) <= 64 << 20, out


def test_context_pool_rows_grow_and_shrink_in_place():
    """ResizablePageRows with the production row sizes (256-token pages, ratio-1 and ratio-2 KV and index)."""
    from sglang.srt.mem_cache.kv_vmm_backing import ResizablePageRows

    dev = torch.device("cuda", torch.cuda.current_device())
    start, most = 401, 2001
    arena = ResizablePageRows(dev, reserved_pages=most, backed_pages=start)
    rows = [
        arena.add(rows_per_page=n, row_bytes=b)
        for n, b in ((1, 149_760), (4, 17_408 // 4), (1, 74_880), (2, 8_704 // 2))
    ]
    per_page = [len(r) // most for r in rows]
    for r, n in zip(rows, per_page):
        assert not r[: start * n].any()
        r[: start * n] = 7
    addresses = [r.data_ptr() for r in rows]
    for _ in range(2):
        torch.cuda.synchronize()
        free0 = torch.cuda.mem_get_info()[0]
        expect = arena.bytes_to_back(most)
        added = arena.resize(most)
        assert added == expect > 0
        assert abs(free0 - torch.cuda.mem_get_info()[0] - added) <= 64 << 20
        for r, n in zip(rows, per_page):
            assert (r[: start * n] == 7).all() and not r[start * n :].any()
            r[start * n :] = 9
        assert arena.resize(start) == -added
        assert abs(free0 - torch.cuda.mem_get_info()[0]) <= 64 << 20
        for r, n in zip(rows, per_page):
            assert (r[: start * n] == 7).all()
    assert [r.data_ptr() for r in rows] == addresses


def test_split_copy_of_a_partly_backed_pool():
    """FlashMLA's 64-token copy lives in the pool's rows: it touches backed pages only, before and after a grow."""
    from sglang.kernels.ops.attention import flash_mla_sm120 as kernel
    from sglang.srt.mem_cache.kv_vmm_backing import ResizablePageRows
    from sglang.srt.runtime_context import get_resources

    dev = torch.device("cuda", torch.cuda.current_device())
    start, most, ps = 401, 2001, 256
    arena = ResizablePageRows(dev, reserved_pages=most, backed_pages=start)
    rows = arena.add(rows_per_page=1, row_bytes=149_760)
    key = kernel._split_buffer_key(kernel._EXTRA_TAG, rows.device)
    try:
        kernel.use_extra_split_rows(ps, lambda n, nbytes: arena.add(rows_per_page=n, row_bytes=nbytes))
        copy = get_resources().buffers[key]
        for backed in (start, most, start):
            arena.resize(backed)
            pages = torch.tensor([0, 1, backed // 2, backed - 1], device=dev)
            rows[pages] = torch.randint(0, 256, (len(pages), 149_760), dtype=torch.uint8, device=dev)
            view = rows[:, : ps * 584].view(most, ps, 1, 584)
            tokens = (pages[:, None] * ps + torch.arange(0, ps, 64, device=dev)).int()
            out = kernel._extra_kv_to_64(view, tokens)
            assert out.data_ptr() == copy.data_ptr() and out.shape[0] == most * ps // 64
            for page in pages.tolist():
                for sub in range(ps // 64):
                    got = copy[page * 4 + sub]
                    assert torch.equal(got[: 64 * 576], rows[page, sub * 64 * 576 : (sub + 1) * 64 * 576])
                    scale = ps * 576 + sub * 512
                    assert torch.equal(got[64 * 576 : 64 * 584], rows[page, scale : scale + 512])
    finally:
        get_resources().buffers.pop(key, None)





def test_works_beside_expandable_segments():
    code = textwrap.dedent(
        f"""
        import sys, torch
        sys.path.insert(0, {os.path.dirname(__file__)!r})
        from test_hot_cache_vmm_gpu import _check
        pad = [torch.empty(64 << 20, dtype=torch.uint8, device="cuda") for _ in range(3)]
        out = _check(keep=13)
        more = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        more.fill_(1); torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["num_alloc_retries"] == 0
        print("OK", out)
        """
    )
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "OK" in r.stdout, r.stdout + r.stderr
