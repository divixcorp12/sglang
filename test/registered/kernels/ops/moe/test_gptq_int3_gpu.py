"""GPU GPTQ INT3 MoE (decode in-graph over slots, prefill over gathered rows) against the CPU INT3 kernel."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K, SLOTS = 1024, 512, 8, 12
# The spec's parity bound: a relative L2 error per token.
BOUND = 1e-3
# Clamps a share of the gate and up dots at these synthetic magnitudes.
ACT_LIMIT = 0.25

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(scope="module")
def layer():
    from sglang.test.kernels.gptq_int3_gpu_reference import random_slabs

    cpu = random_slabs(SLOTS, HIDDEN, INTER, seed=11)
    return cpu, {name: t.cuda() for name, t in cpu.items()}


@pytest.fixture(scope="module", params=[0.0, ACT_LIMIT], ids=["no_limit", "limit"])
def reference(layer, request):
    from sglang.test.kernels.gptq_int3_gpu_reference import CpuInt3Reference

    return CpuInt3Reference(layer[0], request.param), request.param


def _fused(layer, tokens):
    from sglang.srt.layers.moe.gptq_int3_fused_moe import GptqInt3FusedMoE

    return GptqInt3FusedMoE(layer[1], SLOTS, HIDDEN, INTER, TOP_K, "cuda", tokens=tokens)


def _decode_inputs(gen, tokens):
    remap = torch.cat([torch.randperm(SLOTS, generator=gen)[:TOP_K] for _ in range(tokens)])
    # FP16-exact weights: the route tables round weight * keep to FP16, the CPU kernel takes fp32.
    weights = torch.softmax(torch.randn(tokens * TOP_K, generator=gen), 0).half().float()
    x = (torch.randn((tokens, HIDDEN), generator=gen) * 0.5).half()
    return x, weights, remap


def _assert_close(got, want):
    from sglang.test.kernels.gptq_int3_gpu_reference import relative_l2

    error = relative_l2(got, want)
    assert bool(torch.isfinite(got).all()) and float(error.max()) <= BOUND, error.tolist()


@pytest.mark.parametrize("tokens", [1, 2, 3, 4])
def test_decode_matches_the_cpu_kernel(layer, reference, tokens):
    """All routes on the GPU; with several tokens, slots shared by tokens decode their weights once for all."""
    cpu, limit = reference
    fused = _fused(layer, tokens)
    keep = torch.ones(1, device="cuda")
    gen = torch.Generator().manual_seed(100 + tokens)
    for _ in range(4):
        x, weights, remap = _decode_inputs(gen, tokens)
        got = fused.run(x.cuda(), weights.cuda(), remap.cuda(), keep, limit)
        _assert_close(got, cpu.forward(x, remap.reshape(tokens, TOP_K), weights.reshape(tokens, TOP_K)))


@pytest.mark.parametrize("tokens", [1, 4])
def test_cpu_lanes_leave_the_gpu_and_their_partial_seeds_the_output(layer, reference, tokens):
    """Slots taken by CPU lanes: with a zero partial the run is, bit for bit, the run with those routes' weights
    zeroed (no other route's weight or order moves); with the CPU kernel's partial of them it matches the CPU kernel
    over every route; with keep 0 it is zero whatever the partial."""
    from sglang.test.kernels.gptq_int3_gpu_reference import PART_HITS

    cpu, limit = reference
    fused = _fused(layer, tokens)
    keep = torch.ones(1, device="cuda")
    zero = torch.zeros((tokens, HIDDEN), dtype=torch.float32).pin_memory()
    partial = torch.zeros_like(zero).pin_memory()
    gen = torch.Generator().manual_seed(200 + tokens)
    for _ in range(4):
        x, weights, remap = _decode_inputs(gen, tokens)
        union = sorted(set(remap.tolist()))
        picked = [s for s in union if int(torch.randint(0, 2, (1,), generator=gen))] or union[:1]
        on_cpu = torch.isin(remap, torch.tensor(picked))
        lanes = torch.tensor(picked, dtype=torch.int32, device="cuda")
        words = torch.tensor([(1 << len(picked)) - 1, PART_HITS], dtype=torch.int32, device="cuda")
        slots, shaped = remap.reshape(tokens, TOP_K), lambda w: w.reshape(tokens, TOP_K)
        partial.copy_(cpu.forward(x, slots, shaped(torch.where(on_cpu, weights, torch.zeros_like(weights)))))
        xg, rg = x.cuda(), remap.cuda()
        without = fused.run(xg, torch.where(on_cpu, 0.0, weights).cuda(), rg, keep, limit).clone()
        got_zero = fused.run(xg, weights.cuda(), rg, keep, limit, cpu=(words, lanes, zero.data_ptr(), 0)).clone()
        assert torch.equal(got_zero.view(torch.int32), without.view(torch.int32)), picked
        got = fused.run(xg, weights.cuda(), rg, keep, limit, cpu=(words, lanes, partial.data_ptr(), 0)).clone()
        _assert_close(got, cpu.forward(x, slots, shaped(weights)))
        dropped = fused.run(xg, weights.cuda(), rg, torch.zeros_like(keep), limit, cpu=(words, lanes, partial.data_ptr(), 0))
        assert not bool(dropped.any())


@pytest.mark.parametrize("cpu_lanes", [False, True], ids=["gpu_only", "cpu_lanes"])
@pytest.mark.parametrize("tokens", [1, 2, 3, 4])
def test_decode_with_router_weights_matches_the_cpu_kernel(layer, reference, tokens, cpu_lanes):
    """Serving's router weights are not FP16-exact: the route tables round weight * keep to FP16 while the CPU kernel,
    and so the CPU lanes' partial, takes them in fp32. Decode must still meet the bound against the CPU kernel."""
    from sglang.test.kernels.gptq_int3_gpu_reference import PART_HITS, router_weights

    cpu, limit = reference
    fused = _fused(layer, tokens)
    keep = torch.ones(1, device="cuda")
    partial = torch.zeros((tokens, HIDDEN), dtype=torch.float32).pin_memory()
    gen = torch.Generator().manual_seed(600 + tokens)
    for _ in range(4):
        x, _, remap = _decode_inputs(gen, tokens)
        weights = router_weights(gen, tokens, top_k=TOP_K)
        assert not torch.equal(weights.half().float(), weights)
        slots, shaped = remap.reshape(tokens, TOP_K), lambda w: w.reshape(tokens, TOP_K)
        lanes = None
        if cpu_lanes:
            picked = sorted(set(remap.tolist()))[::2]
            on_cpu = torch.isin(remap, torch.tensor(picked))
            partial.copy_(cpu.forward(x, slots, shaped(torch.where(on_cpu, weights, torch.zeros_like(weights)))))
            words = torch.tensor([(1 << len(picked)) - 1, PART_HITS], dtype=torch.int32, device="cuda")
            lanes = (words, torch.tensor(picked, dtype=torch.int32, device="cuda"), partial.data_ptr(), 0)
        got = fused.run(x.cuda(), weights.cuda(), remap.cuda(), keep, limit, cpu=lanes)
        _assert_close(got, cpu.forward(x, slots, shaped(weights)))



@pytest.mark.parametrize("tokens", [1, 4])
def test_graph_replay_equals_eager(layer, tokens):
    """The decode MoE (route tables plus both kernels) captured once: every replay on new inputs equals, bit for bit,
    an eager run on the same inputs."""
    fused = _fused(layer, tokens)
    gen = torch.Generator().manual_seed(300 + tokens)
    x, weights, remap = (t.cuda() for t in _decode_inputs(gen, tokens))
    keep = torch.ones(1, device="cuda")
    fused.run(x, weights, remap, keep, ACT_LIMIT)  # warm the JIT modules outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fused.run(x, weights, remap, keep, ACT_LIMIT)
    for _ in range(3):
        for dst, src in zip((x, weights, remap), _decode_inputs(gen, tokens)):
            dst.copy_(src)
        graph.replay()
        replayed = captured.clone()
        eager = fused.run(x, weights, remap, keep, ACT_LIMIT).clone()
        assert torch.equal(replayed.view(torch.int32), eager.view(torch.int32))


def test_the_moe_keeps_its_slabs_alive(layer):
    """The slot pointer tables hold raw addresses: a MoE built from slabs nobody else holds must still read those
    slabs' bytes after the caller drops them and the allocator hands their blocks out again."""
    from sglang.test.kernels.gptq_int3_gpu_reference import CpuInt3Reference

    fused = _fused((None, {name: t.clone() for name, t in layer[1].items()}), 1)
    reused = [torch.full_like(t, 0x7F) for t in layer[1].values()]
    x, weights, remap = _decode_inputs(torch.Generator().manual_seed(500), 1)
    got = fused.run(x.cuda(), weights.cuda(), remap.cuda(), torch.ones(1, device="cuda"), 0.0)
    _assert_close(got, CpuInt3Reference(layer[0], 0.0).forward(x, remap.reshape(1, TOP_K), weights.reshape(1, TOP_K)))
    del reused



def _engine_layer(slabs):
    """A layer and streamer as the engine leaves them for the in-graph apply: DIRECT, every slot resident, and a
    graph gather of the decode kernel's GPU_MAX_TOKENS tokens."""
    from types import SimpleNamespace

    from sglang.srt.layers.moe.gptq_int3_fused_moe import GPU_MAX_TOKENS

    model = torch.nn.Module()
    model.add_module("experts", torch.nn.Module())
    layer = model.experts
    layer.layer_id, layer.top_k = 1, TOP_K
    layer.int3_num_experts, layer.int3_hidden, layer.int3_inter = SLOTS, HIDDEN, INTER
    cache = SimpleNamespace(
        tensors=slabs,
        capacity=SLOTS,
        scratch_rows=0,
        device=torch.device("cuda"),
        device_residency=SimpleNamespace(insert_direct=True),
        reserves_prefetch_pull_row=False,
    )
    streamer = SimpleNamespace(
        hot_cache=cache, graph_gather_rows=GPU_MAX_TOKENS * TOP_K, row_backend=SimpleNamespace(leased=True)
    )
    return model, layer, streamer


def test_the_formats_moe_apply_matches_the_cpu_kernel_over_hot_slots_and_cpu_lanes(layer):
    """``moe_apply`` (what quant_hook.apply calls in the graph) builds the layer's INT3 MoE once for up to 4 tokens and
    runs it with no SwiGLU clamp: over the hot slots plus the CPU lanes' seeded partials it matches the CPU kernel for
    1 to 4 tokens; ``forget_graph_path_state`` drops the cached MoE so the next apply rebuilds it."""
    from sglang.srt.layers.moe.expert_engine.formats import SlotApplyArgs, get_format
    from sglang.srt.layers.moe.hot_cache_dummy_extend import forget_graph_path_state
    from sglang.test.kernels.gptq_int3_gpu_reference import PART_HITS, CpuInt3Reference

    cpu = CpuInt3Reference(layer[0], 0.0)
    model, moe, streamer = _engine_layer(layer[1])
    fmt = get_format("gptq_int3").for_layer(moe)
    keep = torch.ones(1, device="cuda")
    gen = torch.Generator().manual_seed(700)
    built = None
    for tokens in (1, 2, 3, 4):
        partial = torch.zeros((tokens, HIDDEN), dtype=torch.float32).pin_memory()
        x, weights, remap = _decode_inputs(gen, tokens)
        slots, shaped = remap.reshape(tokens, TOP_K), lambda w: w.reshape(tokens, TOP_K)
        picked = sorted(set(remap.tolist()))[1::2]
        on_cpu = torch.isin(remap, torch.tensor(picked))
        partial.copy_(cpu.forward(x, slots, shaped(torch.where(on_cpu, weights, torch.zeros_like(weights)))))
        words = torch.tensor([(1 << len(picked)) - 1, PART_HITS], dtype=torch.int32, device="cuda")
        lanes = (words, torch.tensor(picked, dtype=torch.int32, device="cuda"), partial.data_ptr(), 0)
        args = SlotApplyArgs(streamer=streamer, keep=keep, swiglu_limit=None, cpu=lanes)
        # The router's int32 remap, shaped [tokens, top_k], as the gather returns it.
        got = fmt.moe_apply(moe, x.cuda(), remap.to(torch.int32).reshape(tokens, TOP_K).cuda(), weights.cuda(), args)
        _assert_close(got, cpu.forward(x, slots, shaped(weights)))
        built = built or moe._gptq_int3_fused_moe
        assert moe._gptq_int3_fused_moe is built
    assert forget_graph_path_state(model) == 1 and not hasattr(moe, "_gptq_int3_fused_moe")
    x, weights, remap = _decode_inputs(gen, 1)
    args = SlotApplyArgs(streamer=streamer, keep=keep, swiglu_limit=None)
    got = fmt.moe_apply(moe, x.cuda(), remap.cuda(), weights.cuda(), args)
    _assert_close(got, cpu.forward(x, remap.reshape(1, TOP_K), weights.reshape(1, TOP_K)))
    assert moe._gptq_int3_fused_moe is not built



def _prefill_inputs(gen, tokens, drop):
    ids = torch.stack([torch.randperm(SLOTS, generator=gen)[:TOP_K] for _ in range(tokens)])
    if drop:
        ids[torch.rand(ids.shape, generator=gen) < 0.1] = -1
    weights = torch.rand((tokens, TOP_K), generator=gen)
    x = (torch.randn((tokens, HIDDEN), generator=gen) * 0.5).half()
    return x, weights, ids


@pytest.mark.parametrize("tokens, drop", [(1, False), (5, True), (64, False), (200, True), (512, False)])
def test_prefill_matches_the_cpu_kernel(layer, reference, tokens, drop):
    """Gathered rows per expert, in the plan's expert order; dropped routes (-1) are skipped like the CPU's."""
    from sglang.kernels.ops.moe.gptq_int3_gpu import gptq_int3_moe_accumulate_planned
    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan

    cpu, limit = reference
    gpu = layer[1]
    x, weights, ids = _prefill_inputs(torch.Generator().manual_seed(400 + tokens), tokens, drop)
    plan = Exl3RoutePlan.from_topk(ids.cuda())
    w13 = {e: tuple(gpu[n][e] for n in ("w13_low2", "w13_high1", "w13_scales")) for e in plan.experts}
    w2 = {e: tuple(gpu[n][e] for n in ("w2_low2", "w2_high1", "w2_scales")) for e in plan.experts}
    out = torch.zeros((tokens, HIDDEN), dtype=torch.float32, device="cuda")
    gptq_int3_moe_accumulate_planned(out, x.cuda(), weights.cuda(), plan, w13, w2, limit or None, plan.experts)
    _assert_close(out, cpu.forward(x, ids, weights))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_prefill_runs_on_every_device(layer):
    """Prefill's over-48-KiB shared-memory opt-in is per device: after launches on one device, a launch on another
    must not be refused, and must match the CPU kernel."""
    from sglang.kernels.ops.moe.gptq_int3_gpu import gptq_int3_moe_accumulate_planned
    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan
    from sglang.test.kernels.gptq_int3_gpu_reference import CpuInt3Reference

    x, weights, ids = _prefill_inputs(torch.Generator().manual_seed(700), 8, False)
    want = CpuInt3Reference(layer[0], 0.0).forward(x, ids, weights)
    for device in ("cuda:0", "cuda:1"):
        with torch.cuda.device(device):
            gpu = {name: t.to(device) for name, t in layer[0].items()}
            plan = Exl3RoutePlan.from_topk(ids.to(device))
            w13 = {e: tuple(gpu[n][e] for n in ("w13_low2", "w13_high1", "w13_scales")) for e in plan.experts}
            w2 = {e: tuple(gpu[n][e] for n in ("w2_low2", "w2_high1", "w2_scales")) for e in plan.experts}
            out = torch.zeros((8, HIDDEN), dtype=torch.float32, device=device)
            gptq_int3_moe_accumulate_planned(out, x.to(device), weights.to(device), plan, w13, w2, None, plan.experts)
            _assert_close(out, want)


class _StagingStreamer:
    """The streamer surface GptqInt3MoEMethod's eager path uses: chunks of ``chunk`` experts copied into one reused
    staging set, each chunk's rows in reverse order so a row is not its expert's position."""

    def __init__(self, slabs, chunk):
        from types import SimpleNamespace

        self.slabs, self.chunk = slabs, chunk
        self.recorded = []
        self.last_prefill_sources = None
        self.last_gather_stats = None
        self.background_read_stats = SimpleNamespace(rows=0)

    def record_routes(self, routed):
        self.recorded.append(routed.clone())

    def prefill_fills(self, source_ids):
        import contextlib

        return contextlib.nullcontext()

    def iter_gather_experts_host(self, source_ids, experts):
        staging = {n: torch.empty((self.chunk, *t.shape[1:]), dtype=t.dtype, device=t.device) for n, t in self.slabs.items()}
        for lo in range(0, len(experts), self.chunk):
            chunk = experts[lo : lo + self.chunk]
            rows = list(reversed(range(len(chunk))))
            for expert, row in zip(chunk, rows):
                for name, slab in self.slabs.items():
                    staging[name][row].copy_(slab[expert])
            yield chunk, rows, staging


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens, chunk", [(5, 3), (64, 5)])
def test_the_methods_eager_path_equals_one_planned_call_over_the_slabs(layer, dtype, tokens, chunk):
    """GptqInt3MoEMethod's eager streamed path (row views over chunked staging rows, x cast to fp16, weights to fp32)
    adds each expert in the plan's order, so it equals one direct call over the layer's slabs bit for bit."""
    from types import SimpleNamespace

    from sglang.kernels.ops.moe.gptq_int3_gpu import gptq_int3_moe_accumulate_planned
    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan
    from sglang.srt.layers.quantization.gptq_int3 import GptqInt3MoEMethod

    gpu = layer[1]
    x16, weights, ids = _prefill_inputs(torch.Generator().manual_seed(900 + tokens), tokens, drop=True)
    x, ids = x16.cuda().to(dtype), ids.cuda()
    streamer = _StagingStreamer(gpu, chunk)
    got = GptqInt3MoEMethod._apply_streamed(
        layer=SimpleNamespace(layer_id=3), streamer=streamer, x=x, topk_weights=weights.cuda(), topk_ids=ids
    )
    plan = Exl3RoutePlan.from_topk(ids)
    w13 = {e: tuple(gpu[n][e] for n in ("w13_low2", "w13_high1", "w13_scales")) for e in plan.experts}
    w2 = {e: tuple(gpu[n][e] for n in ("w2_low2", "w2_high1", "w2_scales")) for e in plan.experts}
    want = torch.zeros((tokens, HIDDEN), dtype=torch.float32, device="cuda")
    gptq_int3_moe_accumulate_planned(want, x.half(), weights.cuda().float(), plan, w13, w2, None, plan.experts)
    assert got.dtype == dtype and torch.equal(got, want.to(dtype))
    flat = ids.reshape(-1)
    assert len(streamer.recorded) == 1 and torch.equal(streamer.recorded[0], flat[flat >= 0])


def test_preallocated_staging_serves_a_whole_prefill_in_capped_chunks():
    """With INT3's eager staging preallocated (what attach does before the KV pool is sized), a prefill over more
    distinct experts than max_gather_rows runs the streamer's real hot-cache gather in chunks of the cap, allocates
    no staging, and equals one planned call over the slabs. A lazy 64-row staging at the first prefill ran a served
    launch out of memory."""
    from types import SimpleNamespace

    from sglang.kernels.ops.moe.gptq_int3_gpu import gptq_int3_moe_accumulate_planned
    from sglang.srt.layers.moe import expert_stream
    from sglang.srt.layers.moe.expert_engine.formats import get_format
    from sglang.srt.layers.moe.gptq_int3_fused_moe import gptq_int3_slab_shapes
    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan
    from sglang.srt.layers.quantization.gptq_int3 import GptqInt3MoEMethod
    from sglang.test.kernels.gptq_int3_gpu_reference import random_slabs
    from sglang.test.moe_expert_fakes import SpecOnlyFormat

    int3 = get_format("gptq_int3")
    cap, experts, tokens = int3.max_gather_rows, int3.max_gather_rows + 16, 64
    slabs = random_slabs(experts, HIDDEN, INTER, seed=17)
    assert {n: (tuple(t.shape[1:]), t.dtype) for n, t in slabs.items()} == gptq_int3_slab_shapes(HIDDEN, INTER)
    fmt = SpecOnlyFormat(slabs, max_gather_rows=cap, preallocate_eager_staging=int3.preallocate_eager_staging)
    layer = torch.nn.Module()
    layer.layer_id = 3
    streamer = expert_stream.ExpertStreamer(layer, tuple(slabs), format=fmt)
    all_miss = lambda ids: (torch.full_like(ids, -1), torch.zeros_like(ids, dtype=torch.bool))
    streamer.hot_cache = SimpleNamespace(lookup=all_miss, capacity=1)
    gather, chunks = streamer._gather_experts_host, []
    streamer._gather_experts_host = lambda ids: chunks.append(ids.numel()) or gather(ids)
    gen = torch.Generator().manual_seed(1100)
    ids = torch.stack([torch.randperm(experts, generator=gen)[:TOP_K] for _ in range(tokens)]).cuda()
    weights = torch.rand((tokens, TOP_K), generator=gen).cuda()
    x = (torch.randn((tokens, HIDDEN), generator=gen) * 0.5).half().cuda()
    expert_stream._STAGING.clear()
    try:
        assert fmt.preallocate_eager_staging
        streamer.preallocate_eager_staging(torch.device("cuda", torch.cuda.current_device()))
        staged = dict(expert_stream._STAGING)
        assert len(staged) == len(slabs) and {b.shape[0] for b in staged.values()} == {cap}
        got = GptqInt3MoEMethod._apply_streamed(
            layer=SimpleNamespace(layer_id=3), streamer=streamer, x=x, topk_weights=weights, topk_ids=ids
        )
        assert expert_stream._STAGING.keys() == staged.keys()
        assert all(expert_stream._STAGING[key] is buffer for key, buffer in staged.items())
    finally:
        expert_stream._STAGING.clear()
    plan = Exl3RoutePlan.from_topk(ids)
    distinct = len(plan.experts)
    assert distinct > cap and chunks == [cap, distinct - cap]
    gpu = {name: t.cuda() for name, t in slabs.items()}
    w13 = {e: tuple(gpu[n][e] for n in ("w13_low2", "w13_high1", "w13_scales")) for e in plan.experts}
    w2 = {e: tuple(gpu[n][e] for n in ("w2_low2", "w2_high1", "w2_scales")) for e in plan.experts}
    want = torch.zeros((tokens, HIDDEN), dtype=torch.float32, device="cuda")
    gptq_int3_moe_accumulate_planned(want, x, weights, plan, w13, w2, None, plan.experts)
    assert torch.equal(got, want.half())



def test_wrappers_refuse_mismatches(layer):
    """Each refusal names what is wrong; none falls back."""
    from sglang.kernels.ops.moe.gptq_int3_gpu import gptq_int3_moe, gptq_int3_moe_accumulate_planned
    from sglang.srt.layers.moe.gptq_int3_fused_moe import GptqInt3FusedMoE, gptq_int3_slot_pointer_tables
    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan

    gpu = layer[1]
    with pytest.raises(ValueError, match="1-4 tokens"):
        GptqInt3FusedMoE(gpu, SLOTS, HIDDEN, INTER, TOP_K, "cuda", tokens=5)
    with pytest.raises(ValueError, match="w13_scales"):
        gptq_int3_slot_pointer_tables({**gpu, "w13_scales": gpu["w13_scales"].view(torch.uint8)}, SLOTS, HIDDEN, INTER)
    with pytest.raises(ValueError, match="fewer than"):
        gptq_int3_slot_pointer_tables(gpu, SLOTS + 1, HIDDEN, INTER)
    with pytest.raises(ValueError, match=r"w13_low2 .*\[slots, 2048, 256\]"):
        gptq_int3_slot_pointer_tables(gpu, SLOTS, HIDDEN, INTER * 2)
    fused = GptqInt3FusedMoE(gpu, SLOTS, HIDDEN, INTER, TOP_K, "cuda", tokens=2)
    x = torch.zeros((3, HIDDEN), device="cuda")
    with pytest.raises(ValueError, match="1-2 tokens"):
        fused.run(x, torch.ones(3 * TOP_K, device="cuda"), torch.zeros(3 * TOP_K, device="cuda", dtype=torch.int64),
                  torch.ones(1, device="cuda"), 0.0)
    decode = (fused.x16[:1], fused.out[:1], fused.middle[:TOP_K], fused.down[:TOP_K], fused.arrivals,
              fused.expert_count, fused.det, fused.remap64[:TOP_K], fused.inv_order[:TOP_K], fused.token_sorted[:TOP_K],
              fused.weight_sorted[:TOP_K])
    with pytest.raises(ValueError, match="six slot pointer tables"):
        gptq_int3_moe(*decode, fused.tables[:5], 0.0)
    with pytest.raises(Exception, match="x16"):
        gptq_int3_moe(fused.out[:1], *decode[1:], fused.tables, 0.0)
    with pytest.raises(Exception, match="w2_scales"):
        gptq_int3_moe(*decode, (*fused.tables[:5], fused.tables[5][:-1]), 0.0)
    with pytest.raises(Exception, match="act_limit"):
        gptq_int3_moe(*decode, fused.tables, -1.0)
    plan = Exl3RoutePlan.from_topk(torch.tensor([[0, 1]], device="cuda"))
    planes = {e: tuple(gpu[n][e] for n in ("w13_low2", "w13_high1", "w13_scales")) for e in (0, 1)}
    down = {e: tuple(gpu[n][e] for n in ("w2_low2", "w2_high1", "w2_scales")) for e in (0, 1)}
    out = torch.zeros((1, HIDDEN), device="cuda")
    weights = torch.ones((1, 2), device="cuda")
    with pytest.raises(ValueError, match="float16"):
        gptq_int3_moe_accumulate_planned(out, x[:1], weights, plan, planes, down, None, [0, 1])
    x16 = x[:1].half()
    with pytest.raises(ValueError, match="float32"):
        gptq_int3_moe_accumulate_planned(out, x16, weights.half(), plan, planes, down, None, [0, 1])
    with pytest.raises(ValueError, match="low2, high1, scales"):
        gptq_int3_moe_accumulate_planned(out, x16, weights, plan, {0: planes[0][:2]}, down, None, [0])
    with pytest.raises(Exception, match="w2_high1"):
        bad = {0: (down[0][0], down[0][1][:, :-1], down[0][2])}
        gptq_int3_moe_accumulate_planned(out, x16, weights, plan, planes, bad, None, [0])
