"""GPU GPTQ INT3 decode and prefill against the CPU INT3 kernel on real MiMo REAP288 W3 experts.

Manual: needs the sealed export and a CUDA device. Set ``GPTQ_INT3_REAL_ROOT`` to the export root, and for the engine
path ``GPTQ_INT3_REAL_IMAGE_ROOTS`` to the row-image roots (os.pathsep-separated, e.g.
``/mnt/nvme0/mimo_int3:/mnt/nvme2/mimo_int3``); run with ``-s`` to see each layer's relative L2 errors. Both are only
read.
"""

import json
import os

import pytest
import torch

ROOT = os.environ.get("GPTQ_INT3_REAL_ROOT", "")
IMAGE_ROOTS = os.environ.get("GPTQ_INT3_REAL_IMAGE_ROOTS", "")
MANIFEST_SHA256 = "7b1445ed9cd90d94cfc98e3cde385c618d4a133dc8adcd0cf031f890aa6b5c65"
LAYERS = (1, 10, 20, 30, 40, 50, 60, 69)
EXPERTS_PER_LAYER = 16
TOP_K = 8
BOUND = 1e-3
# MiMo's SwiGLU clamp is off (activation limit 0); a second pass with a clamp exercises the clamped path on real dots.
ACT_LIMITS = (0.0, 2.0)

pytestmark = pytest.mark.skipif(
    not ROOT or not torch.cuda.is_available(), reason="requires GPTQ_INT3_REAL_ROOT and CUDA"
)


@pytest.fixture(scope="module")
def exported():
    from sglang.srt.layers.moe.cpu_experts.gptq_int3 import ExportedExperts

    return ExportedExperts(ROOT, expected_manifest_sha256=MANIFEST_SHA256)


def _layer_slabs(exported, layer):
    from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES

    rows = [exported.load(layer, expert) for expert in range(EXPERTS_PER_LAYER)]
    return {name: torch.stack([row[name] for row in rows]) for name in SLAB_NAMES}


def _report(kind, layer, limit, errors):
    errors = torch.cat(errors)
    print(
        f"{kind} layer {layer} limit {limit}: max {float(errors.max()):.3e} mean {float(errors.mean()):.3e} "
        f"over {errors.numel()} token outputs"
    )
    return errors


@pytest.mark.parametrize("layer", LAYERS)
def test_real_experts_gpu_matches_cpu(exported, layer):
    from sglang.srt.layers.moe.gptq_int3_fused_moe import GptqInt3FusedMoE
    from sglang.test.kernels.gptq_int3_gpu_reference import PART_HITS, CpuInt3Reference, relative_l2

    cpu_slabs = _layer_slabs(exported, layer)
    gpu_slabs = {name: t.cuda() for name, t in cpu_slabs.items()}
    hidden = cpu_slabs["w2_low2"].shape[1]
    inter = cpu_slabs["w13_low2"].shape[1] // 2
    gen = torch.Generator().manual_seed(layer)
    keep = torch.ones(1, device="cuda")
    for limit in ACT_LIMITS:
        cpu = CpuInt3Reference(cpu_slabs, limit, threads=16)
        decode_errors, prefill_errors = [], []
        for tokens in (1, 2, 3, 4):
            fused = GptqInt3FusedMoE(gpu_slabs, EXPERTS_PER_LAYER, hidden, inter, TOP_K, "cuda", tokens=tokens)
            zero = torch.zeros((tokens, hidden), dtype=torch.float32).pin_memory()
            partial = torch.zeros_like(zero).pin_memory()
            for _ in range(3):
                remap = torch.cat([torch.randperm(EXPERTS_PER_LAYER, generator=gen)[:TOP_K] for _ in range(tokens)])
                weights = torch.softmax(torch.randn(tokens * TOP_K, generator=gen), 0).half().float()
                x = torch.randn((tokens, hidden), generator=gen).half()
                slots = remap.reshape(tokens, TOP_K)
                want = cpu.forward(x, slots, weights.reshape(tokens, TOP_K))
                got = fused.run(x.cuda(), weights.cuda(), remap.cuda(), keep, limit)
                decode_errors.append(relative_l2(got, want))
                union = sorted(set(remap.tolist()))
                picked = union[: len(union) // 2]
                on_cpu = torch.isin(remap, torch.tensor(picked))
                partial.copy_(cpu.forward(x, slots, torch.where(on_cpu, weights, 0.0).reshape(tokens, TOP_K)))
                lanes = torch.tensor(picked, dtype=torch.int32, device="cuda")
                words = torch.tensor([(1 << len(picked)) - 1, PART_HITS], dtype=torch.int32, device="cuda")
                seeded = fused.run(
                    x.cuda(), weights.cuda(), remap.cuda(), keep, limit, cpu=(words, lanes, partial.data_ptr(), 0)
                )
                decode_errors.append(relative_l2(seeded, want))
        for tokens in (1, 37, 512):
            prefill_errors.append(_prefill_error(cpu, gpu_slabs, hidden, tokens, gen, limit))
        decode = _report("decode", layer, limit, decode_errors)
        prefill = _report("prefill", layer, limit, prefill_errors)
        assert float(decode.max()) <= BOUND and float(prefill.max()) <= BOUND


@pytest.mark.parametrize("layer", LAYERS)
def test_real_experts_router_weights_decode(exported, layer):
    """Router weights as serving has them (sigmoid over 288, top-8, renormalized; not FP16-exact): the route tables
    round them to FP16, the CPU kernel and its lanes take fp32. Decode for 1-4 tokens, with and without CPU lanes."""
    from sglang.srt.layers.moe.gptq_int3_fused_moe import GptqInt3FusedMoE
    from sglang.test.kernels.gptq_int3_gpu_reference import PART_HITS, CpuInt3Reference, relative_l2, router_weights

    cpu_slabs = _layer_slabs(exported, layer)
    gpu_slabs = {name: t.cuda() for name, t in cpu_slabs.items()}
    hidden = cpu_slabs["w2_low2"].shape[1]
    inter = cpu_slabs["w13_low2"].shape[1] // 2
    gen = torch.Generator().manual_seed(1000 + layer)
    keep = torch.ones(1, device="cuda")
    for limit in ACT_LIMITS:
        cpu = CpuInt3Reference(cpu_slabs, limit, threads=16)
        plain, seeded = [], []
        for tokens in (1, 2, 3, 4):
            fused = GptqInt3FusedMoE(gpu_slabs, EXPERTS_PER_LAYER, hidden, inter, TOP_K, "cuda", tokens=tokens)
            partial = torch.zeros((tokens, hidden), dtype=torch.float32).pin_memory()
            for _ in range(3):
                remap = torch.cat([torch.randperm(EXPERTS_PER_LAYER, generator=gen)[:TOP_K] for _ in range(tokens)])
                weights = router_weights(gen, tokens, top_k=TOP_K)
                x = torch.randn((tokens, hidden), generator=gen).half()
                slots = remap.reshape(tokens, TOP_K)
                want = cpu.forward(x, slots, weights.reshape(tokens, TOP_K))
                plain.append(relative_l2(fused.run(x.cuda(), weights.cuda(), remap.cuda(), keep, limit), want))
                picked = sorted(set(remap.tolist()))[::2]
                on_cpu = torch.isin(remap, torch.tensor(picked))
                partial.copy_(cpu.forward(x, slots, torch.where(on_cpu, weights, 0.0).reshape(tokens, TOP_K)))
                lanes = torch.tensor(picked, dtype=torch.int32, device="cuda")
                words = torch.tensor([(1 << len(picked)) - 1, PART_HITS], dtype=torch.int32, device="cuda")
                got = fused.run(x.cuda(), weights.cuda(), remap.cuda(), keep, limit, cpu=(words, lanes, partial.data_ptr(), 0))
                seeded.append(relative_l2(got, want))
        plain = _report("router decode", layer, limit, plain)
        seeded = _report("router decode, CPU lanes", layer, limit, seeded)
        assert float(plain.max()) <= BOUND and float(seeded.max()) <= BOUND



@pytest.mark.skipif(not IMAGE_ROOTS, reason="requires GPTQ_INT3_REAL_IMAGE_ROOTS")
@pytest.mark.parametrize("layer", (LAYERS[0], LAYERS[-1]))
def test_real_moe_apply_over_row_image_slots_matches_cpu(exported, layer):
    """The engine path end to end on real experts, read-only: the format's row source reads the slots from the row
    images on GPTQ_INT3_REAL_IMAGE_ROOTS (they must be the export's planes), and ``moe_apply`` over them, with CPU lanes
    seeding half the slots, matches the CPU kernel for 1 to 4 tokens."""
    from contextlib import ExitStack
    from types import SimpleNamespace

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.expert_engine.formats import SlotApplyArgs, get_format
    from sglang.test.kernels.gptq_int3_gpu_reference import PART_HITS, CpuInt3Reference, relative_l2

    cpu_slabs = _layer_slabs(exported, layer)
    moe = torch.nn.Module()
    moe.layer_id, moe.top_k = layer, TOP_K
    moe.int3_num_experts, moe.int3_hidden, moe.int3_inter = 288, cpu_slabs["w2_low2"].shape[1], cpu_slabs["w13_low2"].shape[1] // 2
    fmt = get_format("gptq_int3").for_layer(moe)
    with ExitStack() as stack:
        for field, value in (
            (envs.SGLANG_EXPERT_STREAM_MIRROR, json.dumps({"dirs": IMAGE_ROOTS})),
            (envs.SGLANG_EXPERT_STREAM_EXPERT_DIR, ROOT),
            (envs.SGLANG_EXPERT_STREAM_EXPERT_MANIFEST_SHA256, MANIFEST_SHA256),
            (envs.SGLANG_EXPERT_STREAM_FILE_READER, "uring_direct"),
        ):
            stack.enter_context(field.override(value))
        source = fmt.default_row_source(None, fmt.tensor_specs(None), "auto")
        host = {s.name: torch.empty((EXPERTS_PER_LAYER, *s.row_shape), dtype=s.dtype) for s in fmt.tensor_specs(None)}
        source.read(torch.arange(EXPERTS_PER_LAYER), host)
    for name, want in cpu_slabs.items():
        assert torch.equal(host[name].view(torch.uint8), want.view(torch.uint8)), name
    cache = SimpleNamespace(
        tensors={name: t.cuda() for name, t in host.items()},
        capacity=EXPERTS_PER_LAYER,
        scratch_rows=0,
        device=torch.device("cuda"),
        device_residency=SimpleNamespace(insert_direct=True),
        reserves_prefetch_pull_row=False,
    )
    streamer = SimpleNamespace(hot_cache=cache, graph_gather_rows=4 * TOP_K, row_backend=SimpleNamespace(leased=True))
    cpu = CpuInt3Reference(cpu_slabs, 0.0, threads=16)
    gen = torch.Generator().manual_seed(2000 + layer)
    keep = torch.ones(1, device="cuda")
    errors = []
    for tokens in (1, 2, 3, 4):
        partial = torch.zeros((tokens, fmt.hidden), dtype=torch.float32).pin_memory()
        for _ in range(3):
            remap = torch.cat([torch.randperm(EXPERTS_PER_LAYER, generator=gen)[:TOP_K] for _ in range(tokens)])
            weights = torch.softmax(torch.randn(tokens * TOP_K, generator=gen), 0).half().float()
            x = torch.randn((tokens, fmt.hidden), generator=gen).half()
            slots = remap.reshape(tokens, TOP_K)
            picked = sorted(set(remap.tolist()))[::2]
            on_cpu = torch.isin(remap, torch.tensor(picked))
            partial.copy_(cpu.forward(x, slots, torch.where(on_cpu, weights, 0.0).reshape(tokens, TOP_K)))
            words = torch.tensor([(1 << len(picked)) - 1, PART_HITS], dtype=torch.int32, device="cuda")
            lanes = (words, torch.tensor(picked, dtype=torch.int32, device="cuda"), partial.data_ptr(), 0)
            args = SlotApplyArgs(streamer=streamer, keep=keep, swiglu_limit=None, cpu=lanes)
            got = fmt.moe_apply(moe, x.cuda(), slots.to(torch.int32).cuda(), weights.cuda(), args)
            errors.append(relative_l2(got, cpu.forward(x, slots, weights.reshape(tokens, TOP_K))))
    errors = _report("moe_apply over row images", layer, 0.0, errors)
    assert float(errors.max()) <= BOUND



def _prefill_error(cpu, gpu_slabs, hidden, tokens, gen, limit):
    from sglang.kernels.ops.moe.gptq_int3_gpu import gptq_int3_moe_accumulate_planned
    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan
    from sglang.test.kernels.gptq_int3_gpu_reference import relative_l2

    ids = torch.stack([torch.randperm(EXPERTS_PER_LAYER, generator=gen)[:TOP_K] for _ in range(tokens)])
    weights = torch.softmax(torch.randn((tokens, TOP_K), generator=gen), -1)
    x = torch.randn((tokens, hidden), generator=gen).half()
    plan = Exl3RoutePlan.from_topk(ids.cuda())
    w13 = {e: tuple(gpu_slabs[n][e] for n in ("w13_low2", "w13_high1", "w13_scales")) for e in plan.experts}
    w2 = {e: tuple(gpu_slabs[n][e] for n in ("w2_low2", "w2_high1", "w2_scales")) for e in plan.experts}
    out = torch.zeros((tokens, hidden), dtype=torch.float32, device="cuda")
    gptq_int3_moe_accumulate_planned(out, x.cuda(), weights.cuda(), plan, w13, w2, limit or None, plan.experts)
    return relative_l2(out, cpu.forward(x, ids, weights))
