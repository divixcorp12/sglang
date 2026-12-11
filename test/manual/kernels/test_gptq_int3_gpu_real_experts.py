"""GPU GPTQ INT3 decode and prefill against the CPU INT3 kernel on real MiMo REAP288 W3 experts.

Manual: needs the sealed export and a CUDA device. Set ``GPTQ_INT3_REAL_ROOT`` to the export root; run with ``-s`` to
see each layer's relative L2 errors.
"""

import os

import pytest
import torch

ROOT = os.environ.get("GPTQ_INT3_REAL_ROOT", "")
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
