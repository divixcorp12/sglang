"""GPU GPTQ INT3 decode MoE microbenchmark at MiMo's dimensions, with a working set far past the RTX 5090's L2.

Each timed replay runs ``GROUPS`` decode layers, each on its own ``ROUTES`` slots, so no plane is read twice within a
replay and the bytes read per replay exceed L2 (96 MiB) many times over. Run under ``cc-gpu.lock``:

    flock /data/models/slang/nvfp4-work/cc-gpu.lock taskset -c 0-27,56-83 python bench_gptq_int3_gpu_decode.py
"""

import argparse
import time

import torch

HIDDEN, INTER, TOP_K = 6144, 2048, 8
L2_BYTES = 96 << 20
# GDDR7 512-bit at 28 Gb/s (NVIDIA's RTX 5090 specification).
HBM_PEAK_GBS = 1792.0


def expert_bytes() -> int:
    from sglang.srt.layers.moe.gptq_int3_fused_moe import gptq_int3_slab_shapes

    return sum(
        rows * cols * (2 if dtype == torch.float16 else 1)
        for (rows, cols), dtype in gptq_int3_slab_shapes(HIDDEN, INTER).values()
    )


def gpu_slabs(slots: int) -> dict[str, torch.Tensor]:
    from sglang.srt.layers.moe.gptq_int3_fused_moe import gptq_int3_slab_shapes

    slabs = {}
    for name, (shape, dtype) in gptq_int3_slab_shapes(HIDDEN, INTER).items():
        if dtype == torch.uint8:
            slabs[name] = torch.randint(0, 256, (slots, *shape), dtype=torch.uint8, device="cuda")
        else:
            slabs[name] = ((torch.rand((slots, *shape), device="cuda") * 0.025 + 0.005)).half()
    return slabs


def bench_gpu(tokens: int, shared: bool, groups: int, replays: int) -> None:
    from sglang.srt.layers.moe.gptq_int3_fused_moe import GptqInt3FusedMoE

    # Distinct slots per group; with ``shared`` every token routes the same TOP_K slots (one decode per slot).
    distinct = TOP_K if shared else tokens * TOP_K
    slots = groups * distinct
    fused = GptqInt3FusedMoE(gpu_slabs(slots), slots, HIDDEN, INTER, TOP_K, "cuda", tokens=tokens)
    x = torch.randn((tokens, HIDDEN), device="cuda").half()
    weights = torch.full((tokens * TOP_K,), 1.0 / TOP_K, device="cuda")
    keep = torch.ones(1, device="cuda")
    remaps = []
    for g in range(groups):
        base = torch.arange(g * distinct, (g + 1) * distinct, device="cuda")
        remaps.append(base.repeat(tokens) if shared else base)
    for remap in remaps:
        fused.run(x, weights, remap, keep, 0.0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for remap in remaps:
            fused.run(x, weights, remap, keep, 0.0)
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    seconds = start.elapsed_time(end) / 1e3 / (replays * groups)
    read = distinct * expert_bytes()
    gbs = read / seconds / 1e9
    print(
        f"tokens {tokens} {'shared' if shared else 'distinct'} slots: {distinct} experts/layer, "
        f"working set {slots * expert_bytes() / 2**30:.2f} GiB ({slots * expert_bytes() / L2_BYTES:.0f}x L2); "
        f"{seconds * 1e6:.1f} us/layer, {seconds * 1e6 / distinct:.2f} us/expert, {gbs:.0f} GB/s "
        f"({100 * gbs / HBM_PEAK_GBS:.0f}% of {HBM_PEAK_GBS:.0f})"
    )


def bench_cpu(threads: int, calls: int) -> None:
    from sglang.test.kernels.gptq_int3_gpu_reference import CpuInt3Reference, random_slabs

    slots = 64
    cpu = CpuInt3Reference(random_slabs(slots, HIDDEN, INTER, seed=1), 0.0, threads=threads)
    x = torch.randn((1, HIDDEN)).half()
    weights = torch.full((1, TOP_K), 1.0 / TOP_K)
    routes = [torch.arange(g * TOP_K, (g + 1) * TOP_K).reshape(1, TOP_K) for g in range(slots // TOP_K)]
    cpu.forward(x, routes[0], weights)
    start = time.perf_counter()
    for i in range(calls):
        cpu.forward(x, routes[i % len(routes)], weights)
    seconds = (time.perf_counter() - start) / calls
    print(
        f"CPU INT3 kernel, {threads} threads: {seconds * 1e3:.2f} ms/layer (1 token, {TOP_K} experts), "
        f"{seconds * 1e3 / TOP_K:.3f} ms/expert, {TOP_K * expert_bytes() / seconds / 1e9:.1f} GB/s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--cpu-threads", type=int, default=0, help="also time the CPU kernel with this many threads")
    args = parser.parse_args()
    print(f"{torch.cuda.get_device_name()}; one expert's planes are {expert_bytes()} bytes")
    for tokens, shared in ((1, False), (2, False), (4, False), (4, True)):
        bench_gpu(tokens, shared, args.groups, args.replays)
    if args.cpu_threads:
        bench_cpu(args.cpu_threads, 40)


if __name__ == "__main__":
    main()
