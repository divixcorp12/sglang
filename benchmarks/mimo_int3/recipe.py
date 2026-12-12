"""The MiMo-V2.6-Pro REAP288 W3 decode recipe: routed experts in GPTQ INT3 on the CPU, everything else on the GPU.

This is the launch of server run s1eaglebandtask at 3f95b2627d (2026-12-03): mean decode 237.8 ms/token over ten
32-token prompts, first prompt 17.9 s, peak VRAM 24,900 MiB. Until now it lived only in two scratch scripts on divix01
(`/mnt/nvme4/mimo-reap/int3-perf-v1/serve_decode.sh` and `run_config.sh`); every later MiMo measurement starts here.
The handoff `docs/superpowers/handoffs/2026-12-09-mimo-dsv41-perf-port-and-toggle-names.md` says what DSV4.1 work
can carry over and what each step needs.

Two arms, measured on the same box until cutover (F214). The separate arm (`base_env`, `ServerArgs()`) keeps the INT3
experts off the expert-stream engine: they have their own per-layer cache and loader
(`layers/moe/cpu_experts/gptq_int3_moe.py`), configured by the `SGLANG_GPTQ_INT3_*` names below; with
`breakable_graph=True` it is the 204.9 ms/token baseline. The engine arm (`engine_env`, `ServerArgs(engine=True)`)
serves them through the engine on DSV4.1's route: a DIRECT GPU hot cache, CPU INT3 experts for its misses and row
images mirrored on two drives.
"""

from __future__ import annotations

import json

import msgspec

MODEL_PATH = "/mnt/nvme2/mimo-autoround-candidates/mimo-v26-pro-reap288-w3-rtn-experimental-v1"
# The export's manifest; the INT3 loader refuses an export whose manifest hashes to anything else.
MANIFEST_SHA256 = "7b1445ed9cd90d94cfc98e3cde385c618d4a133dc8adcd0cf031f890aa6b5c65"
PYTHON = "/data/models/slang/.venv-upstream/bin/python"
GPU_LOCK = "/data/models/slang/nvfp4-work/cc-gpu.lock"
# On the box's root volume /tmp is nearly full.
TMPDIR = "/mnt/nvme1/pytest_scratch"
PORT = 30218

# Socket 0's cooler has failed, so the server and its expert team run on socket 1 only. 52-55 and 108-111 stay free
# for NVMe interrupts, and the export is read from NVMe on every expert load.
SERVER_CORES = "28-51,84-107"
INT3_CORES = "28-51"
INT3_THREADS = 24
# 240 of a layer's 288 experts resident: 16,560 slots, about 243 GiB. A replay of the run's routes gave 4,099 decode
# loads at 240 and 1,401 at 270 (ten slots per layer cost 9.5 GiB).
EXPERTS_PER_LAYER = 240
LOAD_THREADS = 16
VERIFY_THREADS = 16
# The slots do not fit one node's memory; all on node 1 would be ~4% faster per call if they did.
NUMA = ("numactl", "--interleave=0,1")
# The cgroup cap the runs used for the server unit.
MEMORY_MAX = "270G"
# The card less the 6 GiB runtime reserve other users' jobs keep (performance-v1/GPU_HOLD.json).
VRAM_LIMIT_MIB = 26463

CONTEXT_LENGTH = 4096
MEM_FRACTION_STATIC = 0.88
MAX_TOTAL_TOKENS = 8192
# EAGLE on the export's three MTP layers: three steps is the most it holds, and it accepts 3.56 of 4 tokens a step.
SPEC_STEPS = 3


# ---- The engine arm --------------------------------------------------------------------------------------------
# Its settings are benchmarks/dsv41_baseline/arm_env.py's format-generic ones (base_env, dspark_env's verify keys);
# the DSV4-only ones stay out: DSpark, Engram, layer-major prefill, RAM prefetch and its margin floors, mirror caps,
# the EXL3 two-stage CPU spans and the EXL3 kernel's own pin switch.
ROW_IMAGE_ROOTS = "/mnt/nvme0/mimo_int3:/mnt/nvme2/mimo_int3"
# arm_env's node-0 layout (socket 0's cooler was fixed 2026-12-10): the server on 0-5 and siblings, the RAM-miss thread
# busy-polling 26, 16 CPU expert workers a node (ThreadingConfig derives their cores).
ENGINE_SERVER_CORES = "0-5,56-61"
ENGINE_SPIN_CORE = 26
ENGINE_CPU_EXPERTS_THREADS = 16
CUDA_HOME = "/usr/local/cuda-13.2"
# The CPU INT3 kernel is compiled into the expert-stream host module, which builds with GCC 15 only.
GCC15_CXX = "/opt/rh/gcc-toolset-15/root/usr/bin/g++"

# An expert in the kernels' planes (w13 and w2 low2 + high1 bits, FP16 scale per 128 weights); 288 a layer, top-8.
INT3_ROW_BYTES = 14_745_600
MOE_LAYERS = 69
EXPERTS_PER_MOE_LAYER = 288
# DIRECT holds 2 x victim lanes of slots a layer: DSV4.1's 8 passes the gate (below the 32 routes) but needs 15,525 MiB,
# so the gate's minimum; the CPU takes the other lanes.
GRAPH_GATHER_VICTIM_LANES = 1

# VRAM, provisional until an engine launch completes graph capture. The KV pool is pinned (--max-total-tokens), so a
# hot slot a layer (970 MiB) comes out of the memory left for the capture. Run e2 (2026-12-11; 5 slots, o_proj of 3
# layers in 5 in host RAM) began capturing the verify graph with 0.75 GiB (768 MiB) free. Run e3 (2026-12-12; 8 slots,
# 4 in 5) began with 809 MiB and ran out mid-capture asking 192 MiB with 181 free: a capture takes at least 820 MiB.
TOP_K = 8
VRAM_MARGIN_MIB = 512
E2_HOT_SLOTS_PER_LAYER = 5
E2_CAPTURE_FREE_MIB = 768
CAPTURE_MIN_MIB = 820
# 5 slots leave e2's 768 MiB, short of the capture and the margin; 4 leave 1,738 MiB before the eager staging below.
# Run e4 (2026-12-12; 4 slots, 3 in 5) began capturing with 1.84 GiB (1,884 MiB), took 1.02 GiB, left 0.82 GiB (840 MiB).
HOT_SLOTS_PER_LAYER = 4
HOT_GPU_MB = -(-HOT_SLOTS_PER_LAYER * MOE_LAYERS * INT3_ROW_BYTES // 2**20)
E4_HOT_SLOTS_PER_LAYER = 4
E4_AFTER_CAPTURE_FREE_MIB = 840
# INT3's eager staging, max_gather_rows rows, is allocated as the layers attach, before the KV pool is sized; e4 took it
# lazily at its first prefill and ran out of memory. The pool does not shrink for it (--max-total-tokens pins 8,192 full
# tokens, the request cap 4,742 SWA tokens, both below what memory allows), so it comes out of the free memory.
EAGER_STAGING_ROWS = 32
EAGER_STAGING_MIB = EAGER_STAGING_ROWS * INT3_ROW_BYTES // 2**20
# To make room the engine arm prefills in 2,048-token chunks (owner, 2026-12-12); prompts longer than a chunk take more.
# Its SWA pool is the request cap (one request, one chunk in flight), so each token of chunk dropped frees a token in
# the target's 60 SWA layers and in the three MTP drafts' one each (8 KV heads, K 192 + V 128 dims, BF16).
ENGINE_PREFILL_CHUNK = 2048
E4_PREFILL_CHUNK = CONTEXT_LENGTH
SWA_TOKEN_BYTES = (60 + 3) * 8 * (192 + 128) * 2
ENGINE_SWA_FREED_MIB = (E4_PREFILL_CHUNK - ENGINE_PREFILL_CHUNK) * SWA_TOKEN_BYTES // 2**20
# The hot cache is allocated before the KV pool is sized from what the fraction leaves. The separate launch had 8.62 GiB
# free after weights and its pool (8,192 full, 4,742 SWA tokens) took 1.25 GiB; the reserve (1 - fraction) x card must
# stay under ~1.2 GiB for the pool to keep its size. Run e2 kept it at this fraction.
ENGINE_MEM_FRACTION_STATIC = 0.97

# Pinned host RAM: 74 rows a layer on each node, 148 of a layer's 288 experts, 143,608 MiB (150.6 GB). The owner capped
# it near 150 GB (2026-12-12): pinning 183 GB slowed to ~1.5 GB/min once both nodes ran low, a ~15 min startup.
PINNED_ROWS_PER_NODE_PER_LAYER = 74
PINNED_NODE_MB = -(-PINNED_ROWS_PER_NODE_PER_LAYER * MOE_LAYERS * INT3_ROW_BYTES // 2**20)
PINNED_HOST_MB = 2 * PINNED_NODE_MB
PINNED_HOST_NUMA_MB = f"0:{PINNED_NODE_MB},1:{PINNED_NODE_MB}"



def base_env() -> dict[str, str]:
    """The server's environment beyond PYTHONPATH, which names the tree under test."""
    return {
        "HF_HUB_OFFLINE": "1",
        "TMPDIR": TMPDIR,
        "OMP_NUM_THREADS": "8",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "SGLANG_GPTQ_INT3_MANIFEST_SHA256": MANIFEST_SHA256,
        "SGLANG_GPTQ_INT3_EXPERTS_PER_LAYER": str(EXPERTS_PER_LAYER),
        "SGLANG_GPTQ_INT3_THREADS": str(INT3_THREADS),
        "SGLANG_GPTQ_INT3_CORES": INT3_CORES,
        "SGLANG_GPTQ_INT3_LOAD_THREADS": str(LOAD_THREADS),
        "SGLANG_GPTQ_INT3_VERIFY_THREADS": str(VERIFY_THREADS),
        # Fill the slots at startup with the experts the verification pass reads anyway.
        "SGLANG_ENABLE_GPTQ_INT3_PRELOAD": "1",
        # The input embedding table in host RAM; needs CUDA graphs off.
        "SGLANG_ENABLE_MIMO_HOST_INPUT_EMBEDDING": "1",
    }


def engine_env() -> dict[str, str]:
    """The engine arm's environment beyond PYTHONPATH: base_env's model-level settings, none of its SGLANG_GPTQ_INT3_*
    (which configure the separate path), and the expert-stream engine."""
    separate = base_env()
    shared = ("HF_HUB_OFFLINE", "TMPDIR", "OMP_NUM_THREADS", "PYTORCH_CUDA_ALLOC_CONF")
    return {
        **{name: separate[name] for name in shared},
        "SGLANG_ENABLE_MIMO_HOST_INPUT_EMBEDDING": "1",
        "CUDA_HOME": CUDA_HOME,
        "CXX": GCC15_CXX,
        "SGLANG_EXL3_CPU_CXX": GCC15_CXX,
        # The copy engine refuses to start without it (arm_env); its ~1 GiB is in run e2's measured free memory.
        "CUDA_MODULE_LOADING": "EAGER",
        "SGLANG_EXPERT_STREAM_ENABLE": "1",
        "SGLANG_EXPERT_STREAM_EXPERT_DIR": MODEL_PATH,
        "SGLANG_EXPERT_STREAM_EXPERT_MANIFEST_SHA256": MANIFEST_SHA256,
        "SGLANG_EXPERT_STREAM_ROW_SOURCE": "row_images",
        # A full copy per drive; no weights, so reads split equally.
        "SGLANG_EXPERT_STREAM_MIRROR": json.dumps({"dirs": ROW_IMAGE_ROOTS}),
        "SGLANG_EXPERT_STREAM_FILE_READER": "uring_direct",
        "SGLANG_EXPERT_STREAM_PINNED_HOST_MB": str(PINNED_HOST_MB),
        "SGLANG_EXPERT_STREAM_PINNED_HOST_NUMA_MB": PINNED_HOST_NUMA_MB,
        "SGLANG_EXPERT_STREAM_HOT_GPU_MB": str(HOT_GPU_MB),
        "SGLANG_EXPERT_STREAM_ENABLE_HOT_DYNAMIC": "1",
        "SGLANG_EXPERT_STREAM_HOT_UPDATE_PREFILL_TOKENS": "256",
        "SGLANG_EXPERT_STREAM_HOT_UPDATE_DECODE_FORWARDS": "1",
        "SGLANG_EXPERT_STREAM_HOT_MIN_RESIDENCE_FORWARDS": "8",
        "SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS": "0",
        "SGLANG_EXPERT_STREAM_ENABLE_ASYNC_RESIDENCY_SCORES": "0",
        "SGLANG_EXPERT_STREAM_HOT_LOG_INTERVAL": "64",
        # DIRECT residency: the graph gather writes misses into victim slots.
        "SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE": "1",
        "SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": "2",
        "SGLANG_EXPERT_STREAM_LEGACY_PREFETCH_MAX_CANDIDATES": "0",
        "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": "1",
        "SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN": "1",
        "SGLANG_EXPERT_STREAM_RAM_MISS_TIMEOUT_MS": "2000",
        "SGLANG_EXPERT_STREAM_COPY_MODE": "copy_engine",
        "SGLANG_EXPERT_STREAM_ENABLE_SM_SMALL_COPIES": "1",
        # Needs --expert-distribution-recorder-mode (ServerArgs(engine=True) passes per_pass).
        "SGLANG_EXPERT_STREAM_ENABLE_PREFILL_SHARE": "1",
        "SGLANG_EXPERT_STREAM_NUMA_CORES": f"0:ram={ENGINE_SPIN_CORE}",
        "SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS": "1",
        "SGLANG_EXPERT_STREAM_CPU_EXPERTS_THREADS": str(ENGINE_CPU_EXPERTS_THREADS),
        # The graphed EAGLE verify: a lane per route, the first GRAPH_GATHER_VICTIM_LANES VRAM victims, the rest CPU lanes.
        "SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES": str(GRAPH_GATHER_VICTIM_LANES),
        "SGLANG_RAGGED_VERIFY_MODE": "static",
        # Off for MiMo until it has a calibration of its own (F214, Profile).
        "SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH": "0",
    }


class ServerArgs(msgspec.Struct, frozen=True, kw_only=True):
    port: int = PORT
    host: str = "127.0.0.1"
    # Decode in the breakable CUDA graph at batch size 1, the CPU expert call and the host embedding gather as its
    # eager breaks; prefill stays eager (--disable-cuda-graph still sets it, the decode flag wins for decode).
    breakable_graph: bool = False
    # The engine arm (engine_env): always the breakable decode graph, whose copy wait runs the CPU experts, with
    # per-pass route recording for the dynamic hot cache and ENGINE_MEM_FRACTION_STATIC.
    engine: bool = False

    def argv(self, *, python: str = PYTHON) -> list[str]:
        """`sglang.launch_server` with the measured flags."""
        return [
            python,
            "-m",
            "sglang.launch_server",
            "--model-path",
            MODEL_PATH,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--tp",
            "1",
            "--trust-remote-code",
            "--language-model-only",
            "--watchdog-timeout",
            "3600",
            "--disable-cuda-graph",
            # The engine arm runs the warm-up request, as DSV4.1's arms do: its end arms the copy engine.
            *([] if self.engine else ["--skip-server-warmup"]),
            "--disable-overlap-schedule",
            "--disable-radix-cache",
            "--sleep-on-idle",
            # The grouped offloader: o_proj of three layers in every five in host RAM, its copy overlapping the CPU
            # experts' call. Any nonzero --cpu-offload-gb selects the whole-layer offloader instead
            # (utils/offloader.py), which ignores the group flags.
            "--cpu-offload-gb",
            "0",
            "--offload-group-size",
            "5",
            "--offload-num-in-group",
            "3",
            "--offload-prefetch-step",
            "2",
            "--mem-fraction-static",
            str(ENGINE_MEM_FRACTION_STATIC if self.engine else MEM_FRACTION_STATIC),
            "--context-length",
            str(CONTEXT_LENGTH),
            "--max-running-requests",
            "1",
            "--chunked-prefill-size",
            str(ENGINE_PREFILL_CHUNK if self.engine else CONTEXT_LENGTH),
            "--max-prefill-tokens",
            str(ENGINE_PREFILL_CHUNK if self.engine else CONTEXT_LENGTH),
            "--max-total-tokens",
            str(MAX_TOTAL_TOKENS),
            "--speculative-algorithm",
            "EAGLE",
            "--enable-multi-layer-eagle",
            "--speculative-num-steps",
            str(SPEC_STEPS),
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            str(SPEC_STEPS + 1),
            *(
                [
                    "--cuda-graph-backend-decode",
                    "breakable",
                    "--cuda-graph-bs-decode",
                    "1",
                    "--cuda-graph-max-bs-decode",
                    "1",
                ]
                if self.breakable_graph or self.engine
                else []
            ),
            *(["--expert-distribution-recorder-mode", "per_pass"] if self.engine else []),
            # The checkpoint's ~42 GB of page cache (run e7) would otherwise stand where the 143,608 MiB pinned tier
            # faults in next, which then waits on direct reclaim and compaction. fadvise only reads the files.
            *(["--weight-loader-drop-cache-after-load"] if self.engine else []),
        ]

    def command(self, *, python: str = PYTHON) -> list[str]:
        """argv under the GPU lock, the memory policy and the server's cores."""
        if self.engine:
            # No interleave: the pinned tier binds each node's share itself (PINNED_HOST_NUMA_MB), as arm_env's arms do.
            return ["flock", GPU_LOCK, "taskset", "-c", ENGINE_SERVER_CORES, *self.argv(python=python)]
        return ["flock", GPU_LOCK, *NUMA, "taskset", "-c", SERVER_CORES, *self.argv(python=python)]


if __name__ == "__main__":
    import shlex
    import sys

    # `recipe.py engine` prints the engine arm's launch; no argument, the separate arm's.
    engine = sys.argv[1:] == ["engine"]
    env = engine_env() if engine else base_env()
    print(" ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()), shlex.join(ServerArgs(engine=engine).command()))
