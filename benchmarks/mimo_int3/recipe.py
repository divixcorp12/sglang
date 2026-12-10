"""The MiMo-V2.6-Pro REAP288 W3 decode recipe: routed experts in GPTQ INT3 on the CPU, everything else on the GPU.

This is the launch of server run s1eaglebandtask at 3f95b2627d (2026-12-03): mean decode 237.8 ms/token over ten
32-token prompts, first prompt 17.9 s, peak VRAM 24,900 MiB. Until now it lived only in two scratch scripts on divix01
(`/mnt/nvme4/mimo-reap/int3-perf-v1/serve_decode.sh` and `run_config.sh`); every later MiMo measurement starts here.
The handoff `docs/superpowers/handoffs/2026-12-09-mimo-dsv41-perf-port-and-toggle-names.md` says what DSV4.1 work
can carry over and what each step needs.

The INT3 experts do not go through the expert-stream engine (`SGLANG_EXPERT_STREAM_*`): they have their own per-layer
cache and loader (`layers/moe/cpu_experts/gptq_int3_moe.py`), configured by the `SGLANG_GPTQ_INT3_*` names below.
"""

from __future__ import annotations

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


class ServerArgs(msgspec.Struct, frozen=True, kw_only=True):
    port: int = PORT
    host: str = "127.0.0.1"
    # Decode in the breakable CUDA graph at batch size 1, the CPU expert call and the host embedding gather as its
    # eager breaks; prefill stays eager (--disable-cuda-graph still sets it, the decode flag wins for decode).
    breakable_graph: bool = False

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
            "--skip-server-warmup",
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
            str(MEM_FRACTION_STATIC),
            "--context-length",
            str(CONTEXT_LENGTH),
            "--max-running-requests",
            "1",
            "--chunked-prefill-size",
            str(CONTEXT_LENGTH),
            "--max-prefill-tokens",
            str(CONTEXT_LENGTH),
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
                if self.breakable_graph
                else []
            ),
        ]

    def command(self, *, python: str = PYTHON) -> list[str]:
        """argv under the GPU lock, the memory policy and the server's cores."""
        return ["flock", GPU_LOCK, *NUMA, "taskset", "-c", SERVER_CORES, *self.argv(python=python)]


if __name__ == "__main__":
    import shlex

    print(" ".join(f"{k}={shlex.quote(v)}" for k, v in base_env().items()), shlex.join(ServerArgs().command()))
