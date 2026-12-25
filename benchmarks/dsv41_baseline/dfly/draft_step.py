"""Time one DFLY draft block offline: the eager torch experts against the packed kernel and its CUDA graph.

The drafter is the released checkpoint and the embedding and EXL3 LM head are the target's own; no server or target
backbone runs. Hidden states, bonus tokens and context latents are random and differ at every step, so the experts
do too, and one step reads several times the L2. Each batch size runs under two routings: "router", the experts the
drafter picks for those inputs, and "spread", where each step renumbers the router's experts at random: tokens share
experts as the router has them do, and the run reads the whole bank. Every arm drafts the same steps, interleaved.
Times the draft block only: the context gather, the verify and the accept are not in it.

Needs the GPU to itself; the command is in report.md, "Draft step, offline".
"""

import argparse
import importlib.util
import itertools
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import msgspec
import torch

REPO = Path(__file__).resolve().parents[3]
STEP_TEST = REPO / "test/manual/dsv41/test_dfly_step_gpu.py"
ARMS = ("eager", "kernel", "graph")
ROUTINGS = ("router", "spread")
TEMPERATURE = 0.6
# More than this in use before the drafter loads means another job shares the card.
MAX_USED_MIB = 2048


def load_step_test():
    """The GPU step test, for how it builds the drafter and the shared modules."""
    spec = importlib.util.spec_from_file_location("dfly_step_test", STEP_TEST)
    assert spec is not None and spec.loader is not None, f"cannot import {STEP_TEST}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nvidia_smi(fields: str) -> str:
    return subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def make_inputs(*, spec, bs: int, steps: int):
    from sglang.srt.speculative.dfly_components.dfly_graph import DFlyDraftInputs

    generator = torch.Generator(device="cuda").manual_seed(bs)
    num_keys = spec.window_size + spec.index_topk

    def randn(*shape):
        return torch.randn(shape, generator=generator, device="cuda").bfloat16()

    def randint(low, high):
        return torch.randint(low, high, (bs,), generator=generator, device="cuda")

    return [
        DFlyDraftInputs(
            bonus_tokens=randint(0, spec.vocab_size),
            target_hidden=randn(bs, spec.hidden_size),
            anchors=randint(1000, 100000),
            context_keys=randn(bs, spec.num_layers, num_keys, spec.head_dim),
            context_mask=torch.ones(bs, spec.num_layers, num_keys, dtype=torch.bool, device="cuda"),
            step_temperatures=torch.full((bs,), TEMPERATURE, device="cuda"),
        )
        for _ in range(steps)
    ]


class Step(msgspec.Struct, frozen=True):
    inputs: Any
    # Each layer's order of the gate's experts [num_experts].
    gate_orders: list


class Bench:
    def __init__(self, *, model, spec):
        from sglang.srt.speculative.dfly_components.dfly_proposer import DFlyBlockProposer

        self.model, self.spec = model, spec
        self.kernel_experts = [layer.ffn.routed_experts for layer in model.layers]
        self.eager_experts = [
            msgspec.structs.replace(experts, packed_kernel=False) for experts in self.kernel_experts
        ]
        self.gates = [
            (layer.ffn.gate.weight.detach().clone(), layer.ffn.gate.bias.detach().clone()) for layer in model.layers
        ]
        # Only its draft block and noise are used, so it drafts and samples as the served one does.
        self.proposer = DFlyBlockProposer(
            draft_model=model,
            state=None,  # pyright: ignore[reportArgumentType]
            gather_context=None,  # pyright: ignore[reportArgumentType]
            context_len=1 << 20,
            random_seed=0,
            device=torch.device("cuda"),
        )

    def make_steps(self, *, bs: int, count: int, routing: str) -> list:
        generator = torch.Generator(device="cuda").manual_seed(bs)

        def order(num_experts):
            if routing == "router":
                return torch.arange(num_experts, device="cuda")
            return torch.randperm(num_experts, generator=generator, device="cuda")

        return [
            Step(inputs, [order(len(bias)) for _, bias in self.gates])
            for inputs in make_inputs(spec=self.spec, bs=bs, steps=count)
        ]

    def stage(self, step: Step) -> None:
        """In place, so a captured graph routes with it too."""
        for layer, (weight, bias), order in zip(self.model.layers, self.gates, step.gate_orders):
            layer.ffn.gate.weight.copy_(weight[order])
            layer.ffn.gate.bias.copy_(bias[order])

    def use(self, experts) -> None:
        for layer, routed in zip(self.model.layers, experts):
            layer.ffn.routed_experts = routed

    def runner(self, arm: str):
        self.use(self.eager_experts if arm == "eager" else self.kernel_experts)
        return self.proposer._graphs.run if arm == "graph" else self.proposer._draft_block

    def capture(self, example) -> float:
        buffers = type(example)(
            **{name: tensor.clone() for name, tensor in msgspec.structs.asdict(example).items()}
        )
        self.use(self.kernel_experts)
        # The previous graph's memory and the cached blocks would otherwise count.
        self.proposer._graphs.release()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.mem_get_info()[0]
        self.proposer._graphs.capture(buffers=buffers, batch_sizes=[len(example.anchors)])
        torch.cuda.synchronize()
        return (before - torch.cuda.mem_get_info()[0]) / (1 << 20)

    def routes(self, steps) -> list:
        """Each step's (x, expert_ids, weights) per layer."""
        recorded = []

        class Recorder:
            def __init__(self, experts):
                self.experts = experts

            def apply(self, x, expert_ids, weights):
                recorded[-1].append((x.clone(), expert_ids.clone(), weights.clone()))
                return self.experts.apply(x, expert_ids, weights)

        self.use([Recorder(experts) for experts in self.kernel_experts])
        for step in steps:
            recorded.append([])
            self.stage(step)
            self.proposer._draft_block(step.inputs)
        return recorded


def timed(fn) -> tuple[float, float]:
    """(until the host returned, until the GPU finished), in ms."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    launched = time.perf_counter()
    torch.cuda.synchronize()
    return (launched - start) * 1e3, (time.perf_counter() - start) * 1e3


def summary(values: list) -> dict:
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "p10": ordered[len(ordered) // 10],
        "p90": ordered[len(ordered) * 9 // 10],
    }


def compare(bench: Bench, steps) -> dict:
    """The replay must repeat the eager kernel bit for bit; the reference may differ by rounding."""
    max_error, same_tokens, num_tokens = 0.0, 0, 0
    for step in steps:
        bench.stage(step)
        drafts = {arm: [t.clone() for t in bench.runner(arm)(step.inputs)] for arm in ARMS}
        for replayed, eager in zip(drafts["graph"], drafts["kernel"]):
            assert torch.equal(replayed, eager), "the graph replay differs from the eager block"
        # The first slot's logits: later slots follow the tokens drawn before them.
        first, reference = (drafts[arm][1][:, 0].float() for arm in ("graph", "eager"))
        max_error = max(max_error, ((first - reference).abs().max() / reference.abs().max()).item())
        same_tokens += int((drafts["graph"][0] == drafts["eager"][0]).sum())
        num_tokens += drafts["graph"][0].numel()
    return {
        "graph_equals_kernel_bitwise": True,
        "first_slot_logits_max_relative_error_vs_eager": max_error,
        "tokens_equal_to_eager": f"{same_tokens}/{num_tokens}",
    }


def measure(bench: Bench, *, bs: int, num_steps: int, warmup: int, routing: str) -> dict:
    steps = bench.make_steps(bs=bs, count=num_steps + warmup, routing=routing)
    graph_mib = bench.capture(steps[0].inputs)
    routes = bench.routes(steps)
    parity = compare(bench, steps[:16])

    times = {arm: [] for arm in ARMS}
    for index, step in enumerate(steps):
        bench.stage(step)
        for arm in ARMS:
            run = bench.runner(arm)
            sample = timed(lambda: run(step.inputs))
            if index >= warmup:
                times[arm].append(sample)

    bench.use(bench.kernel_experts)

    def apply_experts(layers):
        for experts, route in zip(bench.kernel_experts, layers):
            experts.apply(*route)

    experts_ms = [timed(lambda: apply_experts(layers))[1] for layers in routes][warmup:]

    buffers = dict(bench.kernel_experts[0].buffers.named_buffers())
    expert_bytes = sum(buffer[0].numel() for buffer in buffers.values())
    distinct = [sum(len(ids.unique()) for _, ids, _ in layers) for layers in routes[warmup:]]
    used = {(layer, e) for layers in routes for layer, (_, ids, _) in enumerate(layers) for e in ids.unique().tolist()}
    # Distinct experts only, so a lower bound on the bytes read.
    gb_per_s = [n * expert_bytes / ms / 1e6 for n, ms in zip(distinct, experts_ms)]
    return {
        "bs": bs,
        "routing": routing,
        "steps": num_steps,
        "draft_block_ms": {arm: summary([total for _, total in times[arm]]) for arm in ARMS},
        "host_ms": {arm: summary([host for host, _ in times[arm]]) for arm in ARMS},
        "experts_only_ms": summary(experts_ms),
        "experts_only_gb_per_s": summary(gb_per_s),
        "distinct_experts_per_step": summary(distinct),
        "expert_mb": expert_bytes / 1e6,
        "experts_used_in_run": len(used),
        "experts_resident": bench.spec.num_layers * bench.spec.num_experts,
        "working_set_gib": len(used) * expert_bytes / (1 << 30),
        "graph_memory_mib": graph_mib,
        **parity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True, help="JSON result file; must not exist")
    args = parser.parse_args()
    assert not args.out.exists(), f"{args.out} exists"
    used_mib = int(nvidia_smi("memory.used").split()[0])
    assert used_mib <= MAX_USED_MIB, f"another job holds {used_mib} MiB of the card"

    helpers = load_step_test()
    recipe = helpers._recipe()
    os.environ.setdefault("SGLANG_EXL3_SRC", recipe.EXL3_SRC)
    os.environ.setdefault("SGLANG_EXL3_BUILD_DIR", recipe.EXL3_BUILD_DIR)
    os.environ.setdefault("CXX", recipe.EXL3_CPU_CXX)
    from sglang.srt.speculative.dfly_components.dfly_config import DFlySpec
    from sglang.srt.speculative.dfly_components.dfly_loader import load_dfly_draft
    from sglang.test.layer_ut_utils import init_single_process_dist

    init_single_process_dist()
    spec = DFlySpec.from_config(json.loads((helpers.CHECKPOINT / "config.json").read_text()))
    shared = helpers._load_shared_modules(Path(recipe.MODEL_PATH))
    model = load_dfly_draft(str(helpers.CHECKPOINT), spec, torch.device("cuda"))
    model.attach_shared_modules(*shared)

    bench = Bench(model=model, spec=spec)
    state = "clocks.sm,clocks.mem,temperature.gpu,power.draw"
    record = {**helpers._run_identity(), "gpu": nvidia_smi("name,driver_version,memory.used"), "results": []}
    with torch.no_grad():
        for bs, routing in itertools.product(args.batch_sizes, ROUTINGS):
            result = measure(bench, bs=bs, num_steps=args.steps, warmup=args.warmup, routing=routing)
            result["gpu_after"] = nvidia_smi(state)
            record["results"].append(result)
    args.out.write_text(json.dumps(record, indent=1))
    json.dump(record, sys.stdout, indent=1)
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
