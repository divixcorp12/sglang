"""The expert-caching server-args gate resolves and checks MiMo's hybrid GPTQ INT3 launches (CPU)."""

import json
import subprocess
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups import memory_hook
from sglang.srt.arg_groups.expert_stream_requirements import (
    NVFP4_EXPERT_STREAM_REQUIREMENTS,
    expert_stream_requirements_for,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.expert_engine.formats import gptq_int3_declared
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BREAKABLE_BS1 = CudaGraphConfig(
    decode=PhaseConfig(backend="breakable", bs=[1], max_bs=1),
    prefill=PhaseConfig(backend="disabled"),
)

# The engine route MiMo INT3 takes (DSV4.1's): graph gathers over the pinned tier, DIRECT residency, CPU experts.
ENGINE_ENV = {
    "SGLANG_EXPERT_STREAM_ENABLE": True,
    "SGLANG_EXPERT_STREAM_PINNED_HOST_MB": 4096,
    "SGLANG_EXPERT_STREAM_HOT_GPU_MB": 4096,
    "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": True,
    "SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE": True,
    "SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 2,
    "SGLANG_EXPERT_STREAM_COPY_MODE": "copy_engine",
    "SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN": True,
    "SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS": True,
    "SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS": False,
    "SGLANG_EXPERT_STREAM_LEGACY_PREFETCH_MAX_CANDIDATES": 0,
}
MULTI_STREAM = "SGLANG_OPT_USE_MULTI_STREAM_OVERLAP"


@pytest.fixture
def export_dir(tmp_path):
    """A MiMo INT3 export's config.json: fp8 quantization_config, routed experts declared outside it."""
    config = {
        "architectures": ["MiMoV2FlashForCausalLM"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "experimental_quantization": {"format": "mimo-hybrid-gptq-v1", "routed_experts": {"bits": 3}},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def _launch(export_dir, **changes):
    values = dict(
        model_path=export_dir,
        quantization=None,
        ple_offload_embedding=False,
        cpu_offload_gb=0,
        offload_group_size=0,
        ple_offload_backend=None,
        moe_runner_backend="auto",
        tp_size=1,
        ep_size=1,
        moe_a2a_backend="none",
        disable_overlap_schedule=False,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        max_running_requests=1,
        expert_distribution_recorder_mode="per_pass",
        enable_waterfill=False,
        enable_eplb=False,
        moe_offload_preset="off",
        cuda_graph_config=BREAKABLE_BS1,
    )
    values.update(changes)
    args = SimpleNamespace(**values)
    # Assert the resolved format first: a gate that silently fell back to NVFP4 proves nothing (divix01-run-protocol).
    assert expert_stream_requirements_for(args, args).label == "GPTQ_INT3"
    return args


def _gate(args, **env_changes):
    """The gate under ENGINE_ENV, a ``ValueError`` raised after the env is restored (override restores on a clean
    exit only)."""
    error = None
    with ExitStack() as stack:
        for name, value in {**ENGINE_ENV, **env_changes}.items():
            stack.enter_context(getattr(envs, name).override(value))
        stack.enter_context(patch.object(memory_hook, "resolving_view", lambda a: a))
        try:
            memory_hook.handle_offload_compatibility(args)
        except ValueError as caught:
            error = caught
    if error is not None:
        raise error


@pytest.fixture
def multi_stream_unset(monkeypatch):
    monkeypatch.setenv(MULTI_STREAM, "1")
    monkeypatch.delenv(MULTI_STREAM)


def test_the_export_selects_the_gptq_int3_requirements_on_every_gate_run(export_dir):
    args = SimpleNamespace(quantization=None, model_path=export_dir)
    first = expert_stream_requirements_for(args, args)
    # The second gate run sees the memoised model config, whose quantization is the export's fp8.
    args._model_config = SimpleNamespace(quantization="fp8")
    second = expert_stream_requirements_for(args, args)
    for requirements in (first, second):
        assert requirements is not NVFP4_EXPERT_STREAM_REQUIREMENTS
        assert requirements.label == "GPTQ_INT3"
        assert requirements.graph_gather_host_source == "pinned_tier"


def test_the_engine_launch_passes_and_turns_the_alt_stream_overlap_off(export_dir, multi_stream_unset):
    assert envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get() is True
    _gate(_launch(export_dir))
    assert envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get() is False


DISABLED = CudaGraphConfig(decode=PhaseConfig(backend="disabled"), prefill=PhaseConfig(backend="disabled"))


@pytest.mark.parametrize(
    "launch, env, match",
    [
        ({"cuda_graph_config": DISABLED}, {"SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": False}, "pass --cuda-graph-backend-decode breakable"),
        ({"speculative_algorithm": "EAGLE3"}, {}, "GPTQ_INT3 expert caching graphs the verify of DSpark or EAGLE only, not EAGLE3"),
        ({"cuda_graph_config": CudaGraphConfig(decode=PhaseConfig(backend="breakable", bs=[1, 2], max_bs=2), prefill=PhaseConfig(backend="disabled"))}, {}, "GPTQ_INT3 expert caching captures decode graphs at max batch size 1 only"),
        ({"cuda_graph_config": CudaGraphConfig(decode=PhaseConfig(backend="breakable", bs=[1], max_bs=1), prefill=PhaseConfig(backend="breakable"))}, {}, "GPTQ_INT3 expert caching runs prefill eagerly"),
        ({}, {"SGLANG_EXPERT_STREAM_PINNED_HOST_MB": 0}, "PINNED_HOST_MB"),
        ({}, {"SGLANG_EXPERT_STREAM_HOT_GPU_MB": 0}, "HOT_GPU_MB"),
        ({}, {"SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS": False, "SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 1}, r"GPTQ_INT3 graph gather \(the RAM-miss service\) needs DIRECT residency"),
        ({}, {"SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN": False}, "SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS needs SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN=1"),
        ({}, {"SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS": True}, "no effect on GPTQ_INT3 experts"),
        ({}, {"SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS": False, "SGLANG_EXPERT_STREAM_COPY_MODE": "dma"}, "SGLANG_EXPERT_STREAM_COPY_MODE=dma"),
    ],
    ids=["cpu-experts-eager", "eagle3-graphed-verify", "max-bs-2", "prefill-graph", "no-pinned", "no-hot", "not-direct", "cpu-prereq", "async-promotions", "dma"],
)
def test_an_unsupported_launch_is_refused(export_dir, launch, env, match):
    with pytest.raises(ValueError, match=match):
        _gate(_launch(export_dir, **launch), **env)


# benchmarks/mimo_int3/recipe.py's speculation: EAGLE verifying 4 tokens, MiMo's top-8, so 32 routes a layer.
EAGLE_MIMO = dict(speculative_algorithm="EAGLE", speculative_num_draft_tokens=4)


@pytest.mark.parametrize("victims, passes", [(1, True), (31, True), (32, False)])
def test_an_eagle_verify_with_cpu_experts_and_victim_lanes_is_admitted_below_its_routes(export_dir, victims, passes):
    """EAGLE re-runs a verify the narrowed gather flagged (expert_gather_reverify), so it takes the graphed verify and
    spill like DSpark; its routes are --speculative-num-draft-tokens x top-k, and V >= routes is refused at launch."""
    path = f"{export_dir}/config.json"
    with open(path) as stream:
        config = json.load(stream)
    config["num_experts_per_tok"] = 8
    with open(path, "w") as stream:
        json.dump(config, stream)
    env = {"SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES": victims}
    if passes:
        _gate(_launch(export_dir, **EAGLE_MIMO), **env)
    else:
        with pytest.raises(ValueError, match="below the 32 routes"):
            _gate(_launch(export_dir, **EAGLE_MIMO), **env)


def test_a_full_decode_graph_is_refused(export_dir):
    full = CudaGraphConfig(decode=PhaseConfig(backend="full", bs=[1], max_bs=1), prefill=PhaseConfig(backend="disabled"))
    with pytest.raises(ValueError, match="GPTQ_INT3 expert caching needs --cuda-graph-backend-decode breakable"):
        _gate(_launch(export_dir, cuda_graph_config=full), SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=False)


def test_an_explicit_alt_stream_overlap_is_refused(export_dir, monkeypatch):
    monkeypatch.setenv(MULTI_STREAM, "1")
    with pytest.raises(ValueError, match=MULTI_STREAM):
        _gate(_launch(export_dir))


def test_the_exl3_two_stage_span_weights_are_not_read(export_dir, tmp_path):
    """The span weights are EXL3's (DSV4-only); EXL3 refuses this malformed list, INT3 must not read it."""
    roots = [tmp_path / name for name in ("nvme0", "nvme2")]
    for root in roots:
        root.mkdir()
    mirror = json.dumps({"dirs": ":".join(str(root) for root in roots), "weights": "1:1"})
    two_stage = json.dumps({"enabled": True, "w13_weights": "1:x"})
    _gate(_launch(export_dir), SGLANG_EXPERT_STREAM_MIRROR=mirror, SGLANG_EXPERT_STREAM_CPU_TWO_STAGE=two_stage)


def test_the_predicate_module_imports_no_torch():
    """The gate reads the declaration during server-args processing; the predicate's own module must not need torch.

    Loaded by file path, so the import runs no package __init__ (sglang's own imports torch)."""
    script = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('declared', {gptq_int3_declared.__file__!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "assert module.declares_gptq_int3_experts({'experimental_quantization': {'format': 'mimo-hybrid-gptq-v1'}})\n"
        "assert not module.declares_gptq_int3_experts({'quantization_config': {'quant_method': 'fp8'}})\n"
        "print(sorted(name for name in sys.modules if name == 'torch' or name.startswith('sglang')))\n"
    )
    result = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_the_predicate_reads_a_model_config_and_a_config_json_alike():
    declared = {"format": "mimo-hybrid-gptq-v1"}
    assert gptq_int3_declared.declares_gptq_int3_experts(SimpleNamespace(experimental_quantization=declared))
    assert gptq_int3_declared.declares_gptq_int3_experts({"experimental_quantization": declared})
    for config in (SimpleNamespace(), {}, None, {"experimental_quantization": {"format": "other"}}):
        assert not gptq_int3_declared.declares_gptq_int3_experts(config)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
