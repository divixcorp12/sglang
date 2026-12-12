"""The expert-caching server-args gate accepts Window C's EXL3 launches (CPU)."""

import json
import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups import memory_hook, pipeline
from sglang.srt.arg_groups.expert_stream_requirements import (
    expert_stream_requirements_for,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.expert_engine.config import (
    CpuSplitConfig,
    CpuTwoStageConfig,
    MirrorConfig,
)
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BREAKABLE_BS1 = CudaGraphConfig(
    decode=PhaseConfig(backend="breakable", bs=[1], max_bs=1),
    prefill=PhaseConfig(backend="disabled"),
)

# Plan Task 17's env.sh, less the paths: the dynamic arm.
WINDOW_C_ENV = {
    "SGLANG_EXPERT_STREAM_ENABLE": True,
    "SGLANG_EXPERT_STREAM_ROW_SOURCE": "shards",
    "SGLANG_EXPERT_STREAM_FILE_READER": "uring_direct",
    "SGLANG_EXPERT_STREAM_PINNED_HOST_MB": 71680,
    "SGLANG_EXPERT_STREAM_HOT_GPU_MB": 16384,
    "SGLANG_EXPERT_STREAM_ENABLE_HOT_DYNAMIC": True,
    "SGLANG_EXPERT_STREAM_HOT_UPDATE_PREFILL_TOKENS": 256,
    "SGLANG_EXPERT_STREAM_HOT_UPDATE_DECODE_FORWARDS": 32,
    "SGLANG_EXPERT_STREAM_HOT_MIN_RESIDENCE_FORWARDS": 8,
    "SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS": False,
    "SGLANG_EXPERT_STREAM_HOT_LOG_INTERVAL": 64,
    "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": False,
    "SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE": False,
    "SGLANG_EXPERT_STREAM_LEGACY_PREFETCH_MAX_CANDIDATES": 0,
}


# The residency the RAM-miss service needs: the in-graph updater at insert-on-miss stage 2.
DIRECT = {"SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE": True, "SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 2}


MIRROR = "SGLANG_EXPERT_STREAM_MIRROR"
CPU_SPLIT = "SGLANG_EXPERT_STREAM_CPU_SPLIT"
CPU_TWO_STAGE = "SGLANG_EXPERT_STREAM_CPU_TWO_STAGE"


def _group(env, **members):
    """A group env, whose value is one JSON object of its members."""
    return {env: json.dumps(members)}


@pytest.fixture
def model_dir(tmp_path):
    config = {"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": {"quant_method": "exl3", "bits": 3.02}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def _launch(model_dir, **changes):
    """The server arguments of Window C's Engines (disable_cuda_graph=True resolves to both phases disabled)."""
    values = dict(
        model_path=model_dir,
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
        max_running_requests=4,
        expert_distribution_recorder_mode="per_pass",
        enable_waterfill=False,
        enable_eplb=False,
        moe_offload_preset="off",
        cuda_graph_config=CudaGraphConfig(
            decode=PhaseConfig(backend="disabled"),
            prefill=PhaseConfig(backend="disabled"),
        ),
    )
    values.update(changes)
    return SimpleNamespace(**values)


def _under_window_c_env(env_changes, run):
    """``run()`` under Window C's environment, a ``ValueError`` from it raised after the env is restored."""
    env = {**WINDOW_C_ENV, **env_changes}
    error = None
    with ExitStack() as stack:
        for name, value in env.items():
            stack.enter_context(getattr(envs, name).override(value))
        stack.enter_context(patch.object(memory_hook, "resolving_view", lambda a: a))
        try:
            run()
        except ValueError as caught:
            # EnvField.override restores the environment only on a clean exit, so
            # the error leaves the with-block as a value and is raised after it.
            error = caught
    if error is not None:
        raise error


def _gate(args, **env_changes):
    _under_window_c_env(env_changes, lambda: memory_hook.handle_offload_compatibility(args))


def test_the_exl3_method_selects_the_exl3_requirements(model_dir):
    args = _launch(model_dir)
    assert expert_stream_requirements_for(args, args).label == "EXL3"


def test_the_removed_doorbell_variable_does_not_gate_an_exl3_launch(model_dir, monkeypatch):
    # Assert the resolved format first: a gate that silently fell back to NVFP4 proves nothing (divix01-run-protocol).
    monkeypatch.setenv("SGLANG_MOE_EXPERT_DOORBELL", "1")
    args = _launch(model_dir)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    _gate(args)


def test_window_c_launches_pass(model_dir):
    _gate(_launch(model_dir))  # dynamic residency, per-pass recorder
    _gate(_launch(model_dir, expert_distribution_recorder_mode=None), SGLANG_EXPERT_STREAM_ENABLE_HOT_DYNAMIC=False)  # static seeded arm
    _gate(_launch(model_dir), SGLANG_EXPERT_STREAM_HOT_GPU_MB=0)  # pinned tier only


@pytest.mark.parametrize(
    "launch_changes, env_changes, match",
    [
        ({}, {"SGLANG_EXPERT_STREAM_ENABLE": False}, "requires SGLANG_EXPERT_STREAM_ENABLE=1"),
        ({}, {"SGLANG_EXPERT_STREAM_PINNED_HOST_MB": 0, "SGLANG_EXPERT_STREAM_ENABLE_HOST_ARENA": True}, "SGLANG_EXPERT_STREAM_ENABLE_HOST_ARENA"),
        ({"expert_distribution_recorder_mode": None}, {}, "stat or per_pass"),
        ({"cuda_graph_config": CudaGraphConfig(decode=PhaseConfig(backend="full", bs=[1], max_bs=1), prefill=PhaseConfig(backend="disabled"))}, {}, "cannot run the Engram"),
        ({"cuda_graph_config": CudaGraphConfig(decode=PhaseConfig(backend="breakable", bs=[1, 2], max_bs=2), prefill=PhaseConfig(backend="disabled"))}, {}, "max batch size 1"),
        ({"cuda_graph_config": CudaGraphConfig(decode=PhaseConfig(backend="breakable", bs=[1], max_bs=1), prefill=PhaseConfig(backend="breakable"))}, {}, "runs prefill eagerly"),
        ({}, {"SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS": True}, "SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS"),
        ({"cuda_graph_config": CudaGraphConfig(decode=PhaseConfig(backend="breakable", bs=[1], max_bs=1), prefill=PhaseConfig(backend="disabled"))}, {"SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS": True}, "SGLANG_EXPERT_STREAM_ENABLE_HOT_ASYNC_PROMOTIONS"),
        ({"speculative_algorithm": "DSPARK", "cuda_graph_config": BREAKABLE_BS1}, {}, "DSpark"),
    ],
)
def test_unsupported_launches_are_refused(model_dir, launch_changes, env_changes, match):
    with pytest.raises(ValueError, match=match):
        _gate(_launch(model_dir, **launch_changes), **env_changes)


def test_dspark_with_a_decode_graph_names_the_remedy(model_dir):
    # The refusal message must name both the algorithm and the remedy so a launch
    # operator knows what to change, not just that something is wrong.
    with pytest.raises(ValueError) as exc_info:
        _gate(_launch(model_dir, speculative_algorithm="DSPARK", cuda_graph_config=BREAKABLE_BS1))
    message = str(exc_info.value)
    assert "DSpark" in message
    assert "--cuda-graph-backend-decode disabled" in message


def test_dspark_speculation_passes_with_decode_disabled(model_dir):
    # An eager DSpark verify needs none of the graphed verify's configuration (§33.8).
    _gate(_launch(model_dir, speculative_algorithm="DSPARK"))


# DSpark's verify in the breakable decode graph (DSV41_REFERENCE.md §33.8): DIRECT residency at W miss lanes.
GRAPHED_VERIFY = {"SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": True, **DIRECT, "SGLANG_EXPERT_STREAM_GRAPH_GATHER_MISS_LANES": 8}


def test_dspark_verify_in_the_breakable_decode_graph_passes(model_dir):
    _gate(_launch(model_dir, speculative_algorithm="DSPARK", cuda_graph_config=BREAKABLE_BS1), **GRAPHED_VERIFY)


def test_an_eagle_verify_in_the_breakable_decode_graph_passes(model_dir):
    """EAGLE re-runs a verify the narrowed gather flagged (expert_gather_reverify), so it is admitted by DSpark's rule."""
    _gate(_exl3_launch(model_dir, speculative_algorithm="EAGLE", cuda_graph_config=BREAKABLE_BS1), **GRAPHED_VERIFY)


@pytest.mark.parametrize(
    "launch_changes, env_changes, match",
    [
        ({"speculative_algorithm": "EAGLE3"}, GRAPHED_VERIFY, "graphs the verify of DSpark or EAGLE only, not EAGLE3"),
        ({}, {**GRAPHED_VERIFY, "SGLANG_EXPERT_STREAM_GRAPH_GATHER_MISS_LANES": 0}, "MISS_LANES=1-64"),
        ({}, {**GRAPHED_VERIFY, "SGLANG_EXPERT_STREAM_GRAPH_GATHER_MISS_LANES": 65}, "MISS_LANES=1-64"),
        ({}, {**GRAPHED_VERIFY, "SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 1}, "INSERT_ON_MISS_STAGE=2"),
        ({}, {**GRAPHED_VERIFY, "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": False}, "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=1"),
        ({}, {**GRAPHED_VERIFY, "SGLANG_RAGGED_VERIFY_MODE": "compact"}, "SGLANG_RAGGED_VERIFY_MODE=static"),
        ({}, {**GRAPHED_VERIFY, "SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS": True}, "SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS needs"),
    ],
)
def test_a_graphed_dspark_verify_needs_its_configuration(model_dir, launch_changes, env_changes, match):
    launch = dict(speculative_algorithm="DSPARK", cuda_graph_config=BREAKABLE_BS1) | launch_changes
    with pytest.raises(ValueError, match=match) as raised:
        _gate(_launch(model_dir, **launch), **env_changes)
    if match != "SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS needs":
        assert "--cuda-graph-backend-decode disabled" in str(raised.value)


def test_breakable_decode_at_batch_size_one_passes(model_dir):
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1))
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1, disable_overlap_schedule=True))


MULTI_STREAM = "SGLANG_OPT_USE_MULTI_STREAM_OVERLAP"


@pytest.fixture
def multi_stream_unset(monkeypatch):
    """The env unset for the test; monkeypatch restores whatever the gate sets."""
    monkeypatch.setenv(MULTI_STREAM, "1")
    monkeypatch.delenv(MULTI_STREAM)


def test_breakable_decode_turns_the_alt_stream_overlap_off(model_dir, multi_stream_unset):
    # Captured in a breakable decode graph, DSV4's alt-stream overlap still yields wrong
    # output after the stats-stream re-fork (graph_parity on the truncated model: the
    # layer-0 MoE input differs at the first decode step); with it off, graph and eager
    # agree bit for bit.
    assert envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get() is True
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1))
    assert envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get() is False


def test_eager_launches_leave_the_alt_stream_overlap_alone(model_dir, multi_stream_unset):
    _gate(_launch(model_dir))
    assert not envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.is_set()


def test_an_explicit_alt_stream_overlap_with_breakable_decode_is_refused(model_dir, monkeypatch):
    monkeypatch.setenv(MULTI_STREAM, "1")
    with pytest.raises(ValueError, match=MULTI_STREAM):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1))
    monkeypatch.setenv(MULTI_STREAM, "0")
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1))


def test_graph_gather_over_the_pinned_tier_needs_breakable_decode(model_dir):
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True, **DIRECT)
    with pytest.raises(ValueError, match="GRAPH_GATHER"):
        _gate(_launch(model_dir), SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True)
    with pytest.raises(ValueError, match="PINNED_HOST_MB"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True, SGLANG_EXPERT_STREAM_PINNED_HOST_MB=0)
    with pytest.raises(ValueError, match="HOT_GPU_MB"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True, SGLANG_EXPERT_STREAM_HOT_GPU_MB=0)


def test_only_exl3_direct_graph_gather_admits_gpu_residency_update(model_dir):
    direct = dict(
        SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE=True,
        SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE=2,
        SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True,
    )
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **direct)
    with pytest.raises(ValueError, match="GPU_RESIDENCY_UPDATE"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **{**direct, "SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 1})
    with pytest.raises(ValueError, match="GPU_RESIDENCY_UPDATE"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **{**direct, "SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": False})
    with pytest.raises(ValueError, match="GRAPH_GATHER"):
        _gate(_launch(model_dir), **direct)


@pytest.mark.parametrize(
    "off",
    [
        {"SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE": False},
        {"SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 1},
        {"SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 0},
    ],
    ids=["no_updater", "stage_1", "stage_0"],
)
def test_graph_gather_needs_direct_residency(model_dir, off):
    """The RAM-miss service reads the VRAM-hot set from the DIRECT updater's records: no other residency mode feeds it.
    Mutation: the gate admits a graph-gather launch whose residency is not DIRECT."""
    direct = dict(
        SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE=True,
        SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE=2,
        SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True,
    )
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **direct)
    with pytest.raises(ValueError, match="needs DIRECT residency.*GPU_RESIDENCY_UPDATE=1.*INSERT_ON_MISS_STAGE=2"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **{**direct, **off})


def test_the_pre_parse_offload_pass_leaves_graph_checks_to_the_second_pass(model_dir):
    # run_resolution_pipeline runs handle_offload_compatibility twice; the first pass
    # comes before parse_cuda_graph_config, while cuda_graph_config is still the raw
    # CLI value (None for flag-only launches). That pass must not read it as eager
    # decode and refuse graph gather (the Task 16 option C Engine launch failed this way).
    raw = None
    _gate(_launch(model_dir, cuda_graph_config=raw), SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True)


class _PipelineStopped(Exception):
    pass


def _resolution_pipeline_hooks(args, hook_for=None):
    """Run ``run_resolution_pipeline`` on ``args`` with every step replaced, and return the step names in order.

    ``hook_for(name)`` supplies a stand-in for a step (called with ``args``); every
    other step is a no-op. The run stops at the first ``handle_offload_compatibility`` that follows
    ``handle_cuda_graph_config``, so it never reaches the direct calls that need a real ServerArgs.
    """
    names = []

    def record(hook, server_args):
        name = hook.__name__
        names.append(name)
        if hook_for is not None and hook_for(name) is not None:
            hook_for(name)(server_args)
        if name == "handle_offload_compatibility" and "handle_cuda_graph_config" in names:
            raise _PipelineStopped

    with patch.object(pipeline, "run_hook", record):
        try:
            pipeline.run_resolution_pipeline(args)
        except _PipelineStopped:
            pass
    return names


def test_the_resolution_pipeline_checks_offload_after_the_cuda_graph_config_is_parsed(model_dir):
    # The gate's graph checks run only once cuda_graph_config is parsed (they are skipped on
    # the raw CLI value), so they depend on the offload pass that follows handle_cuda_graph_config.
    # If a merge moved that pass before it, or dropped it, every EXL3 graph rule would go unchecked.
    names = _resolution_pipeline_hooks(_launch(model_dir))
    offload = [i for i, name in enumerate(names) if name == "handle_offload_compatibility"]
    assert names.count("handle_cuda_graph_config") == 1
    assert len(offload) == 2, names
    parsed_at = names.index("handle_cuda_graph_config")
    assert offload[0] < parsed_at < offload[1]


def test_a_flag_only_full_decode_graph_launch_passes_pass_one_and_is_refused_after_parsing(model_dir):
    # Flag-only launch: cuda_graph_config is None until handle_cuda_graph_config parses it. The
    # first offload pass must accept it; the second, on the parsed decode `full` config, must refuse it.
    parsed = CudaGraphConfig(
        decode=PhaseConfig(backend="full", bs=[1], max_bs=1),
        prefill=PhaseConfig(backend="disabled"),
    )
    args = _launch(model_dir, cuda_graph_config=None)
    seen = []

    def parse(server_args):
        seen.append("parsed")
        server_args.cuda_graph_config = parsed

    def offload(server_args):
        memory_hook.handle_offload_compatibility(server_args)
        seen.append("offload passed")

    hooks = {"handle_cuda_graph_config": parse, "handle_offload_compatibility": offload}
    with pytest.raises(ValueError, match="cannot run the Engram"):
        _under_window_c_env(
            {"SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": True},
            lambda: _resolution_pipeline_hooks(args, hooks.get),
        )
    assert seen == ["offload passed", "parsed"]  # pass 1 accepted; pass 2 raised inside its own call
    # The parsed config alone is what refuses it: the same launch with the config already parsed.
    with pytest.raises(ValueError, match="cannot run the Engram"):
        _gate(_launch(model_dir, cuda_graph_config=parsed), SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True)


def test_graph_gather_keeps_the_alt_stream_overlap_off(model_dir, multi_stream_unset):
    # The fused MoE's temp buffers are shared by every layer: sound only on one stream.
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True, **DIRECT)
    assert envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get() is False


def test_the_exl3_requirements_read_graph_gathers_from_the_pinned_tier(model_dir):
    args = _launch(model_dir)
    assert expert_stream_requirements_for(args, args).graph_gather_host_source == "pinned_tier"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))


CPU_EXPERTS_ENV = dict(
    SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True,
    SGLANG_EXPERT_STREAM_COPY_MODE="copy_engine",
    SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE=True,
    SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE=2,
    SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN=True,
    SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=True,
)


@pytest.mark.parametrize("missing", [name for name in CPU_EXPERTS_ENV if name != "SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS"])
def test_cpu_experts_name_every_missing_prerequisite(model_dir, missing):
    """Each is load-bearing: without it the CPU lanes are never completed (the copy engine), not the lowest-scored
    misses (DIRECT residency's keys, which only the fused plan sorts by), or run on no cores; the refusal names the one
    that is off."""
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **CPU_EXPERTS_ENV)
    off = {"SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 1, "SGLANG_EXPERT_STREAM_COPY_MODE": "sm_copy"}.get(missing, False)
    with pytest.raises(ValueError, match=f"SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS needs {missing}"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **{**CPU_EXPERTS_ENV, missing: off})


@pytest.mark.parametrize("update", [True, False])
def test_cpu_experts_without_direct_residency_are_refused(model_dir, update):
    """Stage 1 is not DIRECT.

    With the residency update on, the update's own EXL3 rule would say to turn it off.
    The CPU-experts rule runs first and names what to set instead: the update on, at stage 2.
    """
    env = {**CPU_EXPERTS_ENV, "SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE": update, "SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE": 1}
    wanted = ("" if update else "SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE=1, ") + "SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE=2"
    with pytest.raises(ValueError, match=f"SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS needs {wanted}$") as refused:
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **env)
    assert "set it to 0" not in str(refused.value)


FULL_BS1 = CudaGraphConfig(
    decode=PhaseConfig(backend="full", bs=[1], max_bs=1),
    prefill=PhaseConfig(backend="disabled"),
)


# With decode graphs disabled, the generic rule "graph gather requires decode CUDA graphs" refuses first;
# graph gather off is how a disabled launch reaches the EXL3 rules.
_EAGER_DECODE = {"SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": False}


@pytest.mark.parametrize(
    "changes, env",
    [
        ({}, _EAGER_DECODE),  # both phases disabled
        ({"cuda_graph_config": FULL_BS1}, {}),
        ({"speculative_algorithm": "DSPARK"}, _EAGER_DECODE),
    ],
    ids=["disabled", "full", "spec-disabled"],
)
def test_cpu_experts_need_the_breakable_decode_graph(model_dir, changes, env):
    """Refused before the speculative and backend rules; the refusal never suggests disabled decode graphs."""
    args = _launch(model_dir, **changes)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    with pytest.raises(ValueError, match="pass --cuda-graph-backend-decode breakable") as refused:
        _gate(args, **{**CPU_EXPERTS_ENV, **env})
    assert "disabled" not in str(refused.value)


def test_cpu_misses_need_cpu_experts(model_dir):
    """SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS_MISSES only widens which lanes the CPU may take; without CPU experts no CPU thread
    exists to compute them, and the device would type misses CPU that nothing completes. With CPU experts it passes."""
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS_MISSES=True)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS_MISSES needs SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=1"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS_MISSES=True)


def test_the_split_miss_cut_needs_cpu_experts(model_dir):
    """The split's miss_cut trims the CPU's split; without CPU experts there is no split to trim, so a set
    cut is a launch typo. With CPU experts it passes, and a zero cut passes either way."""
    launch = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    _gate(launch, **CPU_EXPERTS_ENV, **_group(CPU_SPLIT, miss_cut=1, miss_cut_max=3))
    _gate(launch, **_group(CPU_SPLIT, miss_cut=0))
    with pytest.raises(ValueError, match="miss_cut needs SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=1"):
        _gate(launch, **_group(CPU_SPLIT, miss_cut=1))


@pytest.mark.parametrize("name", ["miss_cut", "miss_cut_max"])
def test_a_negative_split_miss_cut_option_is_refused(model_dir, name):
    with pytest.raises(ValueError, match=f"{name} must be >= 0, got -1"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **CPU_EXPERTS_ENV, **_group(CPU_SPLIT, **{name: -1}))


def test_the_split_miss_cut_is_on_by_default():
    assert CpuSplitConfig().miss_cut == 1
    assert CpuSplitConfig().miss_cut_max == 3


def test_the_default_split_miss_cut_does_not_refuse_a_launch_without_cpu_experts(model_dir):
    """Only an explicitly set cut is a launch typo without CPU experts; the default applies only where there is a split."""
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1))


def test_the_cpu_two_stage_needs_cpu_experts(model_dir):
    """The two-stage option splits a CPU miss's read and forward in two; without CPU experts there is no CPU
    miss to split, so a set flag is a launch typo. With CPU experts it passes, and off passes either way."""
    launch = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    _gate(launch, **CPU_EXPERTS_ENV, **_group(CPU_TWO_STAGE, enabled=True))
    _gate(launch, **_group(CPU_TWO_STAGE, enabled=False))
    with pytest.raises(ValueError, match="two_stage needs SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=1"):
        _gate(launch, **_group(CPU_TWO_STAGE, enabled=True))


def _three_roots(tmp_path):
    roots = [tmp_path / name for name in ("nvme0", "nvme4", "nvme2")]
    for root in roots:
        root.mkdir()
    return ":".join(str(root) for root in roots)


W13, W2 = "w13_weights", "w2_weights"  # keys of the SGLANG_EXPERT_STREAM_CPU_TWO_STAGE group


def test_the_span_weights_pass_with_the_two_stage_flag_and_a_matching_mirror(model_dir, tmp_path):
    launch = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    mirror = _group(MIRROR, dirs=_three_roots(tmp_path), weights="16:10:16")
    _gate(launch, **CPU_EXPERTS_ENV, **mirror, **_group(CPU_TWO_STAGE, enabled=True, **{W13: "6:10:6", W2: "1:0:1"}))
    _gate(launch, **CPU_EXPERTS_ENV, **mirror, **_group(CPU_TWO_STAGE, enabled=True, **{W13: "0:1:0"}))


@pytest.mark.parametrize("name", [W13, W2])
def test_a_span_weight_without_the_two_stage_flag_is_refused(model_dir, tmp_path, name):
    with pytest.raises(ValueError, match=f"{name} needs two_stage.enabled"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **CPU_EXPERTS_ENV, **_group(CPU_TWO_STAGE, **{name: "1:0:1"}))


@pytest.mark.parametrize(
    "value, why",
    [("1:1", "lists 2 weights but SGLANG_EXPERT_STREAM_MIRROR dirs lists 3 roots"), ("0:0:0", "every weight is zero"),
     ("1:x:1", "is not a number")],
    ids=["root_count", "all_zero", "malformed"],
)
@pytest.mark.parametrize("name", [W13, W2])
def test_a_bad_span_weight_list_is_refused(model_dir, tmp_path, name, value, why):
    mirror = _group(MIRROR, dirs=_three_roots(tmp_path), weights="16:10:16")
    with pytest.raises(ValueError, match=f"{name}=.*{why}|{name} {why}"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **CPU_EXPERTS_ENV, **mirror,
              **_group(CPU_TWO_STAGE, enabled=True, **{name: value}))


def test_a_span_weight_on_a_root_the_mirror_reads_nothing_from_is_refused(model_dir, tmp_path):
    """A root with mirror weight 0 has no extent to read a span from."""
    mirror = _group(MIRROR, dirs=_three_roots(tmp_path), weights="1:0:1")
    with pytest.raises(ValueError, match=f"{W2} gives root 1 a share, but SGLANG_EXPERT_STREAM_MIRROR weights gives it 0"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **CPU_EXPERTS_ENV, **mirror,
              **_group(CPU_TWO_STAGE, enabled=True, **{W2: "1:1:1"}))


def test_the_cpu_two_stage_is_off_by_default():
    assert CpuTwoStageConfig().enabled is False
    assert CpuTwoStageConfig().w13_weights == "" and CpuTwoStageConfig().w2_weights == ""


@pytest.mark.parametrize("value", ["ce", "sm"])
def test_either_hit_copy_passes_with_cpu_experts(model_dir, value):
    """CPU completion uses the copy thread and the gate whichever way the hits are copied."""
    _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_RAM_HIT_COPY=value)


def test_an_unknown_hit_copy_is_refused(model_dir):
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_HIT_COPY must be ce or sm"):
        _gate(_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), SGLANG_EXPERT_STREAM_RAM_HIT_COPY="dma")


def test_cpu_experts_refuse_the_prefetch_pull_join(model_dir):
    """The join moves a route to the pulled slot after planning: a CPU lane's route would match no plan slot and be
    computed on the GPU as well as on the CPU."""
    with pytest.raises(ValueError, match="pull_mode"):
        _gate(
            _launch(model_dir, cuda_graph_config=BREAKABLE_BS1),
            **{**CPU_EXPERTS_ENV, **_group("SGLANG_EXPERT_STREAM_SHADOW_PREFETCH", pull_mode="always")},
        )


DSPARK_CPU_ENV = dict(
    SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS=True,
    SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES="6-15",
    SGLANG_EXL3_CPU_ACT_RESIDUAL=True,
    SGLANG_EXL3_CPU_ACT_BLOCK=128,
)


@pytest.fixture
def cpu_pin_off(monkeypatch):
    monkeypatch.setenv("SGLANG_EXL3_MOE_CPU_PIN", "0")


def test_dspark_cpu_experts_pass_with_dspark_and_cores(model_dir, cpu_pin_off):
    _gate(_launch(model_dir, speculative_algorithm="DSPARK"), **DSPARK_CPU_ENV)


def test_dspark_cpu_experts_without_dspark_are_refused(model_dir):
    with pytest.raises(ValueError, match="--speculative-algorithm DSPARK"):
        _gate(_launch(model_dir), **DSPARK_CPU_ENV)


def test_dspark_cpu_experts_named_cores_need_two(model_dir):
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES"):
        _gate(
            _launch(model_dir, speculative_algorithm="DSPARK"),
            **{**DSPARK_CPU_ENV, "SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES": "18"},
        )


def test_dspark_cpu_experts_without_named_cores_pass(model_dir, cpu_pin_off):
    """Unset cores: ThreadingConfig derives the draft's cores at its start, so the launch does not ask for them."""
    _gate(
        _launch(model_dir, speculative_algorithm="DSPARK"),
        **{**DSPARK_CPU_ENV, "SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES": ""},
    )


def test_a_bad_resident_file_is_refused_at_launch(model_dir, tmp_path, cpu_pin_off):
    bad = tmp_path / "resident.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="resident.json"):
        _gate(
            _launch(model_dir, speculative_algorithm="DSPARK"),
            **{**DSPARK_CPU_ENV, "SGLANG_EXPERT_STREAM_DRAFT_RESIDENT_PATH": str(bad)},
        )


def test_dspark_cpu_experts_need_the_kernel_pin_off(model_dir, monkeypatch):
    monkeypatch.delenv("SGLANG_EXL3_MOE_CPU_PIN", raising=False)
    with pytest.raises(ValueError, match="SGLANG_EXL3_MOE_CPU_PIN=0"):
        _gate(_launch(model_dir, speculative_algorithm="DSPARK"), **DSPARK_CPU_ENV)


def test_dspark_cpu_experts_refuse_more_threads_than_cores(model_dir, cpu_pin_off):
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_THREADS"):
        _gate(
            _launch(model_dir, speculative_algorithm="DSPARK"),
            **{**DSPARK_CPU_ENV, "SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_THREADS": 13},
        )


def test_dspark_cpu_experts_refuse_the_nvme_interrupt_cores(model_dir, cpu_pin_off):
    """Cores 52-55,108-111 take the NVMe completion interrupts the RAM-miss reads wait on; a spinning draft worker there
    would stall them, so the launch refuses rather than the first draft call."""
    with pytest.raises(ValueError, match="52"):
        _gate(
            _launch(model_dir, speculative_algorithm="DSPARK"),
            **{**DSPARK_CPU_ENV, "SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES": "50-53"},
        )


NO_EXPERT_CACHE = dict(SGLANG_EXPERT_STREAM_HOT_GPU_MB=0, SGLANG_EXPERT_STREAM_PINNED_HOST_MB=0, SGLANG_EXPERT_STREAM_ENABLE_HOST_ARENA=False)


def test_dspark_cpu_experts_are_checked_without_an_expert_cache(model_dir, cpu_pin_off):
    """The draft's CPU experts need no hot or pinned cache, so a launch without one still meets their rules at launch,
    not at the first draft call."""
    args = _launch(model_dir, speculative_algorithm="DSPARK")
    _gate(args, **DSPARK_CPU_ENV, **NO_EXPERT_CACHE)
    with pytest.raises(ValueError, match="52"):
        _gate(args, **{**DSPARK_CPU_ENV, "SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES": "50-53"}, **NO_EXPERT_CACHE)


@pytest.mark.parametrize(
    "unset", [{"SGLANG_EXL3_CPU_ACT_RESIDUAL": False}, {"SGLANG_EXL3_CPU_ACT_BLOCK": 0}, {"SGLANG_EXL3_CPU_ACT_BLOCK": 64}]
)
def test_dspark_cpu_experts_need_the_optimized_cpu_kernel_build(model_dir, cpu_pin_off, unset):
    """Only the residual/128 EXL3 kernel (compiled into the host module) is built, and with the target's CPU experts
    refused under speculation the residual/128 options are what select it; without them the draft would fail at its
    first step, after the model loaded."""
    with pytest.raises(ValueError, match="SGLANG_EXL3_CPU_ACT_RESIDUAL=1"):
        _gate(_launch(model_dir, speculative_algorithm="DSPARK"), **{**DSPARK_CPU_ENV, **unset})


DSPARK_BREAKABLE = dict(speculative_algorithm="DSPARK", cuda_graph_config=BREAKABLE_BS1)
# The recipe's DSpark mode: a lane per route (MISS_LANES unset), 8 victim lanes.
SPILL = {"SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER": True, **DIRECT, "SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES": 8}


@pytest.mark.parametrize(
    "name, value",
    [("SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES", "12-15"), ("SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_THREADS", 4)],
)
def test_draft_cores_are_refused_when_the_draft_shares_the_cpu_team(model_dir, name, value):
    env = {
        **CPU_EXPERTS_ENV,
        **SPILL,
        "SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS": True,
        "SGLANG_EXL3_CPU_ACT_RESIDUAL": True,
        "SGLANG_EXL3_CPU_ACT_BLOCK": 128,
        name: value,
    }
    # The refusal is an EXL3 rule, so matching it also shows the gate resolved the EXL3 requirements, not the NVFP4
    # fallback a non-directory model_path gets.
    with pytest.raises(ValueError, match="shares the GPU node's CPU expert team"):
        _gate(_launch(model_dir, **DSPARK_BREAKABLE), **env)


def _exl3_launch(model_dir, **changes):
    # Assert the resolved format first: a gate that silently fell back to NVFP4 proves nothing (divix01-run-protocol).
    args = _launch(model_dir, **changes)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    return args


def test_cpu_experts_with_a_graphed_dspark_verify_pass(model_dir):
    # The envs share SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER and the DIRECT pair, so they merge rather than splat twice.
    _gate(_exl3_launch(model_dir, **DSPARK_BREAKABLE), **{**CPU_EXPERTS_ENV, **SPILL})


def test_cpu_experts_with_a_graphed_eagle_verify_pass(model_dir):
    launch = _exl3_launch(model_dir, speculative_algorithm="EAGLE", cuda_graph_config=BREAKABLE_BS1)
    _gate(launch, **{**CPU_EXPERTS_ENV, **SPILL})


def test_a_graphed_dspark_verify_with_cpu_experts_needs_victim_lanes(model_dir):
    """A narrowed MISS_LANES verify with CPU experts and no spill was never run on a GPU; the tested shape is a lane per
    route plus VICTIM_LANES."""
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES") as refused:
        _gate(_exl3_launch(model_dir, **DSPARK_BREAKABLE), **{**CPU_EXPERTS_ENV, **GRAPHED_VERIFY})
    assert "graphed speculative verify" in str(refused.value)


@pytest.mark.parametrize(
    "launch, env, match",
    [
        ({"speculative_algorithm": "EAGLE3"}, GRAPHED_VERIFY, "graphs the verify of DSpark or EAGLE only"),
        ({}, {**GRAPHED_VERIFY, "SGLANG_EXPERT_STREAM_GRAPH_GATHER_MISS_LANES": 0}, "MISS_LANES=1-64"),
        ({}, {**GRAPHED_VERIFY, "SGLANG_RAGGED_VERIFY_MODE": "compact"}, "SGLANG_RAGGED_VERIFY_MODE=static"),
    ],
)
def test_cpu_experts_under_speculation_need_the_graphed_dspark_verify(model_dir, launch, env, match):
    """The graphed verify's own rules, with a remedy for a CPU-experts launch: the verify must be graphed, so the
    eager-decode remedy is never offered."""
    with pytest.raises(ValueError, match=match) as refused:
        _gate(_exl3_launch(model_dir, **(DSPARK_BREAKABLE | launch)), **{**CPU_EXPERTS_ENV, **env})
    assert "--cuda-graph-backend-decode disabled" not in str(refused.value)
    assert "SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS" in str(refused.value)


@pytest.mark.parametrize(
    "env, match",
    [
        ({"SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS": False}, "needs SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=1"),
        ({"SGLANG_EXPERT_STREAM_GRAPH_GATHER_MISS_LANES": 36}, "unset SGLANG_EXPERT_STREAM_GRAPH_GATHER_MISS_LANES"),
    ],
)
def test_victim_lanes_need_cpu_experts_and_a_lane_per_route(model_dir, env, match):
    """Spill's victimless lanes are the CPU's, and its record has a lane per route, so a 6-token verify never
    outnumbers its lanes (Review Focus 5)."""
    with pytest.raises(ValueError, match=match):
        _gate(_exl3_launch(model_dir, **DSPARK_BREAKABLE), **{**CPU_EXPERTS_ENV, **SPILL, **env})


def test_victim_lanes_need_a_dspark_launch(model_dir):
    """Spill is the graphed DSpark verify's mode; on a non-speculative batch-size-1 launch V=4 would spill two of six
    routes, an untested mode."""
    with pytest.raises(ValueError, match="--speculative-algorithm DSPARK"):
        _gate(_exl3_launch(model_dir, cuda_graph_config=BREAKABLE_BS1), **{**CPU_EXPERTS_ENV, **SPILL})


@pytest.fixture
def top_k_6_model_dir(model_dir):
    path = os.path.join(model_dir, "config.json")
    with open(path) as stream:
        config = json.load(stream)
    config["num_experts_per_tok"] = 6
    with open(path, "w") as stream:
        json.dump(config, stream)
    return model_dir


@pytest.mark.parametrize("victims, passes", [(35, True), (36, False), (64, False)])
def test_victim_lanes_stay_below_the_verify_routes(top_k_6_model_dir, victims, passes):
    """Block size 5 verifies 6 tokens x top-k 6 = 36 routes; _init_insert_direct refuses V >= 36 after the load, so the
    gate refuses it first."""
    launch = _exl3_launch(top_k_6_model_dir, speculative_dspark_block_size=5, **DSPARK_BREAKABLE)
    env = {**CPU_EXPERTS_ENV, **SPILL, "SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES": victims}
    if passes:
        _gate(launch, **env)
    else:
        with pytest.raises(ValueError, match="below the 36 routes"):
            _gate(launch, **env)


def test_victim_lanes_are_unbounded_when_the_top_k_is_unknown(model_dir):
    """A config.json without num_experts_per_tok gives the gate no top-k; it bounds nothing rather than guess."""
    launch = _exl3_launch(model_dir, speculative_dspark_block_size=5, **DSPARK_BREAKABLE)
    _gate(launch, **{**CPU_EXPERTS_ENV, **SPILL, "SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES": 64})


def test_the_recipe_budget_a_passes_with_both_cpu_expert_clients(top_k_6_model_dir, cpu_pin_off):
    """benchmarks/dsv41_baseline/arm_env.py dspark_env(): block size 5 (6 tokens x top-k 6 = 36 lanes), 8 victim lanes,
    the target's and the draft's CPU experts together on the optimized build."""
    launch = _exl3_launch(top_k_6_model_dir, speculative_dspark_block_size=5, **DSPARK_BREAKABLE)
    _gate(
        launch,
        **{
            **CPU_EXPERTS_ENV,
            **SPILL,
            "SGLANG_RAGGED_VERIFY_MODE": "static",
            "SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS": True,
            "SGLANG_EXPERT_STREAM_DRAFT_CPU_EXPERTS_CORES": "",
            "SGLANG_EXL3_CPU_ACT_RESIDUAL": True,
            "SGLANG_EXL3_CPU_ACT_BLOCK": 128,
        },
    )


def test_ram_prefetch_options_default_off_at_the_replays_budget():
    """Off until a served A/B is accepted; one candidate per token, one row per layer (DSV41_REFERENCE.md 33.13)."""
    assert envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH.get() is False
    assert envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_PER_TOKEN.get() == 1
    assert envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_PER_LAYER.get() == 1
    assert envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_SPEC_SHARE.get() == 2


def test_ram_prefetch_needs_cpu_experts(model_dir):
    """Only a record with a CPU lane stages the input the scorer reads, and only a forced CPU miss uses the pool."""
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH needs SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=1"):
        _gate(args, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True)


@pytest.mark.parametrize(
    "name, value",
    [
        ("SGLANG_EXPERT_STREAM_RAM_PREFETCH_PER_TOKEN", 0),
        ("SGLANG_EXPERT_STREAM_RAM_PREFETCH_PER_TOKEN", 13),
        ("SGLANG_EXPERT_STREAM_RAM_PREFETCH_PER_LAYER", 0),
        ("SGLANG_EXPERT_STREAM_RAM_PREFETCH_PER_LAYER", 9),
        ("SGLANG_EXPERT_STREAM_RAM_PREFETCH_SPEC_SHARE", 0),
        ("SGLANG_EXPERT_STREAM_RAM_PREFETCH_SPEC_SHARE", 5),
    ],
)
def test_ram_prefetch_options_outside_the_hosts_bounds_are_refused(model_dir, name, value):
    """Refused at launch, not at the service's start, where the host would refuse the same bound."""
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    with pytest.raises(ValueError, match=f"{name} must be in"):
        _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, **{name: value})


def test_the_ram_prefetch_scorer_defaults_to_the_gpu():
    """The prefetch's best measured arm (DSV41_REFERENCE.md 33.14-33.18); the prefetch itself stays off."""
    assert envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER.get() == "gpu"
    assert envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH.get() is False


def test_the_prefetch_off_with_nothing_set_passes_with_or_without_the_copy_engine(model_dir):
    """The GPU scorer default must not refuse a launch that does not prefetch."""
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    assert not envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER.is_set()
    assert not envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS.is_set()
    _gate(args, **CPU_EXPERTS_ENV)
    _gate(args, SGLANG_EXPERT_STREAM_COPY_MODE="copy_engine")
    _gate(args, SGLANG_EXPERT_STREAM_COPY_MODE="sm_copy")


def test_the_default_gpu_scorer_without_the_copy_engine_is_refused_as_the_cpu_scorer_would_be(model_dir):
    """Refused rather than switched to the CPU scorer: the CPU experts the prefetch needs refuse a launch without the
    copy engine whatever the scorer, so the message names the copy engine, not the CPU scorer."""
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    no_copy_engine = {**CPU_EXPERTS_ENV, "SGLANG_EXPERT_STREAM_COPY_MODE": "sm_copy"}
    with pytest.raises(ValueError, match="runs after the copy-engine post.*gpu is the default scorer"):
        _gate(args, **no_copy_engine, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_COPY_MODE=copy_engine"):
        _gate(args, **no_copy_engine, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="cpu")


def test_the_gpu_scorer_runs_on_the_prefetch_and_the_captured_copy_engine_post(model_dir):
    """gpu needs the prefetch it feeds, and the copy-engine post whose capture the scoring kernels follow."""
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="gpu")
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER=gpu needs SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=1"):
        _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="gpu")
    no_copy_engine = {**CPU_EXPERTS_ENV, "SGLANG_EXPERT_STREAM_COPY_MODE": "sm_copy"}
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER=gpu runs after the copy-engine post"):
        _gate(args, **no_copy_engine, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="gpu")


@pytest.mark.parametrize("prefetch", [False, True])
def test_an_unknown_ram_prefetch_scorer_is_refused_whether_or_not_the_prefetch_is_on(model_dir, prefetch):
    """A typo must not fall back to the CPU scorer silently, nor pass while the prefetch is off."""
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER must be one of"):
        _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=prefetch, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="tpu")


def test_margin_floors_need_the_gpu_scorer_and_a_readable_file(model_dir, tmp_path):
    """The floors filter the GPU scorer's candidate page; the CPU scorer would ignore them silently."""
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    path = tmp_path / "floors.json"
    path.write_text('{"min_margin": {"1": 0.25}}')
    gpu = dict(**CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="gpu")
    _gate(args, **gpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS=str(path))
    cpu = dict(**CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="cpu")
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS needs SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER=gpu"):
        _gate(args, **cpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS=str(path))
    # Unset, the floors are the GPU scorer's packaged table alone; empty, none.
    _gate(args, **cpu)
    _gate(args, **gpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS="")
    _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS needs SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=1"):
        _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS=str(path))
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS"):
        _gate(args, **gpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS=str(tmp_path / "missing.json"))


def test_idle_drive_speculative_reads_default_off_with_a_4_ms_deadline():
    """Off until its served A/B is accepted (design 2026-10-09-dsv41-drive-aware-reads, change (2))."""
    assert envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_IDLE_DRIVE.get() is False
    assert envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_DEADLINE_US.get() == 4000


def test_idle_drive_reads_need_the_prefetch_and_a_bounded_deadline(model_dir):
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    assert expert_stream_requirements_for(args, args).label == "EXL3"
    on = dict(**CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_IDLE_DRIVE=True)
    _gate(args, **on)
    _gate(args, **on, SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_DEADLINE_US=100_000)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_IDLE_DRIVE needs SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=1"):
        _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_IDLE_DRIVE=True)
    for deadline in (0, 100_001):
        with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_DEADLINE_US must be in"):
            _gate(args, **on, SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_DEADLINE_US=deadline)


def test_prefetch_promote_needs_the_prefetch_and_defaults_off(model_dir):
    """Promotion rides the prefetch pool.

    Mutant: the refusal dropped from the prefetch-off branch -- red (the launch passes silently).
    """
    assert envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_PROMOTE.get() is False
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_PROMOTE=True)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_PROMOTE needs SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=1"):
        _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_PROMOTE=True)


def test_prefetch_pool_serve_needs_the_prefetch_and_defaults_off(model_dir):
    """Pool serving copies from the prefetch pool. Mutant: the refusal dropped -- red (the launch passes silently)."""
    assert envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_POOL_SERVE.get() is False
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_POOL_SERVE=True)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_POOL_SERVE needs SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=1"):
        _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_POOL_SERVE=True)


def test_idle_drive_spread_and_pieces_default_to_todays_reads():
    """Off until their served A/B is accepted: ties to the lowest root, the row on its root, one piece in flight."""
    assert envs.SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_IDLE_SPREAD.get() is False
    assert envs.SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_PIECES.get() == 1


def test_idle_drive_pieces_must_be_1_to_4_like_the_deadline_whatever_the_drive_flag(model_dir):
    """Bounded on every launch, as the deadline is; like the deadline, neither knob is refused with the drive flag off
    (they do nothing there)."""
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    on = dict(**CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_IDLE_DRIVE=True)
    for pieces in (1, 4):
        _gate(args, **on, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_IDLE_SPREAD=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_PIECES=pieces)
    _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH_IDLE_SPREAD=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_PIECES=2)
    for env in (on, CPU_EXPERTS_ENV):
        for pieces in (0, 5):
            with pytest.raises(ValueError, match=r"SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_PIECES must be in \[1, 4\]"):
                _gate(args, **env, SGLANG_EXPERT_STREAM_RAM_PREFETCH_IDLE_PIECES=pieces)


def test_the_prefetch_horizon_is_bounded_on_every_launch_and_needs_the_prefetch_above_one(model_dir):
    """Bounded with the prefetch on or off, like the pieces; a horizon above 1 with the prefetch off would do nothing.

    Mutant: the bound check moved into the prefetch-on branch -- red (0 and 5 pass with it off).
    Mutant: the prefetch-off branch drops the horizon refusal -- red (2 passes silently).
    """
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    on = dict(**CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True)
    for horizon in (1, 4):
        _gate(args, **on, SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS="", SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=horizon)
    _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=1)
    for env in (on, CPU_EXPERTS_ENV):
        for horizon in (0, 5):
            with pytest.raises(ValueError, match=r"SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON must be in \[1, 4\], got"):
                _gate(args, **env, SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=horizon)
    with pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON needs SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=1"):
        _gate(args, **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=2)


def test_a_horizon_above_one_is_refused_with_the_packaged_gpu_floors(model_dir, tmp_path):
    """The packaged floors were fit for L+1 target rows; at horizon 2 they would filter with the wrong table.

    Mutant: the refusal drops the is_set() test -- red (floors "" is refused).
    Mutant: the refusal drops the scorer test -- red (the CPU scorer, which has no floors, is refused).
    """
    args = _launch(model_dir, cuda_graph_config=BREAKABLE_BS1)
    path = tmp_path / "floors.json"
    path.write_text('{"min_margin": {"1": 0.25}}')
    gpu = dict(**CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="gpu")
    with pytest.raises(ValueError, match="packaged margin floors were fit for horizon 1"):
        _gate(args, **gpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=2)
    _gate(args, **gpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=2, SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS="")
    _gate(args, **gpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=2, SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS=str(path))
    cpu = dict(**CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="cpu")
    _gate(args, **cpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=2)


def test_the_default_floors_are_the_checkpoints_profiles(tmp_path):
    """The packaged floors are DSV4.1's profile's; a checkpoint whose profile has none (MiMo) gets no floors, so its
    horizon 2 needs no floors setting.

    Mutant: margin_floors_path falls back to the packaged table whatever the profile -- red (horizon 2 refused).
    """
    config = {"architectures": ["MiMoV2ForCausalLM"], "quantization_config": {"quant_method": "exl3", "bits": 3.02}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = _launch(str(tmp_path), cuda_graph_config=BREAKABLE_BS1)
    gpu = dict(
        **CPU_EXPERTS_ENV, SGLANG_EXPERT_STREAM_ENABLE_RAM_PREFETCH=True, SGLANG_EXPERT_STREAM_RAM_PREFETCH_SCORER="gpu"
    )
    _gate(args, **gpu, SGLANG_EXPERT_STREAM_RAM_PREFETCH_HORIZON=2)



THREE_ROOTS = "/mnt/nvme0/dsv41_flash:/mnt/nvme4/dsv41_flash:/mnt/nvme2/dsv41_flash"


def test_the_dynamic_mirror_root_choice_defaults_off():
    """Off until its served A/B is accepted (design 2026-10-09-dsv41-drive-aware-reads, change (3))."""
    assert MirrorConfig().dynamic is False
    assert MirrorConfig().caps == ""


def test_dynamic_mirror_caps_pass_with_one_positive_cap_per_root(model_dir):
    args = _exl3_launch(model_dir)
    _gate(args, **_group(MIRROR, dirs=THREE_ROOTS, dynamic=True, caps="4,2,4"))
    _gate(args, **_group(MIRROR, dirs=THREE_ROOTS))  # static: no caps needed


@pytest.mark.parametrize(
    "env, match",
    [
        ({"dynamic": True}, "needs mirror.caps"),
        ({"dynamic": True, "caps": "4,2"}, "lists 2 caps but"),
        ({"dynamic": True, "caps": "4,0,4"}, "positive integer"),
        ({"dynamic": True, "caps": "4,x,4"}, "positive integer"),
        ({"dynamic": True, "caps": "4,-1,4"}, "positive integer"),
        ({"caps": "4,2,4"}, "silently ignored"),
    ],
)
def test_bad_dynamic_mirror_caps_are_refused_at_launch(model_dir, env, match):
    args = _exl3_launch(model_dir)
    with pytest.raises(ValueError, match=match):
        _gate(args, **_group(MIRROR, dirs=THREE_ROOTS, **env))


def test_dynamic_mirror_caps_need_mirror_roots(model_dir):
    args = _exl3_launch(model_dir)
    with pytest.raises(ValueError, match="needs mirror.dirs"):
        _gate(args, **_group(MIRROR, dynamic=True, caps="4"))


def test_the_mirror_caps_parser():
    from sglang.srt.layers.moe.exl3_read_split import mirror_caps

    assert mirror_caps(False, "", THREE_ROOTS) is None
    assert mirror_caps(True, " 4, 2 ,4 ", THREE_ROOTS) == (4, 2, 4)
    with pytest.raises(ValueError, match="at most 4 mirror roots"):
        mirror_caps(True, "1,1,1,1,1", ":".join(f"/r{i}" for i in range(5)))
