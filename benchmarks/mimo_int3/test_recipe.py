"""The MiMo INT3 recipe parses as the measured launch and names only live settings and socket-1 cores; its engine arm
passes the launch gate as GPTQ INT3."""

import argparse
import math
import os

import pytest
import recipe


def _cpus(ranges: str) -> set[int]:
    out = set()
    for part in ranges.split(","):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def test_the_argv_parses_as_the_measured_launch():
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    ns = parser.parse_args(recipe.ServerArgs().argv()[3:])
    assert ns.model_path == recipe.MODEL_PATH
    assert ns.speculative_algorithm == "EAGLE"
    assert ns.enable_multi_layer_eagle is True
    assert (ns.speculative_num_steps, ns.speculative_eagle_topk, ns.speculative_num_draft_tokens) == (3, 1, 4)
    assert float(ns.mem_fraction_static) == 0.88
    assert (ns.context_length, ns.max_total_tokens, ns.max_running_requests) == (4096, 8192, 1)
    assert (ns.offload_group_size, ns.offload_num_in_group, ns.offload_prefetch_step) == (5, 3, 2)
    # The grouped offloader is chosen only without a whole-layer budget.
    assert float(ns.cpu_offload_gb) == 0
    assert ns.language_model_only is True
    # The host input embedding refuses CUDA graphs.
    assert recipe.base_env()["SGLANG_ENABLE_MIMO_HOST_INPUT_EMBEDDING"] == "1"
    assert ns.disable_cuda_graph is True


def test_the_breakable_graph_launch_graphs_decode_at_bs_1_and_keeps_prefill_eager():
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    eager = recipe.ServerArgs().argv()
    graph = recipe.ServerArgs(breakable_graph=True).argv()
    assert "--cuda-graph-backend-decode" not in eager
    ns = parser.parse_args(graph[3:])
    assert ns.cuda_graph_backend_decode == "breakable"
    assert (int(ns.cuda_graph_bs_decode[0]), int(ns.cuda_graph_max_bs_decode)) == (1, 1)
    assert ns.disable_cuda_graph is True
    assert graph[: len(eager)] == eager


def test_every_setting_is_a_registered_live_name():
    from sglang.srt.environ import Envs
    from sglang.srt.layers.moe.expert_engine.removed_env import REMOVED_ENV

    for env in (recipe.base_env(), recipe.engine_env()):
        names = [name for name in env if name.startswith("SGLANG_")]
        assert names
        for name in names:
            assert name in vars(Envs), name
            assert name not in REMOVED_ENV, name


def test_the_server_and_its_team_stay_on_socket_1_off_the_free_cores():
    socket_1 = _cpus("28-55,84-111")
    free = _cpus("52-55,108-111")
    server, team = _cpus(recipe.SERVER_CORES), _cpus(recipe.INT3_CORES)
    assert server <= socket_1 and team <= server
    assert not server & free
    assert len(team) == recipe.INT3_THREADS
    assert recipe.base_env()["SGLANG_GPTQ_INT3_CORES"] == recipe.INT3_CORES


def test_the_command_takes_the_gpu_lock_once_and_ends_in_the_argv():
    args = recipe.ServerArgs(port=1)
    command = args.command(python="py")
    assert command.count(recipe.GPU_LOCK) == 1
    assert command[command.index("-c") + 1] == recipe.SERVER_CORES
    assert command[-len(args.argv(python="py")) :] == args.argv(python="py")


def test_the_engine_arm_is_the_breakable_launch_with_the_recorder_and_its_fraction():
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    separate = recipe.ServerArgs(breakable_graph=True).argv()
    engine = recipe.ServerArgs(engine=True).argv()
    ns = parser.parse_args(engine[3:])
    assert ns.cuda_graph_backend_decode == "breakable"
    assert (int(ns.cuda_graph_bs_decode[0]), int(ns.cuda_graph_max_bs_decode)) == (1, 1)
    assert ns.expert_distribution_recorder_mode == "per_pass"
    assert float(ns.mem_fraction_static) == recipe.ENGINE_MEM_FRACTION_STATIC
    # The warm-up request's end (/end_startup_warmup) arms the copy engine; skipped, its post raced uvicorn (F214 e5).
    assert ns.skip_server_warmup is False
    assert "--skip-server-warmup" in separate
    separate = [arg for arg in separate if arg != "--skip-server-warmup"]
    # Otherwise only the fraction and the prefill chunk differ from the separate breakable launch, whose chunk stays
    # the context; o_proj stays 3 layers in 5 in host RAM.
    differ = [i for i, (a, b) in enumerate(zip(engine, separate)) if a != b]
    assert [separate[i - 1] for i in differ] == ["--mem-fraction-static", "--chunked-prefill-size", "--max-prefill-tokens"]
    assert int(ns.chunked_prefill_size) == int(ns.max_prefill_tokens) == recipe.ENGINE_PREFILL_CHUNK == 2048
    assert separate[separate.index("--chunked-prefill-size") + 1] == str(recipe.CONTEXT_LENGTH)
    assert int(ns.offload_num_in_group) == 3
    assert engine[len(separate) :] == [
        "--expert-distribution-recorder-mode",
        "per_pass",
        "--weight-loader-drop-cache-after-load",
    ]


def test_only_the_engine_arm_drops_the_checkpoint_page_cache_before_its_tier_faults_in():
    """Run e7 started its 143,608 MiB tier with the checkpoint's ~42 GB still cached and took 655 s to healthy."""
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert parser.parse_args(recipe.ServerArgs(engine=True).argv()[3:]).weight_loader_drop_cache_after_load is True
    for separate in (recipe.ServerArgs(), recipe.ServerArgs(breakable_graph=True)):
        assert parser.parse_args(separate.argv()[3:]).weight_loader_drop_cache_after_load is False


def test_the_engine_arm_names_no_separate_path_setting():
    env = recipe.engine_env()
    assert not [name for name in env if "GPTQ_INT3" in name]
    for name in ("HF_HUB_OFFLINE", "TMPDIR", "OMP_NUM_THREADS", "PYTORCH_CUDA_ALLOC_CONF"):
        assert env[name] == recipe.base_env()[name]


def test_the_engine_budgets_hold_the_direct_floor_inside_the_card_and_the_ram():
    routes = (recipe.SPEC_STEPS + 1) * recipe.TOP_K
    assert 1 <= recipe.GRAPH_GATHER_VICTIM_LANES < routes
    # The residency's DIRECT floor (_init_insert_direct); the in-graph MoE needs no top_k slots under spill.
    assert recipe.HOT_SLOTS_PER_LAYER >= 2 * recipe.GRAPH_GATHER_VICTIM_LANES
    slot_layer_mib = recipe.MOE_LAYERS * recipe.INT3_ROW_BYTES / 2**20
    assert recipe.HOT_GPU_MB >= recipe.HOT_SLOTS_PER_LAYER * slot_layer_mib
    # A node homes every other expert of a layer, and both nodes pin the same share.
    assert recipe.PINNED_ROWS_PER_NODE_PER_LAYER <= recipe.EXPERTS_PER_MOE_LAYER // 2
    assert recipe.PINNED_HOST_NUMA_MB == f"0:{recipe.PINNED_HOST_MB // 2},1:{recipe.PINNED_HOST_MB // 2}"
    # The owner's cap (2026-12-12): about 150 GB pinned; 183 GB took ~15 min to pin.
    assert 148e9 <= recipe.PINNED_HOST_MB * 2**20 <= 152e9


def test_the_eager_staging_the_budget_counts_is_the_one_attach_allocates():
    """The recipe's staging is the INT3 format's max_gather_rows rows of its six planes, preallocated by the format."""
    from sglang.srt.layers.moe.expert_engine.formats import get_format
    from sglang.srt.layers.moe.gptq_int3_fused_moe import gptq_int3_slab_shapes

    int3 = get_format("gptq_int3")
    assert int3.preallocate_eager_staging and recipe.EAGER_STAGING_ROWS == int3.max_gather_rows
    # MiMo's hidden 6144 and expert intermediate 2048 give the recipe's row.
    row_bytes = sum(math.prod(shape) * dtype.itemsize for shape, dtype in gptq_int3_slab_shapes(6144, 2048).values())
    assert row_bytes == recipe.INT3_ROW_BYTES and recipe.EAGER_STAGING_MIB == 450


def test_the_engine_arm_keeps_the_margin_after_capture_with_the_staging_counted():
    """The staging (450 MiB) now comes out of what capture leaves; the 2,048-token chunk's smaller SWA pool (630 MiB)
    pays for it. From e4's 840 MiB after capture: 840 + 630 - 450 = 1,020 MiB, about 1 GiB, above the margin."""
    slot_layer_mib = recipe.MOE_LAYERS * recipe.INT3_ROW_BYTES / 2**20
    # MiMo: 60 of 70 layers are SWA; each EAGLE step is one MTP layer, also SWA.
    assert recipe.SWA_TOKEN_BYTES == 322_560 and recipe.ENGINE_SWA_FREED_MIB == 630
    extra = recipe.ENGINE_SWA_FREED_MIB - recipe.EAGER_STAGING_MIB
    # Run e2's model: the memory a capture starts with must hold the capture run e3 ran out in and the margin.
    e2_freed = (recipe.E2_HOT_SLOTS_PER_LAYER - recipe.HOT_SLOTS_PER_LAYER) * slot_layer_mib
    assert recipe.E2_CAPTURE_FREE_MIB + e2_freed + extra >= recipe.CAPTURE_MIN_MIB + recipe.VRAM_MARGIN_MIB
    # Run e4's measurement: what its capture left must hold the margin.
    e4_freed = (recipe.E4_HOT_SLOTS_PER_LAYER - recipe.HOT_SLOTS_PER_LAYER) * slot_layer_mib
    assert recipe.E4_AFTER_CAPTURE_FREE_MIB + e4_freed + extra == 1020 >= recipe.VRAM_MARGIN_MIB


def test_the_engine_server_stays_on_node_0_off_the_free_cores_and_the_ram_thread():
    node_0 = _cpus("0-27,56-83")
    free = _cpus("52-55,108-111")
    server = _cpus(recipe.ENGINE_SERVER_CORES)
    assert server <= node_0 and not server & free
    assert recipe.ENGINE_SPIN_CORE in node_0 and recipe.ENGINE_SPIN_CORE not in server
    command = recipe.ServerArgs(engine=True).command(python="py")
    assert command[command.index("-c") + 1] == recipe.ENGINE_SERVER_CORES
    assert "numactl" not in command and command.count(recipe.GPU_LOCK) == 1


@pytest.fixture
def engine_environ():
    """The engine arm's env in os.environ, restored afterwards (the gate itself writes some names)."""
    saved = dict(os.environ)
    for name in [name for name in os.environ if name.startswith("SGLANG_EXPERT_STREAM_")]:
        del os.environ[name]
    os.environ.update(recipe.engine_env())
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_the_engine_arm_resolves_without_the_dsv4_only_features(engine_environ):
    from sglang.srt.layers.moe.expert_engine.config import resolved_config

    stream = resolved_config().stream
    assert not stream.prefetch.ram.enabled
    assert not stream.cpu_experts.two_stage.enabled
    assert not stream.draft.cpu_experts
    assert not stream.tiers.mirror.dynamic and not stream.tiers.mirror.weights
    assert stream.tiers.mirror.dirs == recipe.ROW_IMAGE_ROOTS
    assert stream.copy.graph_gather_victim_lanes == recipe.GRAPH_GATHER_VICTIM_LANES
    assert stream.copy.graph_gather_miss_lanes == 0


def _gate_view(argv: list[str]) -> argparse.Namespace:
    """The parsed launch with its CUDA graph config resolved as parse_cuda_graph_config does for these flags."""
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    ns = parser.parse_args(argv[3:])
    off = {"backend": "disabled"} if ns.disable_cuda_graph else {}
    decode = {
        **off,
        "backend": ns.cuda_graph_backend_decode,
        "max_bs": int(ns.cuda_graph_max_bs_decode),
        "bs": [int(bs) for bs in ns.cuda_graph_bs_decode],
    }
    ns.cuda_graph_config = CudaGraphConfig.from_dict({"decode": decode, "prefill": off})
    return ns


@pytest.mark.skipif(not os.path.isdir(recipe.MODEL_PATH), reason="needs the MiMo INT3 export (divix01)")
def test_the_engine_arm_passes_the_launch_gate_as_gptq_int3(engine_environ, monkeypatch):
    """The gate falls back to the NVFP4 rules silently when it cannot read the export's config, so the resolved
    requirements are asserted, not only that the gate accepted the launch."""
    from sglang.srt.arg_groups import memory_hook
    from sglang.srt.arg_groups.expert_stream_requirements import expert_stream_requirements_for
    from sglang.srt.model_executor.cuda_graph_config import Backend

    cfg = _gate_view(recipe.ServerArgs(engine=True).argv())
    assert cfg.cuda_graph_config.decode.backend == Backend.BREAKABLE
    assert cfg.cuda_graph_config.prefill.backend == Backend.DISABLED
    monkeypatch.setattr(memory_hook, "resolving_view", lambda args: args)
    requirements = expert_stream_requirements_for(cfg, cfg)
    assert requirements.label == "GPTQ_INT3"
    assert requirements.graph_gather_host_source == "pinned_tier"
    memory_hook.handle_offload_compatibility(cfg)


@pytest.mark.skipif(
    not all(os.path.isdir(root) for root in recipe.ROW_IMAGE_ROOTS.split(":")),
    reason="needs the INT3 row images (divix01)",
)
def test_the_engine_arm_opens_the_row_images_of_its_export(engine_environ):
    """Reads the export manifest, one payload header and each root's image manifest, never a payload."""
    from sglang.srt.layers.moe.expert_engine.config import stream_config
    from sglang.srt.layers.moe.expert_engine.formats.gptq_int3 import gptq_int3_row_images

    tiers = stream_config().tiers
    images = gptq_int3_row_images(tuple(recipe.ROW_IMAGE_ROOTS.split(":")), tiers)
    assert len(images.layouts) == recipe.MOE_LAYERS
    assert images.num_experts == recipe.EXPERTS_PER_MOE_LAYER
