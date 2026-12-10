"""The MiMo INT3 recipe parses as the measured launch and names only live settings and socket-1 cores."""

import argparse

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

    names = [name for name in recipe.base_env() if name.startswith("SGLANG_")]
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
