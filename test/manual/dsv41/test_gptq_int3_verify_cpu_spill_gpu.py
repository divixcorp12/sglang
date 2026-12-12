"""A captured 4-token EAGLE verify through the real expert-engine lease chain with GPTQ INT3 experts, CPU experts and
spill, at MiMo's shape: top-8, a lane per route (32), one victim lane and 5 hot slots a layer, below top_k (GPU, real
CPU INT3 kernel). The INT3 twin of test_exl3_verify_cpu_spill_gpu.py, which keeps HOT >= TOP_K.

gptq_int3_fused_moe_for builds DIRECT below top_k slots because a miss with no victim is a CPU lane whose routes remap
past the last slot. Every token is held against the CPU INT3 kernel over all its routes, within test_gptq_int3_gpu.py's
bar (relative L2 1e-3 per token).
  (c) Before the copy engine arms, forced lanes cannot be the CPU's: the replay overflows and the eager re-run is exact.
  (a) Armed, a verify of hot hits, the victim lane, forced CPU RAM hits and forced CPU NVMe misses is exact with no
      overflow; afterwards every slot holds its mapped expert's bytes and no forced lane's expert is mapped.
  (b) Armed, a token routing all 5 hot experts routes the victim too: no lane is live, lane 0 is the CPU's, exact.
  (d) Armed, 32 distinct cold experts are served with no overflow, exact.
Run on divix01 from the pushed worktree (a GPU test: no lock), with the host module's GCC 15 build, on the recipe's
server cores (the CPU expert team and the copy thread derive their cores outside them):
  CUDA_MODULE_LOADING=EAGER SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=1 CUDA_HOME=/usr/local/cuda-13.2
  CXX=/opt/rh/gcc-toolset-15/root/usr/bin/g++ SGLANG_EXL3_CPU_CXX=/opt/rh/gcc-toolset-15/root/usr/bin/g++
  taskset -c 0-5,56-61 python -m pytest -q -s test/manual/dsv41/test_gptq_int3_verify_cpu_spill_gpu.py
"""

import contextlib
import json
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and os.environ.get("SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS") == "1"),
    reason="needs a GPU and SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=1 (the optimized CPU build)",
)

_SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "..", "..", "scripts", "mimo")

TOP_K, TOKENS, VICTIMS, EXPERTS = 8, 4, 1, 192
LAYER = 1  # MiMo's MoE layers are 1-69 (ExportedExperts refuses others); the hot cache's row 0
LANES = TOKENS * TOP_K  # 32: a lane per route
HOT = 5  # VRAM slots per layer, below TOP_K; the DIRECT floor is 2 * VICTIMS
TIER = 64  # pinned rows: >= staging (1) + 32 lanes + HOT (5) + the eager gather's 8 rows
# test_gptq_int3_gpu.py's dims: whole 512-weight warp steps, and image planes in whole 512 B sectors.
HIDDEN, INTER = 1024, 512
BOUND = 1e-3


def _export_and_images(tmp_path):
    """A fake INT3 export of one layer and its row images on two roots, as build_int3_row_images writes them."""
    sys.path.insert(0, _SCRIPTS)
    import build_int3_row_images as bir

    from sglang.test.gptq_int3_fake_export import write_fake_int3_export

    export_root = str(tmp_path / "export")
    os.mkdir(export_root)
    sha = write_fake_int3_export(export_root, layers=[LAYER], experts=EXPERTS, hidden=HIDDEN, intermediate=INTER)
    roots = [str(tmp_path / "nvme_a"), str(tmp_path / "nvme_b")]
    for root in roots:
        os.mkdir(root)
    argv = ["--export-root", export_root, "--manifest-sha256", sha, "--roots", os.pathsep.join(roots)]
    assert bir.main([*argv, "--threads", "8", "--lock", str(tmp_path / "rowimg-disk.lock")]) == bir.EXIT_OK
    return export_root, sha, roots


def _engine_env(export_root, sha, roots, split='{"calibration": false}') -> contextlib.ExitStack:
    """The EXL3 twin's engine settings, with the recipe's INT3 row images on both roots; ``split`` is
    SGLANG_EXPERT_STREAM_CPU_SPLIT."""
    from sglang.srt.environ import envs

    stack = contextlib.ExitStack()
    for env, value in (
        (envs.SGLANG_EXPERT_STREAM_MIRROR, json.dumps({"dirs": os.pathsep.join(roots)})),
        (envs.SGLANG_EXPERT_STREAM_EXPERT_DIR, export_root),
        (envs.SGLANG_EXPERT_STREAM_EXPERT_MANIFEST_SHA256, sha),
        (envs.SGLANG_EXPERT_STREAM_FILE_READER, "uring_direct"),
        (envs.SGLANG_EXPERT_STREAM_ROW_SOURCE, "row_images"),
        (envs.SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER, True),
        (envs.SGLANG_EXPERT_STREAM_SHADOW_PREFETCH, '{"pull_mode": "off"}'),
        (envs.SGLANG_EXPERT_STREAM_ENABLE_FUSED_PLAN, True),
        (envs.SGLANG_EXPERT_STREAM_COPY_MODE, "copy_engine"),
        (envs.SGLANG_EXPERT_STREAM_CPU_SPLIT, split),
        (envs.SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES, VICTIMS),
        # The test's eager loads into RAM leave the miss order alone (case a's lane 0).
        (envs.SGLANG_EXPERT_STREAM_ENABLE_HOT_INSERT_EAGER_COUNTS, False),
    ):
        stack.enter_context(env.override(value))
    return stack


class _Experts:
    """The export's experts: each one's planes (what a slot must hold) and the CPU INT3 kernel over all of them."""

    def __init__(self, export_root: str, sha: str):
        from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES, ExportedExperts
        from sglang.test.kernels.gptq_int3_gpu_reference import CpuInt3Reference

        export = ExportedExperts(export_root, expected_manifest_sha256=sha)
        self.planes = [export.load(LAYER, expert) for expert in range(EXPERTS)]
        slabs = {name: torch.stack([planes[name] for planes in self.planes]) for name in SLAB_NAMES}
        # MiMo has no SwiGLU limit; the engine registers 0.0, the kernels' "no clamp".
        self.cpu = CpuInt3Reference(slabs, 0.0)

    def errors(self, got: torch.Tensor, x: torch.Tensor, routes, weights: torch.Tensor) -> list[float]:
        from sglang.test.kernels.gptq_int3_gpu_reference import relative_l2

        want = self.cpu.forward(x, torch.tensor(routes), weights)
        assert bool(torch.isfinite(got).all())
        return relative_l2(got, want).tolist()


def test_a_verify_below_top_k_hot_slots_spills_to_the_cpu_and_stays_exact(tmp_path):
    from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES
    from sglang.srt.layers.moe.expert_engine import quant_hook
    from sglang.srt.layers.moe.expert_engine import service as service_module
    from sglang.srt.layers.moe.expert_engine.formats import get_format
    from sglang.srt.layers.moe.expert_engine.formats.gptq_int3 import GptqInt3ExpertFormat
    from sglang.srt.layers.moe.expert_engine.profiles import get_profile_by_name
    from sglang.srt.layers.moe.expert_format import STREAMER_ATTRIBUTE
    from sglang.srt.layers.moe.expert_hot_cache import ExpertHotCacheManager
    from sglang.srt.layers.moe.expert_stream import ExpertPinnedHostCache, ExpertStreamer
    from sglang.srt.layers.moe.ram_slot_map import LaneKind
    from sglang.srt.layers.quantization.gptq_int3 import GptqInt3MoEMethod
    from sglang.test.kernels.gptq_int3_gpu_reference import router_weights

    export_root, sha, roots = _export_and_images(tmp_path)
    experts = _Experts(export_root, sha)
    cpu_kinds = (int(LaneKind.HIT_CPU), int(LaneKind.MISS_CPU))
    service_module.ExpertEngineService._instance = None
    with _engine_env(export_root, sha, roots):
        service = service_module.ExpertEngineService.bind(
            expert_format=get_format("gptq_int3"), profile=get_profile_by_name("mimo_v26")
        )
        try:
            model, layer = torch.nn.Module(), torch.nn.Module()
            layer.layer_id, layer.top_k = LAYER, TOP_K
            layer.int3_num_experts, layer.int3_hidden, layer.int3_inter = EXPERTS, HIDDEN, INTER
            fmt = GptqInt3ExpertFormat.for_layer(layer)
            fmt.max_gather_rows = 8
            streamer = ExpertStreamer(layer, fmt.names, layer_id=LAYER, format=fmt)
            setattr(layer, STREAMER_ATTRIBUTE, streamer)
            model.add_module("expert_layer", layer)
            ExpertPinnedHostCache(streamer, TIER, **fmt.pinned_tier_options(layer))
            manager = ExpertHotCacheManager.from_model(
                model, budget_bytes=HOT * streamer.bytes_per_expert, seed_path=None, dynamic=True,
                update_prefill_tokens=16, min_residence_forwards=0, benefit_ratio=0.0,
                graph_gather_batch_size=TOKENS, graph_gather_miss_lanes=0, update_decode_forwards=1,
                gpu_residency_update=True, insert_on_miss=2,
            )  # fmt: skip
            updater, cache = manager.gpu_residency, streamer.hot_cache
            assert streamer.graph_miss_width == LANES and (updater.miss_rows, updater.victim_lanes) == (LANES, VICTIMS)
            assert (cache.capacity, cache.scratch_rows) == (HOT, 0)
            assert service.staging_width() == VICTIMS

            gen = torch.Generator().manual_seed(214)
            x = (torch.randn((TOKENS, HIDDEN), generator=gen) * 0.5).to("cuda", torch.float16)
            weights = router_weights(gen, TOKENS, experts=EXPERTS, top_k=TOP_K).reshape(TOKENS, TOP_K).cuda()
            ids = torch.tensor([list(range(TOP_K))] * TOKENS, device="cuda", dtype=torch.int32)
            # cast=False: the fp32 output, so the bar measures the MoE and not a bf16 or fp16 rounding.
            quant_hook.apply(layer, streamer, x, weights, ids, None, cast=False)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = quant_hook.apply(layer, streamer, x, weights, ids, None, cast=False)
            manager.discard_graph_capture_routes()
            assert service.lanes >= LANES and service.cpu_experts is not None
            assert layer._gptq_int3_fused_moe.slots == HOT

            def vram():
                mapping = updater.mapping[0, :EXPERTS].tolist()
                return {expert: slot for expert, slot in enumerate(mapping) if slot >= 0}

            def ram():
                return {expert for expert, slot in enumerate(service.host.mapping(0)) if slot >= 0}

            taken = set(range(TOP_K))  # the capture's routes

            def fresh(n):
                """``n`` experts this test has not routed, in neither VRAM nor RAM."""
                skip = taken | set(vram()) | ram()
                picked = [expert for expert in range(EXPERTS) if expert not in skip][:n]
                assert len(picked) == n
                taken.update(picked)
                return picked

            def in_ram(chosen):
                """Load experts into the pinned tier through the eager path."""
                with manager.suspend_graph_gather():
                    for start in range(0, len(chosen), TOP_K):
                        chunk = chosen[start : start + TOP_K]
                        GptqInt3MoEMethod._apply_streamed(
                            layer=layer, streamer=streamer, x=x[:1], topk_weights=weights[:1, : len(chunk)],
                            topk_ids=torch.tensor([chunk], device="cuda", dtype=torch.int32),
                        )  # fmt: skip
                torch.cuda.synchronize()
                assert set(chosen) <= ram()

            def replay(routes):
                updater.overflow_flag.zero_()
                ids.copy_(torch.tensor(routes, device="cuda", dtype=torch.int32))
                graph.replay()
                torch.cuda.synchronize()
                service.fail_stop_check()
                assert updater.insertion_truncated[0].item() == 0
                return int(updater.overflow_flag.item())

            def exact(result, routes, case):
                errors = experts.errors(result, x, routes, weights)
                print(f"F214 case {case}: relative L2 per token {['%.2e' % e for e in errors]}")
                assert max(errors) <= BOUND, (case, errors)

            def slots_hold_their_experts():
                mapping = updater.mapping[0, :EXPERTS].tolist()
                for slot, expert in enumerate(updater.slot_to_expert[0, :HOT].tolist()):
                    if expert < 0:
                        continue
                    assert mapping[expert] == slot, (slot, expert)
                    for name in SLAB_NAMES:
                        got = cache.tensors[name][slot].reshape(-1).view(torch.uint8).cpu()
                        want = experts.planes[expert][name].reshape(-1).view(torch.uint8)
                        assert torch.equal(got, want), (slot, expert, name)

            def served(routes, case):
                """An armed verify: no overflow, every token exact, every slot its expert's bytes. Returns each miss
                lane's (expert, kind, live)."""
                misses = {expert for route in routes for expert in route} - set(vram())
                assert replay(routes) == 0, f"case {case}: an armed verify overflowed"
                exact(out, routes, case)
                slots_hold_their_experts()
                count = int(streamer._graph_miss_count.item())
                lanes = list(
                    zip(
                        streamer.row_backend.planned[:count].tolist(),
                        service.device_side.lane_kind[:count].tolist(),
                        updater.fused_live[0][:count].tolist(),
                    )
                )
                assert {expert for expert, _, _ in lanes} == misses, (case, lanes, misses)
                print(f"F214 case {case}: lanes (expert, kind, live) {lanes}")
                return lanes

            # A pre-arm replay serves its live lane, so each fills a free slot if the startup selection left one.
            for _ in range(HOT):
                if len(vram()) == HOT:
                    break
                replay([fresh(TOP_K)] * TOKENS)
            assert len(vram()) == HOT

            # (c) Before the copy engine arms, forced lanes cannot be the CPU's: the replay overflows, the re-run is
            # exact.
            routes = [fresh(TOP_K) for _ in range(TOKENS)]
            assert replay(routes) == 1
            assert manager.take_verify_overflow()
            with manager.suspend_graph_gather():
                eager = GptqInt3MoEMethod._apply_streamed(
                    layer=layer, streamer=streamer, x=x, topk_weights=weights, topk_ids=ids
                )
            torch.cuda.synchronize()
            exact(eager, routes, "c")

            service._copy_decodes = service_module.COPY_ENGINE_ARM_DECODES
            service._arm_copy_engine()
            assert service._copy_armed
            overflows = updater.gather_overflow[0].item()

            # (a) Three hot hits a token, the victim lane, forced CPU RAM hits and forced CPU NVMe misses. A served
            # priming verify routes the hits and other RAM experts: the next shortlist ranks the residents it routed
            # last, so (a)'s victim is a resident neither verify routes. With no insert score from the eager loads,
            # (a)'s misses rank by expert id, so lane 0 is the lowest NVMe miss, a GPU lane into the victim slot.
            hits = sorted(vram())[:3]
            nvme = fresh(2 * TOKENS)
            in_ram_a, in_ram_p = fresh(3 * TOKENS), fresh(TOP_K - 3)
            in_ram(in_ram_a + in_ram_p)
            served([hits + in_ram_p] * TOKENS, "a0")
            routes = [hits + in_ram_a[3 * t : 3 * t + 3] + nvme[2 * t : 2 * t + 2] for t in range(TOKENS)]
            lanes = served(routes, "a")
            (victim_expert, victim_kind, victim_live), forced = lanes[0], lanes[1:]
            assert victim_live and victim_kind == int(LaneKind.MISS_GPU), lanes
            assert vram().get(victim_expert) == updater.victims[0, 0].item(), "the victim lane's expert is in its slot"
            assert not any(live for _, _, live in forced) and {kind for _, kind, _ in forced} == set(cpu_kinds), lanes
            assert not {expert for expert, _, _ in forced} & set(vram()), "a forced lane's expert is mapped"

            # (b) Token 0 routes every hot expert, so the victim slot is routed too: no lane is live.
            residents = sorted(vram())
            routes = [residents + fresh(TOP_K - HOT)] + [fresh(TOP_K) for _ in range(TOKENS - 1)]
            lanes = served(routes, "b")
            victim = updater.victims[0, 0].item()
            assert bool(updater.victim_valid[0, 0]) and updater.slot_to_expert[0, victim].item() in routes[0]
            assert not any(lane_live for _, _, lane_live in lanes), lanes
            assert all(kind in cpu_kinds for _, kind, _ in lanes), lanes
            assert sorted(vram()) == residents

            # (d) 32 distinct cold experts, a lane each.
            lanes = served([fresh(TOP_K) for _ in range(TOKENS)], "d")
            assert len(lanes) == LANES
            assert all(kind in cpu_kinds for _, kind, lane_live in lanes if not lane_live), lanes
            assert updater.gather_overflow[0].item() == overflows, "an armed verify overflowed"
        finally:
            service.shutdown()


def _arm_with_calibration(tmp_path: str, split: str, poison_x: bool) -> None:
    """Child: bind the engine with SGLANG_EXPERT_STREAM_CPU_SPLIT ``split``, capture a verify, then arm the copy engine,
    which calibrates first. A refused calibration job aborts this process. ``poison_x`` fills the staged inputs with NaN.
    """
    import pathlib

    from sglang.srt.layers.moe.expert_engine import quant_hook
    from sglang.srt.layers.moe.expert_engine import service as service_module
    from sglang.srt.layers.moe.expert_engine.formats import get_format
    from sglang.srt.layers.moe.expert_engine.formats.gptq_int3 import GptqInt3ExpertFormat
    from sglang.srt.layers.moe.expert_engine.profiles import get_profile_by_name
    from sglang.srt.layers.moe.expert_format import STREAMER_ATTRIBUTE
    from sglang.srt.layers.moe.expert_hot_cache import ExpertHotCacheManager
    from sglang.srt.layers.moe.expert_stream import ExpertPinnedHostCache, ExpertStreamer
    from sglang.test.kernels.gptq_int3_gpu_reference import router_weights

    export_root, sha, roots = _export_and_images(pathlib.Path(tmp_path))
    service_module.ExpertEngineService._instance = None
    with _engine_env(export_root, sha, roots, split=split):
        service = service_module.ExpertEngineService.bind(
            expert_format=get_format("gptq_int3"), profile=get_profile_by_name("mimo_v26")
        )
        try:
            model, layer = torch.nn.Module(), torch.nn.Module()
            layer.layer_id, layer.top_k = LAYER, TOP_K
            layer.int3_num_experts, layer.int3_hidden, layer.int3_inter = EXPERTS, HIDDEN, INTER
            fmt = GptqInt3ExpertFormat.for_layer(layer)
            fmt.max_gather_rows = 8
            streamer = ExpertStreamer(layer, fmt.names, layer_id=LAYER, format=fmt)
            setattr(layer, STREAMER_ATTRIBUTE, streamer)
            model.add_module("expert_layer", layer)
            ExpertPinnedHostCache(streamer, TIER, **fmt.pinned_tier_options(layer))
            manager = ExpertHotCacheManager.from_model(
                model, budget_bytes=HOT * streamer.bytes_per_expert, seed_path=None, dynamic=True,
                update_prefill_tokens=16, min_residence_forwards=0, benefit_ratio=0.0,
                graph_gather_batch_size=TOKENS, graph_gather_miss_lanes=0, update_decode_forwards=1,
                gpu_residency_update=True, insert_on_miss=2,
            )  # fmt: skip
            gen = torch.Generator().manual_seed(214)
            x = (torch.randn((TOKENS, HIDDEN), generator=gen) * 0.5).to("cuda", torch.float16)
            weights = router_weights(gen, TOKENS, experts=EXPERTS, top_k=TOP_K).reshape(TOKENS, TOP_K).cuda()
            ids = torch.tensor([list(range(TOP_K))] * TOKENS, device="cuda", dtype=torch.int32)
            quant_hook.apply(layer, streamer, x, weights, ids, None, cast=False)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                quant_hook.apply(layer, streamer, x, weights, ids, None, cast=False)
            manager.discard_graph_capture_routes()
            groups = service.cpu_experts
            # No CPU lane is typed before arming, so no forward has staged an input: the rows keep their startup zeros.
            assert not bool(groups.x_rows.any())
            if poison_x:
                inputs = 2 * HIDDEN * groups.services[0].tokens  # the staged fp16 inputs, before the token table
                groups.x_rows[:, :inputs].view(torch.float16).fill_(float("nan"))
            service._copy_decodes = service_module.COPY_ENGINE_ARM_DECODES
            service._arm_copy_engine()
            assert service._copy_armed
            armed = {
                "calibrated": [s.calibrated for s in groups.services],
                "calibration_jobs": [s._calibration_stats["jobs"] for s in groups.services],
            }
            print("F214 armed " + json.dumps(armed), flush=True)
        finally:
            service.shutdown()


@pytest.mark.parametrize(
    "split, poison_x",
    [('{"calibration": true}', False), ('{"calibration": true}', True), ('{"calibration": false, "model": true}', False)],
    ids=["split", "split-nan-inputs", "split-model"],
)
def test_arming_calibrates_on_ram_slots_that_hold_no_expert(tmp_path, split, poison_x):
    """Arming times real CPU INT3 jobs on a row's first RAM slots (the staging slot, free slots: zero FP16 scales) and
    on staged inputs no forward wrote. The kernel refused that job (status 2), which aborted the scheduler at arming
    (MiMo serving launch e6). Calibration must hand it well-formed slots and inputs; the split model's must too (its
    fit then fails here, as at the recipe's one staging slot: the landing fit needs reads of two sizes)."""
    from sglang.test.expert_stream_ram_miss_fixtures import spawn_child

    script = (
        f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
        "import test_gptq_int3_verify_cpu_spill_gpu as t\n"
        "t._arm_with_calibration(sys.argv[1], sys.argv[2], sys.argv[3] == '1')\n"
    )
    result = spawn_child(script, tmp_path, split, int(poison_x), timeout_s=1800)
    assert "refused its input" not in result.stderr, result.stderr[-3000:]
    assert result.returncode == 0, result.stderr[-3000:]
    lines = [line for line in result.stdout.splitlines() if line.startswith("F214 armed ")]
    assert len(lines) == 1, result.stdout[-3000:]
    armed = json.loads(lines[0].removeprefix("F214 armed "))
    assert armed["calibration_jobs"] and all(armed["calibration_jobs"]), armed
    if json.loads(split)["calibration"]:
        assert all(armed["calibrated"]), armed
