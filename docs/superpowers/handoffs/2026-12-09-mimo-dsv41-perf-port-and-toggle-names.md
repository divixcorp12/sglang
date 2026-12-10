# MiMo INT3: which DSV4.1 performance work carries over, and which DSV-labeled toggles get generic names (handoff)

**Snapshot:** 2026-12-09. Branch `int3-decode-perf` at `3f95b2627d`, pushed, 50 commits ahead of `origin/master`, not
merged. This document is the result of a read-only audit: it changed no code and ran no server.

It serves two jobs, and a reader can take either one alone:

1. **Port:** bring the DSV4.1 decode-speed work to MiMo-V2.6-Pro REAP288 W3 (GPTQ INT3 experts). Sections 2 to 5 and 8.
2. **Rename:** give every toggle that carries a DSV4.1 label a generic name where its code is shared. Section 6.

Nothing in section 6 is decided. The rename table is a proposal for the owner to sign off before any config code
changes, which is how the last rename round (F145) ran.

## 1. Summary

- **No unset flag closes the gap.** The MiMo INT3 path does not go through the expert streaming engine, and almost all
  of the DSV4.1 speed work lives inside that engine. The INT3 format is registered with the engine but opts out of
  being served by it (section 3).
- **Three things account for the per-layer gap,** in the order of what they are worth on MiMo: experts computed on one
  CPU socket instead of two, no captured decode graph, and expert loads from NVMe during decode because the box cannot
  hold every expert in RAM. A VRAM hot cache, the heart of the DSV4.1 design, has almost no VRAM to live in on MiMo
  (section 2).
- **Of 43 registry toggles with DSV in the name, 30 come from upstream SGLang and 13 were added by this fork.** Six of
  the 13 are read by shared engine or speculative-decoding code and should get generic names. Seven are real DeepSeek
  model features and should keep theirs. Two more fork toggles have no DSV label but the wrong prefix and section
  (section 6).

## 2. Where the two models stand

| | DSV4.1 (1017 checkpoint, production recipe) | MiMo-V2.6-Pro REAP288 W3 INT3 (`3f95b2627d`) |
|---|---|---|
| Decode speed | about 20 tok/s with the DSpark head (owner); last record here: 15.1 to 16.2 tok/s, 2026-10-18 | 4.2 tok/s (237.8 ms/token, ten 32-token prompts); about 2.2 tok/s on prompts whose experts are not resident |
| Streamed MoE layers, experts | 40 layers x 384 = 15,360 experts | 69 layers x 288 = 19,872 experts |
| One expert | 13.3 MB (8.9 MB in layers 18 to 22) | 14.06 MiB |
| Experts held in RAM | all of them (188,900 MiB pinned tier) | 240 of 288 per layer (about 243 GiB of a 270 GB cap) |
| Non-expert weights | about 10 GiB | 32.2 GiB; 42 layers' `o_proj` weights stay in host RAM |
| VRAM left for experts | 12,623 MiB hot cache, about 1,000 expert slots | about 1.4 GiB (peak 24,900 to 25,080 MiB of 26,463 MiB allowed) |
| Where routed experts are computed | VRAM hot cache on the GPU, RAM-tier rows copied or computed on CPU | CPU only |
| CPU expert threads | 16 per socket, each socket reading its own memory | 24 on socket 1, memory interleaved over both sockets |
| Decode graph | breakable CUDA graph, batch size 1 | none (`--disable-cuda-graph`) |
| Speculative decoding | DSpark draft model, 5 draft tokens, confidence-head verify cut | multi-layer EAGLE on the checkpoint's 3 MTP layers, 4 draft tokens |
| Tokens per verify step | 2.1 to 2.6 | 3.56 (32 tokens in 9 steps) |

Sources: `benchmarks/dsv41_baseline/arm_env.py` (recipe and its evidence comments), `DSV_OPTIMIZATION.md` 3.12 for the
recorded DSV4.1 speed, the MiMo server log `serve-s1eaglebandtask.log` and session notes (section 11). The 20 tok/s
figure is the owner's; the record in `DSV_OPTIMIZATION.md` stops before the 8280 CPUs, 16 expert threads and the fully
pinned tier had a served run.

**Where a MiMo decode layer's 10.7 ms goes** (server counters, windows 3 to 10): the native CPU call 7.39 ms (5.9 to 6.0
ms when no expert has to load), GPU-side host work before the next layer 2.63 ms, the rest 0.67 ms. A verify step is 69
such layers, about 738 ms. 39% of decode calls carry at least one expert load; a load is bound by the drive at about
4.4 ms.

## 3. Why the engine's toggles do not reach MiMo INT3

The expert streaming engine is not DeepSeek-specific. It is templated by expert format and by model profile, and it has
a MiMo profile:

- Formats: `python/sglang/srt/layers/moe/expert_engine/formats/` holds `exl3`, `nvfp4`, `mxfp4` and `gptq_int3`
  (`_FORMATS` in `formats/__init__.py`).
- Profiles: `expert_engine/profiles/dsv41.py` and `profiles/mimo_v26.py` (`MimoV26Profile`: sigmoid router, up to 384
  experts, top 8). The NVFP4 format lists both profiles (`ENGINE_PROFILES`).

The INT3 format is the exception. `formats/gptq_int3.py` declares:

- `engine_served = False`, `supports_graph_gather = False`, `supports_host_arena = False`,
  `supports_transfer_executor = False`, `supports_draft = False`;
- `build_streamer` and `moe_apply` raise `NotImplementedError` ("GPU serving is not implemented");
- no quantization method resolves to it (`quant_methods=()`), so it is an explicit opt-in.

The model then bypasses the engine altogether: `_routed_experts` (`python/sglang/srt/models/mimo_v2.py:473`) builds
`GptqInt3CpuExperts` when the config declares INT3 experts, instead of the quantization config's `FusedMoE`. The
registry says the same in its section title: "Experimental MiMo GPTQ INT3 CPU experts (no expert engine)".

Two more facts shape any port:

- `MimoV26Profile.draft_adapter` returns a stub that raises, so nothing that needs a speculative draft adapter (DSpark,
  the draft's CPU experts) starts for MiMo.
- On 2026-10-22 the owner deferred MiMo's end-to-end serving through the engine until an NVFP4 conversion; the MiMo
  work accepted in F145 was component-level (one-layer tests at MiMo shapes).

What MiMo INT3 does share with DSV4.1 today is the CPU side's plumbing: the pthread `Team`, the job window and the
stage gate under `python/sglang/kernels/jit/csrc/moe/expert_stream/host/cpu_experts/`.

## 4. The DSV4.1 performance work, and what each item takes on MiMo

`ES_X` below stands for `SGLANG_EXPERT_STREAM_X`. Values are production's (`arm_env.base_env`, `dspark_env`,
`prod_dspark_env`, `PROD_DSPARK_CUT_ENV`, `ServerArgs.argv`). "DO" is `DSV_OPTIMIZATION.md`, "REF" is
`DSV41_REFERENCE.md`. Effects are the recorded ones on DSV4.1; nothing in the last column has been measured on MiMo
unless it says so.

### 4.1 Expert placement: VRAM, RAM, NVMe

| Item and toggles | Recorded effect on DSV4.1 | MiMo INT3 today | To move it over |
|---|---|---|---|
| VRAM hot cache with dynamic residency: `ES_HOT_GPU_MB`, `ES_ENABLE_HOT_DYNAMIC`, `ES_ENABLE_GPU_RESIDENCY_UPDATE`, `ES_HOT_UPDATE_*`, `ES_HOT_MIN_RESIDENCE_FORWARDS=8` | +3,072 MiB of cache: 110.1 to 103.0 ms/token; about 44% of a verify's routes hit VRAM at 1,010 slots (offline replay) | absent | a GPU kernel for INT3 experts (`moe_apply`), a streamer (`build_streamer`), and VRAM: 1.4 GiB holds about 100 slots, 1.4 per layer |
| Insert on miss, its score and probation: `ES_HOT_INSERT_ON_MISS_STAGE=2`, `ES_HOT_INSERT_ON_MISS_DECAY=0.999`, `ES_ENABLE_HOT_INSERT_EAGER_COUNTS=0`, `ES_ENABLE_HOT_INSERT_PROBATION=1` | +15.6 hits per verify in replay; shipped before a served A/B | absent | comes with the hot cache |
| Hot cache sized at startup: `SGLANG_OPT_HOT_CACHE_CALIBRATE_AT_STARTUP=1` | neutral (+0.62 ms/token, CI -1.88..+2.60); it is the owner rule for sizing | absent | comes with the hot cache |
| Pinned host RAM tier, per NUMA node: `ES_PINNED_HOST_MB`, `ES_PINNED_HOST_NUMA_MB`, `ES_PINNED_HOST_FULL_LAYERS=0-39` | layers 0 and 1 whole: 70.5 vs 76.2 ms/token (DO 3.1); every row pinned since 2026-10-22, no served A/B (DO 3.16) | its own per-layer LRU, 240 of 288 experts; memory interleaved, not homed | more RAM or a higher cap for full coverage (288 slots need about 289 GiB); per-node homing is item 4.2 |
| NVMe reads: `ES_ROW_SOURCE=shards`, `ES_MIRROR` (copies of the export in `EXPERT_MIRROR_DIRS`), `ES_FILE_READER=uring_direct`, `ES_RAM_MISS_TIMEOUT_MS` | no figure in the recipe | O_DIRECT through `UringFileReader`, one drive | a second copy of the export on another drive; an owner decision (disks are 96 to 97% full) |
| NVMe-to-RAM prefetch: `ES_ENABLE_RAM_PREFETCH` and its 12 settings, `SGLANG_DSV41_RAM_PREFETCH_LEARNED_HEAD`, `..._MARGIN_FLOORS` | no clean served win of its own (REF 33.14 to 33.37); shipped because every stacked win was measured with it on | absent; a missing expert loads while its call computes the others | `MimoV26Profile.register_gates` already registers MiMo's router gates with the prefetch; the INT3 cache needs an admission path for predicted experts. Mind the default floors file (6.5) |
| Prefill may not evict decode's rows: `ES_ENABLE_PREFILL_SHARE=1` with `--expert-distribution-recorder-mode per_pass` | -3.46 ms/token (CI -4.91..-1.55), TTFT -0.48 s | absent; one LRU for prefill and decode | a cap on prefill admissions in `GptqInt3LayerCache`; worth a replay on the saved route traces first |

### 4.2 CPU experts

| Item and toggles | Recorded effect on DSV4.1 | MiMo INT3 today | To move it over |
|---|---|---|---|
| A team per socket, experts homed on a node (`expert % 2`): `ES_ENABLE_CPU_EXPERTS=1`, `ES_CPU_EXPERTS_THREADS=16`, `ES_NUMA_CORES` | remote memory costs a forward about 43% (DO 3.17) | one team of 24 on socket 1 (`SGLANG_GPTQ_INT3_CORES`), slots interleaved | a second team, slots allocated per node and experts homed in `GptqInt3Runtime`; needs socket 0's cooler fixed (owner) |
| CPU or copy, per record, from a cost model: `ES_CPU_SPLIT` (JSON) | 65.9 vs 67.9 ms/token (DO 3.2) | not applicable while every expert is on the CPU | comes with the hot cache and copy path |
| CPU-computed NVMe misses: `ES_ENABLE_CPU_EXPERTS_MISSES` | not set in the production recipe (default off); no figure read | its own load overlap (`06ffd8c688`) | already has an equivalent |
| Idle team stays warm: `ES_CPU_EXPERTS_KEEP_WARM_US` (default 2000) | no figure in the recipe; for 2 ms after a job the idle team runs a register-only AVX-512 loop instead of PAUSE | not verified whether the INT3 team gets a keep-warm window | check `GptqInt3Runtime`'s engine construction |
| SMT siblings: `ES_ENABLE_CPU_EXPERTS_SMT` | off; +2 to +9% slower on memory-bound one-token calls at 16 cores | off | no |
| Job window, claimed groups, VNNI paths (DO 3.15, 3.17) | one-token calls -20%, mixed rows -21 to -34% (bare bench) | the shared job window is in use; the kernels are the INT3 format's own | done where it applies |
| Draft experts on the CPU team: `ES_ENABLE_DRAFT_CPU_EXPERTS`, `ES_DRAFT_RESIDENT_PATH` | DSpark's draft: top 32 experts per stage on GPU, 96 on CPU | not applicable: EAGLE's MTP layers are small and on the GPU | no |

### 4.3 Copy path and decode graph

| Item and toggles | Recorded effect on DSV4.1 | MiMo INT3 today | To move it over |
|---|---|---|---|
| Breakable decode graph: `--cuda-graph-backend-decode breakable --cuda-graph-bs-decode 1 --cuda-graph-max-bs-decode 1`, prefill graph disabled | the base of the recipe | none; 2.63 ms of host work per layer between native calls | a graph break around the INT3 call (FusedMoE's is at `layers/moe/fused_moe_triton/layer.py:1599`); `SGLANG_ENABLE_MIMO_HOST_INPUT_EMBEDDING` needs graphs off today; the grouped offloader's hooks and EAGLE's verify must survive capture |
| Gather and route plan inside the graph: `ES_ENABLE_GRAPH_GATHER=1`, `ES_ENABLE_FUSED_PLAN=1`, `ES_GRAPH_GATHER_VICTIM_LANES=8`, `SGLANG_RAGGED_VERIFY_MODE=static` | the verify runs in the graph with a lane per route | absent | comes with the hot cache |
| Copy engine for RAM-hit rows: `ES_COPY_MODE=copy_engine`, `CUDA_MODULE_LOADING=EAGER`, `ES_ENABLE_SM_SMALL_COPIES=1` | 112.4 vs 119.3 ms/token against the SM copy kernel | absent | comes with the hot cache |
| No host nodes in the graph: `SGLANG_DSV41_ENABLE_ENGRAM_DEVICE_WAIT=1`, `SGLANG_DSV41_ENGRAM_VERIFY_IN_GRAPH` | byte-identical; removes about 8 ms of break gaps per verify | not applicable (Engram is a DeepSeek layer) | the device post and wait pattern is the model to copy if the INT3 call is ever kept inside the graph |
| Shared expert on a side stream: `SGLANG_DSV41_ENABLE_MOE_SIDE_STREAM` | pending an A/B, off in production | not applicable until copies exist to overlap | no |

### 4.4 Speculative decoding

| Item and toggles | Recorded effect on DSV4.1 | MiMo INT3 today | To move it over |
|---|---|---|---|
| DSpark draft model: `--speculative-algorithm DSPARK --speculative-draft-model-path ... --speculative-dspark-block-size 5` | in production since 2026-10-07 | EAGLE on the 3 MTP layers, at the checkpoint's ceiling | a DSpark draft trained for MiMo and a real `MimoV26Profile.draft_adapter`; a training project, not a port |
| Confidence-head verify cut: `SGLANG_DSPARK_CONFIDENCE_CUT=1`, `..._SAMPLED=1`, `..._DRAFT_COST=1`, `..._REFIT_INTERVAL=0`, `..._LIVE_FIT_INTERVAL=32` | 73.14 to 61.6 / 66.3 ms/token; ms per verify 186.2 to 130.4 / 138.2 (DO 3.12) | absent | needs a confidence signal from the MTP layers. MiMo accepts 3.56 of 4 tokens per step, so there is little to cut at these settings |

### 4.5 Memory and host

| Item and toggles | Recorded effect on DSV4.1 | MiMo INT3 today | To move it over |
|---|---|---|---|
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | about 1.5 GB of stranded reserve recovered | set | done |
| `SGLANG_ENABLE_SCHEDULER_MLOCK=1` | CPU teams' major faults 11,877 to 20-250 a run (DO 3.4) | not set, never tried | flag only (`managers/scheduler.py:6378`); try once, under the 270 GB cap |
| `--language-model-only` | frees the vision tower's VRAM | set | done |
| `--weight-loader-drop-cache-after-load` | drops the shards' page cache after load | not set | flag only; not checked against the hybrid INT3 loader |
| HiCache on node 1: `--enable-hierarchical-cache ...`, `SGLANG_HICACHE_HOST_NUMA_NODE=1` | node 0's load-time swap 11.6 GiB to 5 MB | radix cache disabled in the bench launch | a serving recipe decides; not a decode-speed item |
| Core roles (`arm_env.py`: server, experts, RAM thread, copy thread, free cores) | fixed layout, measured | server and experts on socket 1 only; the expert team pinned to 28-51 | a MiMo recipe module in the repo (4.7) |

### 4.6 Prefill and time to first token

| Item and toggles | Recorded effect on DSV4.1 | MiMo INT3 today | To move it over |
|---|---|---|---|
| Layer-major prefill: `SGLANG_LAYER_MAJOR_PREFILL_MIN_TOKENS=8192`, `SGLANG_ENABLE_LAYER_MAJOR_PREFILL_DSPARK=1`, `SGLANG_LAYER_MAJOR_EXPERT_RESIDENCY_ROWS=360` | 32k TTFT 157 to 177 s down to 74 to 92 s | grouped prefill loads each expert once per layer per batch; launch context is 4,096 | the mechanism is in `python/sglang/srt/layer_major/` and the scheduler; the adapter (`models/deepseek_v4_layer_major.py`) and the launch gate (`arg_groups/deepseek_v4_hook.py`) are DeepSeek's. MiMo needs its own adapter |
| Startup warm-ups: `--warmups dsv41_prefill_shapes,dsv41_decode_paths` | first long request no longer loads kernels mid-serving | `--skip-server-warmup`; first prompt 17.9 s | a MiMo warm-up; note the launch's own `/end_startup_warmup` POST is refused in 4 of 6 runs |
| FlashMLA, indexer and Engram settings (`SGLANG_SM120_*`, `SGLANG_DSV41_TORCH_PREFILL_INDEXER*`, `SGLANG_DSV41_ENGRAM_*`) | VRAM and TTFT wins | not applicable | no: DeepSeek attention and embedding code |

### 4.7 What is missing around the code

- **MiMo has no recipe in the repo.** DSV4.1's launch is `benchmarks/dsv41_baseline/arm_env.py` plus `launch_prod.sh`.
  MiMo's is two shell scripts outside any repo, `divix01:/mnt/nvme4/mimo-reap/int3-perf-v1/serve_decode.sh` and
  `run_config.sh`. A port should start by giving MiMo a recipe module with the same shape.
- **The launch gate has not been run for this combination.** Nobody has started the INT3 checkpoint with
  `SGLANG_EXPERT_STREAM_ENABLE=1`, so it is not known whether the launch is refused or the setting is ignored.
  `.claude/rules/divix01-run-protocol.md` ("The launch gate can validate the wrong format and pass") describes how a
  gate run can pass against the wrong format; assert the resolved requirements.

## 5. Flags to move over

**Settable on the MiMo launch now, no code:**

| Flag | State | Note |
|---|---|---|
| `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | already set | |
| `--language-model-only` | already set | |
| `SGLANG_ENABLE_SCHEDULER_MLOCK=1` | to try | watch for the cgroup limit; 243 GiB of slots under 270 GB |
| `--weight-loader-drop-cache-after-load` | to try | relevant if page cache from the 18 non-expert shards crowds the cap |
| drop `--disable-radix-cache` | recipe decision | prefix reuse between requests; affects TTFT, not decode rate |

**Movable only after code exists** (each row of section 4 says what code): the breakable-graph flags; the 75 names in
the five "Expert streaming engine" sections of `python/sglang/srt/environ.py`; the layer-major names.

**Not to move:** `SGLANG_DSV41_ENGRAM_*`, `SGLANG_DSV41_TORCH_PREFILL_INDEXER*`, `SGLANG_SM120_*`,
`SGLANG_OPT_USE_MULTI_STREAM_OVERLAP` (read only in `models/deepseek_v4*.py`), `SGLANG_DSV41_REASONING_EFFORT`,
`--enable-decoder-swa-bounded-replay`, the DeepSeek parsers and warm-ups, `SGLANG_EXL3_*` (EXL3 build and kernel
settings), and `CUDA_MODULE_LOADING=EAGER` (only the copy engine needs it).

## 6. Toggle names

### 6.1 Counts, and the rule for upstream names

`python/sglang/srt/environ.py` holds 43 names with `DSV` in them. Compared with the local `upstream/main` (sgl-project;
its head is dated 2026-10-18, the last upstream merge):

- **30 exist upstream.** Keep them. Renaming an upstream name makes every upstream sync conflict in the registry and at
  each read site, and upstream's own DeepSeek code reads them. They are listed in 6.4.
- **13 were added by this fork.** Six are read by shared code (6.2), seven are DeepSeek model features (6.3).

The 75 engine names were already made generic in F145 (`SGLANG_EXPERT_STREAM_*`), and the DSpark names carry the
algorithm's name, not the model's. What is left is small.

### 6.2 Proposed renames: fork names with a DSV label, read by shared code

All five engine-config names sit in one class, `Dsv41ProfileConfig`
(`python/sglang/srt/layers/moe/expert_engine/config.py:594-626`): the engine reads them, but files them as the DSV4.1
profile's. The registry comment says so too ("The names below are the DSV4.1 profile's").

| Current name | Read by | Proposed name | Why it is shared |
|---|---|---|---|
| `SGLANG_DSV41_RAM_PREFETCH_LEARNED_HEAD` | `expert_engine/config.py`, `kernels/ops/moe/spec_head.py`, `arg_groups/expert_stream_requirements_exl3.py` | `SGLANG_EXPERT_STREAM_RAM_PREFETCH_LEARNED_HEAD` | a path to a head file; the file is per checkpoint, the mechanism is the engine's |
| `SGLANG_DSV41_RAM_PREFETCH_MARGIN_FLOORS` | `expert_engine/config.py`, `layers/moe/ram_prefetch.py`, `expert_stream_requirements_exl3.py` | `SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS` | same; see 6.5 for its default |
| `SGLANG_DSV41_ENABLE_MOE_SIDE_STREAM` | `expert_engine/config.py`, `layers/moe/moe_side_stream.py` (used from `models/deepseek_v2.py`) | `SGLANG_EXPERT_STREAM_ENABLE_MOE_SIDE_STREAM` | overlaps a shared expert with the engine's copies; any model with a shared expert on the engine |
| `SGLANG_DSV41_DISABLE_DSPARK_DRAFT_GRAPH` | `expert_engine/config.py`, `speculative/dspark_components/dspark_graphed_verify.py`, `dspark_worker_v2.py` | `SGLANG_DSPARK_DISABLE_DRAFT_GRAPH` | about a DSpark draft on the engine, whatever the target model |
| `SGLANG_DSV41_DRAFT_TOP_PROB_LOG_PATH` | `expert_engine/config.py`, `speculative/dspark_components/dspark_draft_top_prob_log.py` | `SGLANG_DSPARK_DRAFT_TOP_PROB_LOG_PATH` | a DSpark trace; nothing in it is model-specific |
| `SGLANG_TEST_DSV41_RAM_MISS_FAULT` | `srt/dsv41_config.py` (`Dsv41Config.ram_miss_fault`), `kernels/ops/moe/expert_stream_transport.py` | `SGLANG_TEST_EXPERT_STREAM_RAM_MISS_FAULT` | fault injection in the engine's RAM-miss thread; the engine reads it from the DeepSeek model config |

The two `SGLANG_DSPARK_*` proposals could instead be `SGLANG_EXPERT_STREAM_DISABLE_DRAFT_GRAPH` and
`SGLANG_EXPERT_STREAM_DRAFT_TOP_PROB_LOG_PATH`, which keeps them in the fork-owned namespace (most `SGLANG_DSPARK_*`
names are upstream's). That choice is the owner's.

Two fork toggles have no DSV label but belong in the same round:

| Current name | Read by | Proposed name | What is wrong today |
|---|---|---|---|
| `SGLANG_OPT_HOT_CACHE_CALIBRATE_AT_STARTUP` | `layers/moe/expert_hot_cache.py`, `layers/moe/hot_cache_calibration.py` directly; named in five more files | `SGLANG_EXPERT_STREAM_ENABLE_HOT_CALIBRATION` | filed under "FlashInfer, FlashMLA, and TRT-LLM"; read outside `ExpertStreamConfig`, although the registry says every engine name is read once there |
| `SGLANG_OPT_LANE_HEAD_PATH` | `expert_engine/quant_hook.py`, `service.py`, `layers/moe/lane_head.py` and three more | `SGLANG_EXPERT_STREAM_LANE_HEAD_PATH` | filed under "DeepSeek V4"; an `OPT_` prefix on a path. Parked on master with serving off, so the rename is cheap now |

**Status, 2026-12-09.** The owner signed off both tables and an independent recheck followed. Six names are renamed on
`int3-decode-perf`: the three `SGLANG_EXPERT_STREAM_*` rows of the first table, `SGLANG_TEST_EXPERT_STREAM_RAM_MISS_FAULT`,
and both rows of the second table.

- Each is now a field of `ExpertStreamConfig`, read only there: `prefetch.ram.margin_floors_path`,
  `prefetch.ram.learned_head_path`, `copy.moe_side_stream`, `copy.ram_miss_fault`, `hot_cache.calibrate_at_startup`,
  `residency.lane_head_path`. Types and defaults are unchanged.
- Each old name is in `REMOVED_ENV`, as the F145 names are: a launch that still sets one is refused with the new name.
  An empty value counts as set.
- Production's recipe (`arm_env.prod_dspark_env`) sets three of them, two as empty strings, and moved in the same
  commit. The margin floors keep `""` there: at horizon 2 the launch gate refuses an unset value.
- The side stream is still created only by the DeepSeek MoE layer (`models/deepseek_v2.py`); the rename makes the
  switch the engine's, it does not make another model use it.

The two `SGLANG_DSPARK_*` rows did not get the proposed names. The recheck found what the table did not weigh, and the
owner chose engine names for both the same day:

- `test_every_replacement_is_a_real_env_and_config_field` requires a replacement to carry an engine prefix and to be an
  engine config field. A `SGLANG_DSPARK_*` name is neither, so it would need an alias, a different deprecation path
  from every other rename here.
- F145 put the other DSpark trace path into the `SGLANG_EXPERT_STREAM_TRACE` group
  (`SGLANG_DSPARK_DEBUG_DRAFT_ROUTES_PATH` became `trace.draft_routes_path`). So `SGLANG_DSV41_DRAFT_TOP_PROB_LOG_PATH`
  is now that group's key `draft_top_prob_path` (`trace.draft_top_prob_path`).
- The draft-graph flag acts only on an EXL3 draft (`dspark_graphed_verify.py:39-44`), so it is a format switch more
  than a DSpark one. `SGLANG_DSV41_DISABLE_DSPARK_DRAFT_GRAPH` is now `SGLANG_EXPERT_STREAM_DISABLE_DRAFT_GRAPH`
  (`draft.disable_graph`, default off). The field has the env's sense; before, a positive field (`dspark_draft_graph`)
  was read from the negated env.

Both old names are in `REMOVED_ENV`. `Dsv41ProfileConfig` has no fields left.

The documents followed the same day. `docs/docs/references/environment_variables.mdx` shows the current names
throughout, with the engine's subsections under "MoE Expert Streaming" and a group env's members written as the
variable plus its key. `DSV41_REFERENCE.md` does in "Running the benchmark server" and section 32; its dated sections,
and the dated entries of `DSV_OPTIMIZATION.md`, keep the names in force when they were written, with a note at the top
of each file. Neither reference gained rows for engine names it never listed (the RAM-prefetch family, the draft
names, most trace keys).

### 6.3 Keep: fork names with a DSV label that are DeepSeek model features

| Names | Why they stay |
|---|---|
| `SGLANG_DSV41_ENGRAM_TABLE_DIR`, `..._ENGRAM_RAM_GIB`, `..._ENGRAM_HOST_NODE_CACHE_URING`, `..._ENGRAM_NATIVE_CACHE_GIB`, `SGLANG_DSV41_ENABLE_ENGRAM_DEVICE_WAIT`, `SGLANG_DSV41_ENGRAM_VERIFY_IN_GRAPH` | Engram is DeepSeek V4.1's n-gram embedding; only `models/deepseek_v4*.py` builds it. Two more names of the family are upstream's, so a rename would split it |
| `SGLANG_DSV41_TORCH_PREFILL_INDEXER_SCORE_BUDGET_MB` | the DeepSeek V4.1 attention indexer; pairs with upstream's `SGLANG_DSV41_TORCH_PREFILL_INDEXER` |

One thing to look at while there: `SGLANG_DSV41_ENABLE_ENGRAM_DEVICE_WAIT` is read in the generic graph backend
(`model_executor/runner_backend/breakable_cuda_graph_backend.py` and
`runner_backend_utils/breakable_cuda_graph/breakable_cuda_graph.py`). Framework code reading a model toggle is the
pattern this audit was asked to find; here the fix is a generic property on the backend ("this graph has no host
nodes"), not a new name.

### 6.4 Keep: the 30 upstream names

`SGLANG_NPU_DSV4_DEEPEP_LL_DISPATCH_QUANT_MODE`, `SGLANG_DSV4_FP4_EXPERTS`, `SGLANG_DSV4_FP4_DEQUANT`,
`SGLANG_DSV4_REASONING_EFFORT`, `SGLANG_DSV41_REASONING_EFFORT`, `SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE`,
`SGLANG_DSV4_KV_LAYOUT`, `SGLANG_DSV4_COMPRESSED_KV_LAYOUT`, `SGLANG_DSV4_UNIFIED_KV_FP8`, `SGLANG_DSV4_DENSE_MXSCALE`,
`SGLANG_DSV4_DENSE_MXSCALE_SHAPES`, `SGLANG_DSV4_FLYDSL_DECODE`, `SGLANG_DSV4_FLYDSL_DECODE_SOURCE`,
`SGLANG_DSV4_FLYDSL_DECODE_H128`, `SGLANG_DSV4_FP8_DECODE_SPLIT_MODEL`, `SGLANG_DSV4_FP8_DECODE_SPLIT_CTX`,
`SGLANG_DSV4_FP8_HCA_PERSIST`, `SGLANG_DSV4_FP8_HCA_PERSIST_MIN_ROWS`, `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`,
`SGLANG_OPT_DSV41_MEGA_MHC_PREFILL`, `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT`, `SGLANG_OPT_DSV4_NONPAGED_INDEXER`,
`SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS`, `SGLANG_DSV4_COMPRESS_STATE_DTYPE`,
`SGLANG_DSV41_TORCH_PREFILL_INDEXER`, `SGLANG_OPT_DSV41_BF16_INDEX_LOGITS`, `SGLANG_HIP_DSV4_C4_INDEXER_ROWGROUP`,
`SGLANG_HIP_DSV41_INDEX_K_PAGE8`, `SGLANG_DSV41_FUSED_WO_A`, `SGLANG_ENABLE_PCG_DSV2_DUAL_STREAM`.

A few of these are read from files with generic names (`SGLANG_DSV4_COMPRESS_STATE_DTYPE` in
`mem_cache/kv_cache_configurator.py` and `model_executor/pool_configurator.py`, `SGLANG_DSV4_UNIFIED_KV_FP8` in
`disaggregation/common/conn.py`). They configure DeepSeek's KV pools from there and are upstream's to rename.

### 6.5 Labels that are not toggle names

- **`Dsv41ProfileConfig` in the engine config.** Done with 6.2: its five fields are `ExpertStreamConfig` fields, the
  class is empty (as `MimoV26ProfileConfig` is), and `Dsv41Config.ram_miss_fault` is `copy.ram_miss_fault`.
- **A DSV4.1-fitted default hides behind a generic scorer.** With the GPU prefetch scorer and no floors file set,
  `margin_floors_path` (`layers/moe/ram_prefetch.py:222`) falls back to `layers/moe/ram_prefetch_margin_floors.json`,
  which was fitted on DSV4.1 routes. A MiMo launch with RAM prefetch would use it silently. The default should come
  from the model profile.
- **The layer-major names are generic but filed under "DeepSeek V4"** in the registry
  (`SGLANG_LAYER_MAJOR_PREFILL_MIN_TOKENS`, `SGLANG_ENABLE_LAYER_MAJOR_PREFILL_DSPARK`,
  `SGLANG_LAYER_MAJOR_EXPERT_RESIDENCY_ROWS`, `..._RESIDENCY_LEND`, `SGLANG_LAYER_MAJOR_STATE_NUMA_NODE`). No rename;
  give them their own section. `SGLANG_ENABLE_LAYER_MAJOR_PREFILL_DSPARK` names an algorithm, not a model, and is fine.
- **Engine test fixtures named for the model:** `python/sglang/test/dsv41_ram_miss_fixtures.py`,
  `dsv41_ram_prefetch_fixtures.py`, `dsv41_fake_exl3.py`, `dsv41_chain_sim.py`. `run_host_script`, `spawn_child` and
  `warm_host_modules` live in the first one and serve any engine test. Renaming them touches `.claude/rules/` and many
  tests; low priority.
- **Retired names still in documents.** `SGLANG_DSV41_CPU_EXPERTS` appears in 23 documents, `..._CPU_EXPERTS_CORES` in
  8. They were removed in F145; `expert_engine/removed_env.describe` gives each one's replacement.
- **Correct as they are:** `expert_engine/profiles/dsv41.py`, `srt/dsv41_config.py` (once `ram_miss_fault` leaves it),
  `benchmarks/dsv41_baseline/`, `test/manual/dsv41/`, the `dsv41_*` warm-ups, the DeepSeek chat parsers, and names
  starting `SGLANG_CPU_EXPERTS_` in C++ (compile-time macros, not environment variables).
- **The MiMo side has the mirror image.** `SGLANG_ENABLE_MIMO_HOST_INPUT_EMBEDDING` is a general idea (the input
  embedding table kept in host RAM) with a model label. It is implemented in `mimo_v2.py` only, so the label is honest
  today.

### 6.6 How a rename is done here

F145 set the precedent for engine names, and it is stricter than an alias:

- The old name goes into `REMOVED_ENV` in `python/sglang/srt/layers/moe/expert_engine/removed_env.py`. A launch with a
  removed name set is refused with a message naming the replacement (`check_removed_env`); nothing reads the old name.
- `translate_env` in the same file converts a saved recipe, and `arm_env.new_names_env` exposes it to the benchmarks.
- `.claude/skills/env-var-conventions/SKILL.md` describes the other mechanism, `EnvBoolWithAlias` with a deprecation
  warning. Use it only for a name outside the engine that someone may still have in a shell profile.

Per name, the change touches: the `Envs` field and its section; the config class that reads it; `REMOVED_ENV`;
`arm_env.py` (`prod_dspark_env` sets both RAM-prefetch names); `arg_groups/expert_stream_requirements_exl3.py`; tests
(3 to 8 files per name); `benchmarks/` and `analysis/` scripts (1 to 4 per name); documents (0 to 7 per name). Production
runs from a checkout that tracks `origin/master` with the recipe in the same repo, so recipe and rename land together;
restarting production is the owner's step.

Order: the owner signs off the table in 6.2 first. F145 required its env merge table before any config code
(`docs/hx/expert-engine-constraints.proposed.md`).

## 7. What MiMo already has on this branch

50 commits over `origin/master`, all on the INT3 CPU path, all bit-exact by test or checksum:

- **Kernel:** per-group FP16 tables in registers, 16 weights decoded per table lookup, one input a weight row at a time,
  fused loops for routes that share an expert.
- **Team and scheduling:** pinned team on `SGLANG_GPTQ_INT3_CORES`, claims of about 0.1 ms, the scheduler thread working
  on the team's first core during a call.
- **Loading:** O_DIRECT reads into aligned buffers, files verified in the background at startup, a startup pass that
  keeps the experts it checks (`SGLANG_ENABLE_GPTQ_INT3_PRELOAD`), a missing expert loading while its call computes the
  others, reloads repacked band by band into huge-page buffers made at startup.
- **VRAM:** the input embedding table in host RAM, each layer's `o_proj` weight through the grouped offloader so its
  copy overlaps the CPU call, MTP drafts bound to the target's embedding and `lm_head` (4.26 to 0.77 GiB each).
- **Result:** a repeated prompt went from 1.27 s/token at the start of the work to 0.19 to 0.23 s/token; mean decode
  over ten prompts is 237.8 ms/token; the first prompt takes 17.9 s.

Launch (bench recipe): `--tp 1 --disable-cuda-graph --skip-server-warmup --disable-overlap-schedule
--disable-radix-cache --cpu-offload-gb 12 --offload-group-size 5 --offload-num-in-group 3 --offload-prefetch-step 2
--context-length 4096 --max-running-requests 1 --max-total-tokens 8192 --speculative-algorithm EAGLE
--enable-multi-layer-eagle --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`, with
240 slots per layer, 24 threads on cores 28-51, `numactl --interleave=0,1`, `SGLANG_ENABLE_MIMO_HOST_INPUT_EMBEDDING=1`
and `SGLANG_ENABLE_GPTQ_INT3_PRELOAD=1`. The two scripts in 4.7 hold the full command.

Open before a merge: the EAGLE quality comparison against the 288-expert reference has no recorded result; the GPU,
expert-stream and EXL3 test groups that build `job_window.hpp` and `kernel.hpp` have not run on this branch; the
grouped-offloader hookup has no unit test.

## 8. Suggested order of work

Gains are estimates from the per-layer budget in section 2, not measurements.

| Step | Why here | Estimated gain | Needs from the owner |
|---|---|---|---|
| 1. A MiMo recipe module in the repo, and a run of the launch gate with the engine on | every later step is measured against it | none | nothing |
| 2. Scheduler mlock, one served run | flag only | unknown, likely small | nothing |
| 3. Offline replay of the saved route traces: a VRAM hot set of 100 and of 530 slots; a prefill admission cap | prices the hot cache and the prefill share before any code | none | nothing |
| 4. Full RAM coverage: 288 slots per layer | removes the loads (about 1.5 ms of the 7.39 ms call); a replay showed 4,099 loads at 240 slots and 1,401 at 270 | up to about 12% | RAM or a higher memory cap |
| 5. Breakable decode graph with the INT3 call as a break | 2.63 ms of 10.7 ms per layer is host work between calls | at most 21% | approval; the host input embedding needs rework |
| 6. A second expert team on socket 0, experts homed per node | the call is bound by one socket's memory bandwidth | about 20 to 30% | socket 0's cooler |
| 7. A GPU kernel for INT3 and engine serving | only if step 3 shows a hit rate worth the VRAM | unknown | approval; possibly the 6 GiB reserve |

Steps 4 to 6 together put a decode layer near 6 ms, about 150 ms/token or 6 to 7 tok/s. Reaching DSV4.1's rate would
take what DSV4.1 has and MiMo's size denies it on this card: most routed experts computed on the GPU.

New features in this repo are planned through hx (brainstorm, plan, run). Steps 4 to 7 are features.

## 9. Constraints and traps

Owner constraints in force during this work:

- Never test against or in production (`dsv41-direct-prod`, port 7867); do not deploy or restart it unless asked.
- Never edit the frozen MiMo artifacts or the export: no requantization, and codes, scales and manifest stay as they are.
- Keep a 6 GiB GPU reserve at runtime (`/mnt/nvme4/mimo-reap/performance-v1/GPU_HOLD.json`): the server may use at most
  26,463 MiB. Other users' jobs share the card; never stop them.
- Socket 0's cooler has failed. All MiMo work runs on socket 1 (cores 28-51, 84-107); cores 52-55 and 108-111 stay free.
- No root steps (cpuidle, MSRs, resctrl). Keep `HF_HUB_OFFLINE=1`.

Measurement traps, each paid for once already:

- Socket 0 near 100 C clamps both sockets to about 1,000 MHz. A prompt or bench run with a clamped clock sample has no
  valid timing; `run_config.sh` invalidates a prompt on any 5-second sample under 1,500 MHz.
- `serve_decode.sh` takes `cc-gpu.lock` itself. Wrapping `run_config.sh` in another `flock` on that file deadlocks.
- A kernel bench does not reproduce the server's memory pressure. Only a server run checks the first prompt.
- The repack pool shares the team's physical cores: many short tasks slow the computing call more than a few long ones.
- A float32 to bf16 cast on the GPU differs from the host's for NaN bit patterns; never move that cast in a bit-exact
  path.
- A kernel table from a graph-mode Nsight trace leaves out the graph body (`CLAUDE.md`, "Nsight Systems traces"); that
  matters as soon as MiMo decodes inside a graph.

## 10. Not verified

- Whether a MiMo INT3 launch with `SGLANG_EXPERT_STREAM_ENABLE=1` is refused or ignores the setting.
- Whether the INT3 team runs with a keep-warm window.
- The read sites of the 30 upstream names beyond the file lists from the scan; nobody read their code for this audit.
- The 20 tok/s figure for DSV4.1 against a run directory.
- Every gain in section 8.
- MiMo's cookbook page (`docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx`) was not compared with the bench launch;
  a serving recipe starts from that page (`.claude/rules/cookbook-first.md`).

## 11. Sources

- Recipe and evidence: `benchmarks/dsv41_baseline/arm_env.py`; `DSV_OPTIMIZATION.md` (3.1 to 3.17);
  `DSV41_REFERENCE.md`.
- Registry: `python/sglang/srt/environ.py`. The name tables come from a scan of every `SGLANG_*` name in the tracked
  tree (`git grep`) joined to the registry's fields and sections, and split by whether the name occurs in
  `git show upstream/main:python/sglang/srt/environ.py`.
- MiMo runs: `divix01:/mnt/nvme4/mimo-reap/int3-perf-v1/` (`logs/serve-s1eaglebandtask.log`, `run_config.sh`,
  `serve_decode.sh`, and the session notes `hindsight-pending-part10.md`). Budget and prompt figures are the
  `s1eaglebandtask` run at `3f95b2627d`.
- Earlier MiMo handoff: `divix01:/mnt/nvme4/mimo-reap/performance-v1/HANDOFF.md`.
