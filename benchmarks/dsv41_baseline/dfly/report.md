# DFly2 on DeepSeek V4.1 Flash: experimental delivery report (F220)

**Result: the accept-length gate failed, so the work stops here (C6).** At
production sampling DFLY commits 3.13 tokens per verify and production's DSPARK
recipe 3.49, on the same prompts and commit. No served A/B was run and none is
admitted. Recommendation: do not replace DSPARK with DFly2 on this target.
Production is not authorized to change, and neither is moving draft experts
into the expert engine's tiers.

**Follow-up, 2026-12-25 (F222, an exploration the owner reopened).** The draft
experts were converted to EXL3 at 4 bpw and served through DSPARK's draft
machinery. On 224 held-out turns of coding-heavy traffic at production
sampling: FP4 experts 2.62 tokens per verify, EXL3 experts all on the GPU
2.60, EXL3 with a GPU resident set and CPU experts 2.59, DSPARK 3.19. The
conversion and the resident set cost no measurable accept length and let the
drafter launch at production's victim lanes with 846 hot-cache slots (DSPARK
978); the gap to DSPARK is the drafter's own. The recommendation above
stands. See "EXL3 draft experts: capture and conversion".

## Served measurement, 2026-12-24

Both arms ran on divix01 at commit `c88bba9aeb`, from
`/data/models/slang/nvfp4-work/wt-dfly2-serve`, with the commands in the
[README](README.md). Run directories are under
`/data/models/slang/nvfp4-work/dfly-ab/20261224/`.

| | DFLY (`bringup-dfly-5`) | DSPARK (`dspark-1`) |
|---|---|---|
| Launch | `arm.py DFLY --hot-gpu-mb 6144 --victim-lanes 4` | `arm.py DSPARK` |
| Launch gate, expert format | passed, EXL3 | passed, EXL3 |
| KV pool | 409,600 tokens | 409,600 tokens |
| Hot cache after calibration | 482 slots | 985 slots |
| Smoke, greedy and 0.6 / 0.95 | passed (`smoke-20261224-200544.json`) | passed (`smoke-20261224-203528.json`) |
| Accept length, greedy, pooled | 3.52 (4,599 tokens / 1,305 verifies) | 3.58 (4,599 / 1,286) |
| Accept length, sampled, pooled | **3.13** (4,599 / 1,467) | **3.49** (4,599 / 1,316) |
| Report | `acceptance-20261224-202000.json` | `acceptance-20261224-204255.json` (carries the gate: `failed`) |

Accept length by prompt (greedy / sampled):

| Prompt | DFLY | DSPARK |
|---|---|---|
| memo | 3.14 / 3.21 | 3.28 / 3.52 |
| code | 3.82 / 3.02 | 4.39 / 4.09 |
| long_context | 3.69 / 3.19 | 3.26 / 3.04 |

DFLY is ahead only on the long-context prompt. Each cell is three repeats of
512 tokens, so the per-prompt numbers are small samples; the pooled sampled gap
(0.36 tokens per verify over about 1,400 verifies an arm) is not.

What the measurement does not show:

- No timing. DFLY's draft ran eagerly (milestone 1). The server log's decode
  throughput lines average 11.8 tokens/s for DFLY and 23.8 for DSPARK; these
  are untimed, single-request log lines, not an A/B.
- No gsm8k run. The gate failed first, and DFLY's verify is DSPARK's unchanged.
- The model card reports DFly2 above DSpark (4.12 / 3.88 against 3.81 / 3.51 at
  T = 0 / 1, thinking off) on the full-precision target. This target is EXL3 at
  2.9 bpw, and production's DSPARK sampled path carries tuning DFLY has none of.

### Memory: the drafter does not fit beside production's hot cache

The drafter holds 8.24 GiB on the GPU (6.7 GiB of it the 384 packed FP4
experts and their scales); DSPARK's draft holds 2.25 GiB. The difference comes out of the
target's hot expert cache: 482 slots against 985. The hot cache refuses a layer
with fewer than twice its victim lanes, and production's 8 lanes need 640 slots
over 40 layers, so a production-shaped DFLY launch is refused (attempts 1 and
2). The measured arm ran with 4 victim lanes, which is not production's recipe.
C1's "otherwise the production DSV4.1 settings" therefore holds for every
setting but this one.

### Bring-up attempts

Failed attempts are kept on disk beside the passing run.

| Run | Outcome |
|---|---|
| `bringup-dfly-1` | refused: 6,144 MiB gives layer 0 14 slots, 16 required |
| `bringup-dfly-2` | refused: 7,040 MiB leaves layer 18 with 0 slots |
| `bringup-dfly-3` | 4 victim lanes; KV pin held; first decode raised `IndexError` in `DFlyRequestState.claim` (table sized `size`, request rows run 1..size); the calibration failed on a full hidden-state capture |
| `bringup-dfly-4` | both fixed; the prefill warm-up's grammar request was refused and ended the launch |
| `bringup-dfly-5` | healthy; smoke and acceptance passed |

Each defect was fixed with a test that failed first: `test_worker.py`
(`test_a_request_on_the_pools_last_row_decodes`),
`test_hot_cache_calibration.py`
(`test_the_dummy_prefill_captures_hidden_states_only_when_the_real_prefill_does`)
and `test_dsv41_warmups.py`
(`test_prefill_shapes_send_no_grammar_request_to_a_dfly_server`).

Records: [evidence manifest](evidence-manifest.json),
[capability sites](capability-sites.json),
[regression selection](regression-selection.json).

## Routing skew of the draft's experts, 2026-12-24

Question: would a static per-layer set of draft experts on the GPU, with the
rest computed on the CPU as DSPARK's draft does (`DSV41_REFERENCE.md` §33.4),
cover enough of DFly2's routing?

Run `routes-dfly-1` at `7469360f48`: `arm.py DFLY --hot-gpu-mb 6144
--victim-lanes 4 --draft-routes-path <run>/routes.jsonl`, then 19 prompts one
at a time at temperature 0.6 / top-p 0.95, 256 tokens each: the three
acceptance prompts, 8 `convfinqa` validation sessions and 8 `financebench`
holdout sessions. 1,457 draft steps, 26,226 routed picks a layer; warm-up
steps dropped. The client and the analysis are kept beside the run
(`routes_probe_client.py`, `routes_skew.py`). "Held out" picks the set on 18
prompts and scores the 19th, pooled. DSPARK's row is its 2026-10-02 probe
(352 steps, in-sample only).

Share of routed picks inside a top-N set:

| Layer | Distinct experts used | Top-16 | Top-32 | Top-32 held out | Top-48 | Top-64 |
|---|---|---|---|---|---|---|
| DFLY 0 | 110 | 0.734 | 0.887 | 0.858 | 0.952 | 0.982 |
| DFLY 1 | 117 | 0.583 | 0.765 | 0.727 | 0.872 | 0.944 |
| DFLY 2 | 76 | 0.953 | 0.987 | 0.980 | 0.997 | 0.999 |
| DSPARK 0 | 98 | 0.615 | 0.828 | | 0.924 | 0.973 |
| DSPARK 1 | 60 | 0.839 | 0.961 | | 0.996 | 1.000 |
| DSPARK 2 | 40 | 0.964 | 0.998 | | 1.000 | 1.000 |

CPU work a draft step would need, priced at the DSPARK probe's 0.518 ms per
weight pass (in-sample sets; a prediction, not a measurement):

| Resident experts per layer | Picks on the GPU | CPU ms per step, mean / p90 |
|---|---|---|
| DSPARK 32 / 32 / 32 | 0.929 | 1.45 / 2.59 |
| DFLY 32 / 32 / 32 | 0.880 | 2.50 / 5.18 |
| DFLY 32 / 48 / 16 | 0.904 | 2.08 / 4.66 |
| DFLY 48 / 48 / 16 | 0.926 | 1.59 / 3.63 |
| DFLY 48 / 64 / 16 | 0.950 | 1.12 / 2.59 |

DFly2's routing is skewed enough for a resident set, less so than DSPARK's:
layer 2 is concentrated, layer 1 is flat. An uneven 48 / 48 / 16 split (112
experts, 16 more than DSPARK keeps) matches DSPARK's share on the GPU.

The set depends on the traffic it is chosen from. A top-32 set chosen from the
16 finance sessions covers 0.59 (layer 0), 0.40 (layer 1) and 0.96 (layer 2) of
the picks on the three acceptance prompts.

## EXL3 conversion spike, 2026-12-25

Question: can exllamav3's quantiser convert one draft expert matrix at a time,
without a DFly2 architecture in its converter, into tensors this repo's EXL3
loaders read?

- The quantiser is a private build on divix01:
  `/data/models/slang/nvfp4-work/dfly-exl3/exllamav3`, a local clone of
  `/data/models/exllamav3` at `d3739fd` (v1.5.3) with its extension built for
  the serving environment (`CUDA_HOME=/usr/local/cuda
  /data/models/slang/.venv-upstream/bin/python setup.py build_ext --inplace`).
  The shared checkout's extension does not import under either serving
  environment (undefined torch symbols) and was left as it is. Import it with
  that directory on `PYTHONPATH`; it is not installed into any environment.
- One call per matrix:
  `quantize_exl3(weight, H_data, quant_args, return_weight_q)` with `weight`
  float32 `(in_features, out_features)` on the GPU, `H_data = {"H": x^T x,
  "first_key", "count": rows, "finalized": False, "num_total", "inf_nan":
  zeros(2, long), "device"}` and `quant_args = {"seed", "K": 4, "devices": [0],
  "device_ratios": None, "apply_out_scales": True, "mul1": True}`. It returns
  the decoded weight, the proxy error and the tensors `suh`, `svh`, `trellis`,
  `mul1`.
- Layer 0, expert 0 of the released drafter, stand-in activations (random
  rows with a decaying spectrum; `exl3_quant_spike.py` beside the build, output
  `spike-2.json`):

| Matrix | Rows | Proxy error | Weight error | Output error | Seconds |
|---|---|---|---|---|---|
| w1 | 512 / 20,000 | 0.0007 / 0.0042 | 8.0% / 6.8% | 2.5% / 6.4% | 0.5 |
| w3 | 512 / 20,000 | 0.0007 / 0.0042 | 8.0% / 6.9% | 2.5% / 6.4% | 0.5 |
| w2 | 512 / 20,000 | 0.0014 / 0.0043 | 8.6% / 6.8% | 3.6% / 6.6% | 0.3 |

- For all three matrices the output tensors have the shapes and types of a
  DSPARK draft expert in the served checkpoint (`mtp.0.ffn.experts.0.*`):
  `suh` and `svh` float16 of the input and output width, `trellis` int16
  `[320, 144, 64]` (w1, w3) and `[144, 320, 64]` (w2), and the same `mul1`
  value. 1,152 matrices at this rate take about ten minutes.
- The errors are relative Frobenius norms against the decoded FP4 weight, on
  stand-in data: they say the route works, not what the conversion costs.
- A trap: the released checkpoint stores expert weights as `I8` and scales as
  `F8_E8M0`. Read both as raw bytes (as `dfly_loader` does); a typed read of the
  scales decodes every weight to zero, and the quantiser then fails in its
  scale refit with "the input matrix is singular".

## EXL3 draft experts: capture and conversion, 2026-12-25

The owner reopened DFly2 as an exploration (F222): convert the draft experts
to EXL3 at 4 bpw, serve them through DSPARK's draft machinery, and measure
what that costs in accept length on coding traffic, which is most of
production's. hx could not plan F222, so the work was done directly, test
first, on `dfly2-exl3`.

### Capture (`capture-dfly-1`)

`arm.py DFLY --hot-gpu-mb 6144 --victim-lanes 4 --draft-inputs-dir
/data/models/slang/nvfp4-work/dfly-exl3/inputs-1` at `fbd60d7041`, replayed
with `corpus_replay.py --splits A,B,C` (temperature 0.6 / top-p 0.95, 128 new
tokens, prompts capped at 8,192 tokens) over the public calibration corpus
`/mnt/nvme4/nvfp4-work/razor1214/fit3m/data2`. Each assistant turn of a
history is one request whose prompt is the history up to that turn. The dev
split was held back for the measurements below.

- 732 requests (A 236, B 230, C 266), 2,595,871 prompt tokens, 11,146 s of
  requests; client exit 0, no traceback in the server log.
- 130,356 input rows and routed expert ids per draft layer. 204 of them are
  the launch's warm-up requests and belong to no record; they were left in
  the calibration set.
- Recording keeps the draft on the eager torch path, so this run's accept
  length is the FP4 drafter without the kernel or the graph:

| Domain | Requests | Committed tokens | Verifies | Accept length |
|---|---|---|---|---|
| all | 732 | 56,338 | 21,077 | 2.67 |
| tools | 288 | 29,479 | 11,926 | 2.47 |
| code | 62 | 7,874 | 3,302 | 2.38 |
| long | 73 | 5,080 | 1,590 | 3.19 |
| repo | 309 | 13,905 | 4,259 | 3.26 |

### Conversion (`converted-1`)

`convert_experts.py --draft-dir /mnt/nvme0/dsv41-1214/dfly2-b6 --inputs-dir
.../inputs-1 --out-dir /data/models/slang/nvfp4-work/dfly-exl3/converted-1
--exllamav3-dir .../dfly-exl3/exllamav3` at `77d97092f2`, on the GPU, 591 s
for the three layers. For each expert it builds the two Hessians from the
rows routed to it (the layer input for `w1` and `w3`, the gated activation of
the FP4 expert for `w2`) and quantises the three matrices at 4 bpw.

| Layer | Experts with no rows | Rows per expert, median / max | Under 5,120 rows | Output error, median / p90 / max | Weight error, median (w1, w2) |
|---|---|---|---|---|---|
| 0 | 6 | 759 / 83,445 | 116 | 2.4% / 4.3% / 5.1% | 8.0%, 8.7% |
| 1 | 3 | 1,892 / 27,071 | 104 | 3.4% / 4.7% / 5.6% | 8.5%, 9.2% |
| 2 | 26 | 75 / 111,520 | 124 | 1.2% / 3.6% / 5.7% | 6.9%, 7.2% |

- Output error is the relative error of the converted expert's output against
  the FP4 expert's, on up to 4,096 of the rows it was calibrated on. It is
  in-sample: the accept length below is the held-out measure.
- The 35 experts no request routed to were quantised without calibration data
  (the quantiser's fallback). Most experts have fewer rows than the hidden
  width, so their Hessians are rank deficient and rest on the quantiser's
  regulariser.
- `build_exl3_expert_layout` reads the directory: 3 layers, 128 experts,
  17,739,276 bytes an expert, the tensor shapes of a DSPARK draft expert.
  The per-expert numbers are in `converted-1/conversion-report.json`.

### Accept length on the dev histories

Each arm was served from `wt-dfly2-serve` and measured with
`corpus_replay.py --splits dev` (224 turns of 63 histories, 768,571 prompt
tokens, temperature 0.6 / top-p 0.95, 128 new tokens, one request at a time).
Run directories and records are under
`/data/models/slang/nvfp4-work/dfly-ab/20261225/`. Every arm: client exit 0, no
traceback, KV pool 409,600 tokens; both DFLY arms logged their draft graph as
captured.

| | FP4 experts (`dev-fp4-1`) | EXL3 experts, all on the GPU (`dev-exl3-1`) | DSPARK (`dev-dspark-1`) |
|---|---|---|---|
| Launch (`arm.py`) | `DFLY --hot-gpu-mb 6144 --victim-lanes 4` | the same, `--expert-path .../converted-1` | `DSPARK` |
| Commit | `77d97092f2` | `77d97092f2` | `77d97092f2` |
| Drafter weights on the GPU (server log) | 8.24 GB | 7.86 GB | |
| Hot cache after calibration | 469 slots | 524 slots | 978 slots |
| Accept length, all 224 turns | 2.62 (20,027 / 7,656) | **2.60** (20,468 / 7,870) | 3.19 (20,425 / 6,413) |
| Accept length, tools + code + repo + long (164 turns) | 2.79 | 2.79 | 3.16 |
| Accept length, math + science + research_qa (60 turns) | 2.32 | 2.27 | 3.24 |
| Sum of request seconds | 3,539 | 3,513 | 2,733 |

By domain (FP4 / EXL3 / DSPARK): tools 2.52 / 2.60 / 3.17, long 2.95 / 2.84 /
3.07, code 2.39 / 2.52 / 2.54, repo 3.32 / 3.32 / 3.63, math 2.64 / 2.57 /
2.60, science 2.35 / 2.48 / 2.39, research_qa 2.24 / 2.15 / 3.89.

- **The conversion costs no measurable accept length.** The EXL3 arm commits
  99.4% of the FP4 arm's tokens per verify (2.601 against 2.616); the owner's
  floor was 80% (2.09). The per-domain differences go both ways and are the
  size of the sampling noise between two runs of the same arm.
- **DFly2 stays behind DSPARK on this traffic**: 82% of its accept length over
  all turns, 88% on the four coding domains, and 58% on `research_qa`.
- The dev split holds three domains the calibration splits do not (math,
  science, research_qa), so 60 of the 224 turns are out of the calibration
  set's domains. The EXL3 arm loses 2% to FP4 there and nothing on the rest.
- Request seconds include prefill and each arm's own hot-cache size; they are
  not a timed A/B. A CPU analysis job of this work overlapped the first minutes of
  `dev-fp4-1` (until about 05:44), which may have slowed its early requests.
- All-GPU EXL3 experts barely shrink the drafter, so both DFLY arms still ran
  with 4 victim lanes and a 6,144 MiB hot cache, which is not production's
  recipe.

### Resident set on the GPU, the other experts on the CPU

The resident set keeps, in each layer, the fewest experts that get 0.93 of the
capture's routed picks (the share DSPARK's production set reached):
`resident_set.py .../inputs-1 .../dfly-exl3/resident-093.json --gpu-share
0.93` gives 53 / 78 / 16 experts (147 of 384, 0.931 of all picks), so 75 / 50
/ 112 run on DSPARK's draft CPU engine. The shares are in-sample; no dev
routes were recorded to score the set held out.

| Run | Launch (`arm.py`, at `7711e8fb96`) | Outcome |
|---|---|---|
| `dev-tiered-1` | `DFLY --expert-path .../converted-1 --draft-resident-path .../resident-093.json` | refused before serving: "Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.8623" (minimum viable 0.8678). The drafter holds 3.94 GB against DSPARK's 2.25 GB, beside production's 12,623 MiB hot cache |
| `dev-tiered-2` | the same with `--hot-gpu-mb 10752` | healthy; replayed the dev split, client exit 0, no traceback |

`dev-tiered-2` ran production's 8 victim lanes
(`SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES=8`) and its draft CPU
experts setting; the hot-cache size is the one departure from production's
recipe.

| | `dev-tiered-2` | For comparison |
|---|---|---|
| KV pool | 409,600 tokens | the pin, held |
| Drafter weights on the GPU | 3.94 GB | FP4 8.24, EXL3 all on the GPU 7.86, DSPARK 2.25 |
| Hot cache after calibration | 846 slots (873 before) | FP4 469, EXL3 all on the GPU 524, DSPARK 978 |
| Draft graph | captured, CPU experts on | |
| Accept length, all 224 turns | **2.59** (20,249 / 7,810) | FP4 2.62, EXL3 all on the GPU 2.60, DSPARK 3.19 |
| Accept length, four coding domains | 2.74 | 2.79, 2.79, 3.16 |
| Accept length, math + science + research_qa | 2.32 | 2.32, 2.27, 3.24 |
| Sum of request seconds | 3,261 | 3,539, 3,513, 2,733 |

By domain: tools 2.58, long 2.82, code 2.41, repo 3.15, math 2.60, science
2.72, research_qa 2.17.

- The tiered drafter keeps the accept length: 99.1% of the FP4 arm's, inside
  the same sampling noise as the all-GPU EXL3 arm.
- It fits at production's victim lanes with 86% of DSPARK's hot-cache slots,
  where the FP4 drafter is refused and gets half.
- Its request seconds are 7% below the all-GPU arms' and 19% above DSPARK's,
  with the caveats above: no timed A/B has been run, and the CPU share's cost
  per draft step was not measured.
- The CPU share ran on the kernel with the SiLU fault recorded under "Shared
  EXL3 CPU kernel" below. The drafter's recorded gates stay above -13, far
  from the -88.7 that triggers it.

### What this leaves

DFly2's memory problem on this card is solved by the conversion and the
resident set; its accept length is not. At production sampling on coding
traffic it commits 2.6 to 2.8 tokens per verify against DSPARK's 3.2,
whichever way its experts are stored. The owner's 80% floor compared the EXL3
drafter with the FP4 one and is met (99%); against DSPARK the drafter itself
reaches 82%.

## Blockers

- No hx check receipt id is linked. hx's final gate for F220 did not finish:
  its registration-lint lane fails on the base too, and task T41 (one more GPU
  test in `test_dfly_capture_gpu.py`, not on this branch) is waiting in hx. The
  manifest's component, GPU and regression entries therefore stay `pending`;
  the hand-run counts are under "Test selections" below.

The served proofs are owner-started; the [README](README.md) in this directory
has the commands. The DFly2 section of `DeepSeek-V4_1.mdx` (section 3.7, C8)
records the measured result.

## Results

| Proof | Criterion | State |
|---|---|---|
| Component tests (CPU) | C2, C3 | pending receipt |
| Context parity, graph capture, real load, finite step (GPU) | C1, C3, C4 | pending receipt |
| Existing tests, branch against `cd42e9b091` | C7 | pending receipt |
| Launch and smoke, greedy and temperature 0.6 / top-p 0.95 | C1 | passed with 4 victim lanes; refused with production's 8 (see Memory) |
| Accept length, DFLY and DSPARK | C5 | measured: 3.52 / 3.13 against 3.58 / 3.49 (greedy / sampled) |
| gsm8k, 200 examples | S§2 | not run: the gate failed first |
| Served A/B against `-prod` | C6 | not admitted: the accept-length gate failed |
| Unchanged production | C7 | static search only; diff and checkout check pending |

The accept-length gate is **negative**. The packed FP4 kernel, the draft CUDA
graph and the timed arm were gated on it and were not part of F220. The kernel
and the graph were written afterwards on `dfly2-opt`; "Draft step, offline"
below has their offline timing. The served measurement above ran without them,
and no served run has been made with them.

## Draft step, offline, 2026-12-25

One `draft_block` (six tokens per sequence) of the released drafter with the
target's embedding and EXL3 LM head, at commit `75060b69a7` on divix01's
RTX 5090. No server and no target backbone ran.

```bash
cd /data/models/slang/nvfp4-work/wt-dfly2-opt
export PYTHONPATH=$PWD/python OMP_NUM_THREADS=8
flock /data/models/slang/nvfp4-work/cc-gpu.lock taskset -c 0-27,56-83 \
  /data/models/slang/.venv-upstream/bin/python benchmarks/dsv41_baseline/dfly/draft_step.py \
  --out /data/models/slang/nvfp4-work/dfly-opt/draft-step-20261225-5.json
```

Median ms over 200 steps after 20 warm-up steps, as run 5 / run 6 (the same
command, `-6.json`):

| Batch, routing | Eager torch experts | Packed kernel, no graph | Packed kernel in the graph |
|---|---|---|---|
| 1, router | 54.74 / 62.67 | 28.27 / 32.72 | **7.66 / 7.73** |
| 1, spread | 54.48 / 63.44 | 27.70 / 33.48 | **7.66 / 7.73** |
| 8, router | 136.45 / 143.94 | 28.61 / 31.19 | **9.97 / 10.01** |
| 8, spread | 140.36 / 136.64 | 31.52 / 29.17 | **10.01 / 9.97** |

- "router" is the drafter's own choice of experts for random inputs; "spread"
  renumbers its experts at every step. The spread runs read all 384 resident
  experts (6.72 GiB), the router runs 297 (batch 1) and 347 (batch 8). A step
  reads about 26 and 107 distinct experts, 0.49 and 2.0 GB, against 96 MiB of L2.
- The two eager arms are host-bound: the host time is within 0.1 ms of the
  total. They differ by up to 21% between the runs, for a reason not found. The
  graph launches in 0.12-0.19 ms and differs by under 1%.
- The three expert layers alone take 0.40 ms (batch 1) and 1.85 ms (batch 8).
  Counting each distinct expert once, that is 1.24 and 1.10 TB/s, 69% and 61% of
  the card's 1.79 TB/s; an expert with more than four tokens is read again, so
  the true rate is higher. No figure exceeds the card.
- What is left in the graph is mostly not experts. Without the EXL3 head the
  batch-1 block is about 1.7 ms shorter, without the experts about 0.3 ms; the
  rest is spread over some 1,800 GPU operations, matrix products first (ad-hoc
  ablation and profile, one input).
- Replays equal the ungraphed block bit for bit on every compared step (16 per
  row). Against the torch experts, the first slot's logits differ by at most
  1.4% of the largest logit at batch 1 and 10% at batch 8, and 70-76 of 80 and
  605-627 of 640 tokens agree. On the batch-8 router inputs, experts computed in
  FP64 differ from the torch path by the same 11% at worst and from the kernel by
  1.3%, so the outlier is on the torch path's side. On the same layer inputs both
  paths match FP64 within 5e-7; bf16 rounding is the likely cause, not shown.
- Not in these times: the context gather, which stays eager and syncs with the
  host, the verify and the accept. This is not a served speed.
- Runs 1 and 2 (`2dd63bce74`) used a "spread" routing that sent every token to
  the same three experts; their spread rows are not used. Their router rows agree
  with run 5.

## Shared EXL3 CPU kernel: wrong SiLU for gates below -88.7, 2026-12-25

Found while testing DFly2's draft experts split between the GPU and the CPU. The
fault was in `silu_mul` (`python/sglang/kernels/jit/csrc/exl3/optimized/phases.hpp`),
which also serves DSPARK's draft and the target's CPU experts. It is fixed on
branch `exl3-silu-overflow` (`59422ba4b5`); see "The fix" at the end of this
section. Whether the target's gates ever go this low has not been measured.

**What was observed.** The function was copied unchanged into a standalone program
(GCC 15 from gcc-toolset-15, `-std=c++20`, 128 equal gates, `u` = 1, `act_limit`
10) and run on divix01:

| Gate | Exact | `-Ofast -march=native` | `-Ofast -march=native -mno-recip` | `-O2 -march=native` |
|---|---|---|---|---|
| -87 | -1.43e-36 | -1.43e-36 | -1.43e-36 | -1.43e-36 |
| -88 | -5.33e-37 | 0 | -5.33e-37 | -5.33e-37 |
| -89 | -1.98e-37 | **10** | 0 | 0 |
| -1000 | 0 | **10** | 0 | 0 |

`-march=cascadelake` gives the same wrong values as `native`. The `-Ofast` assembly
divides with `vrcpps`, an approximate reciprocal; `-mno-recip` removes the fault.

**The cause.** `exp(-gate)` exceeds fp32 at gate = -88.72. `-Ofast` divides
through an approximate reciprocal with a refinement step, and `gate / inf` comes
out NaN; the vector min then returns its second operand, the limit. A second
standalone build (same flags, `-march=cascadelake`, GCC 15.2.1) that splits the
expression printed it: for gates of -88.73 and below the denominator is `inf` and
the quotient is NaN (bits `ffc00000`), and `-100 / inf` is -0 under `-mno-recip`
and `-O2`. Between -88.0 and -88.72 the denominator is finite but its reciprocal
is below the smallest normal fp32, and the result is 0 where about -5e-37 is
exact. The scalar (`-march=x86-64`) and AVX2 (`x86-64-v3`) builds have the fault
too.

**It accounts for the tiered bank's error.** Six tokens, eight random experts, two
of them on the GPU; relative L2 error against fp32 experts decoded from the same
tensors. The last column adds the fault (gate output 10 below -88.72) to the
CPU-side experts of that reference. GCC 14.4.1 and GCC 15 builds gave the same
figures.

| Input scale | Lowest gate | CPU gates below -88.72 | All on the GPU | Tiered | Tiered, against the reference with the fault |
|---|---|---|---|---|---|
| 0.05 | -19.4 | 0 | 0.0025 | 0.0033 | 0.0033 |
| 0.2 | -77.4 | 0 | 0.0027 | 0.0042 | 0.0042 |
| 0.4 | -154.9 | 122 | 0.0030 | 0.0774 | 0.0076 |
| 1.0 | -387.2 | 2,964 | 0.0038 | **0.3586** | 0.0163 |

**The drafter's own inputs stay far from it.** Lowest gate on 20,000 of the
130,356 rows recorded for each layer in
`/data/models/slang/nvfp4-work/dfly-exl3/inputs-1` (60,000 expert calls and 138
million gates a layer), with the FP4 weights and with `converted-1`, which the
tiered arm runs:

| Layer | Experts the sample reached | FP4 | Converted EXL3 | Largest change of one gate |
|---|---|---|---|---|
| 0 | 121 | -10.36 | -10.39 | 0.19 |
| 1 | 125 | -10.36 | -10.33 | 0.17 |
| 2 | 98 | -13.00 | -13.00 | 0.26 |

No gate was below -88.72. These are exact fp32 products on the CPU, without the
kernel's int8 activations. The EXL3 weights were decoded by a separate torch
script; its weight error against FP4 agrees with `conversion-report.json` within
3e-4 for every expert used. Experts the sample did not reach were not checked.

**The fix.** The exponent is capped: `exp(-max(gate, -87))`. 87 is the largest
whole exponent whose reciprocal is still a normal fp32 (1.6e-38), so a gate below
-87 gives `gate * 1.6e-38`. All of the following ran on divix01, the base being
`3d4c16a1ce`; the dumps, the bench and the timing were built with GCC 15.2.1:

- `test/registered/unit/kernels/test_exl3_cpu_silu.py` calls `silu_mul`, built
  with the kernel's `-Ofast` at the scalar, AVX2 and AVX-512 tiers, against an
  fp64 reference for gates from 40 down to -2000. At `7d7b9156ff`, the test
  without the fix, it is red on all three
  (`gate -2000 up -3000 act_limit 10: got -100, want 0`); with the fix, 3 passed.
  Both hold with GCC 14.4.1, the box's default, and with GCC 15.2.1. Only the
  vectorized part of the loop is wrong: a call on one element passes.
- Gates above -87 keep their bits. Standalone, 0 of 16,777,216 outputs differ.
  In the kernel, `exl3_cpu_forward_ab.py` run with input scales 0.05 and 0.2
  gives 72 of 72 dumps bit-identical between base and fix on each of the four
  tiers (vnni, bw, avx2, scalar), and the bench's frozen DSV4.1 references
  verify bit-exact on the fix: 24 bare and 48 through the stack, at the host's
  tier and at `skylake-avx512`.
- `run_exl3_cpu_forward_checks.sh check` reports its four compare steps red, as
  it must. At the harness's own input scales (1.0 and 8.0) 54 of 72 dumps differ
  on every tier, by up to 1e4: every DSV4.1-shape case and the generic shape at
  8.0. The base dumps for those cases carry the fault. The 18 identical dumps are
  the generic shape at 1.0.
- No measurable cost. Bare DSV4.1 forward, base against fix, 16 workers, 8
  alternating rounds (`bench/ab.sh`), median p50 in µs: 254.3 / 252.9 for one
  expert, 751.4 / 743.3 for three, 1266.8 / 1259.5 for five (ratios 0.995,
  0.989, 0.994). One expert at base ranged from 250.6 to 271.6 over the rounds.
  The loop alone costs 1.106 against 1.074 ns per element.
- The tiered bank at input scale 1.0 is within 4.4e-3 of the all-GPU bank.
  `test_apply_matches_the_all_gpu_bank_when_gates_overflow_exp` in
  `test/manual/dsv41/test_dfly_exl3_experts_gpu.py`, an expected failure for the
  fault, is a plain tolerance check again; the file gives 9 passed.

Test selections on the fix (`be3c837423`), through
`~/.hx/checks/divix01-pytest --gpu`, which reruns each failure at the base:

- `test/registered/unit/kernels/test_dspark*.py test_*expert*.py
  test_*exl3*.py -q -p no:randomly -n 8`: 2709 passed, 43 skipped, 5 failed. The
  same selection on the base: 2707 passed, 43 skipped, 4 failed. The three more
  passes are the new file. Four failures are the base's and fail at master
  `cd42e9b091` too. The fifth,
  `test_dspark_shared_cpu_team.py::test_one_team_runs_a_job_of_each_kind_one_after_the_other[draft]`,
  an ordering check, fails 1 run in 5 alone on the fix and on the base.
- The 19 files of `test/manual/dsv41` that use CPU experts and the other five
  `test_dfly_*_gpu.py`, `-q -rxX -p no:randomly -n 8`: 317 passed, 85 skipped,
  5 failed, 21 errors. Eleven of those 26 fail at the base too
  (`test_exl3_moe_split_parity_cuda.py`, `test_split_model_calibration_cuda.py`).
  The other 15 are in `test_dfly_load_gpu.py`, `test_dfly_step_gpu.py`,
  `test_exl3_cpu_lane_order_cuda.py` and `test_exl3_slot_map_kernels_cuda.py`.
  Those four files run serially: 42 passed, 2 failed, both trap tests of the
  slot-map file on a cold cache; that file alone then gave 21 passed in each of
  three runs, on the fix and on the base.
- The check script's own test step: 90 passed, 1 failed,
  `test_cpu_expert_engines_exl3.py::test_each_groups_workers_run_on_its_own_cores`.
  Alone it fails 7 of 8 runs on the fix and 5 of 8 on the base. The DSV4.1 plan
  step at `skylake-avx512`: 18 passed.

**Not changed.** The vendored legacy kernel
`python/sglang/kernels/jit/csrc/exl3/moe_mul1.cpp` holds the same expression,
and a gpt-oss branch (`sigmoid(1.702 * gate)`) whose exponent overflows below
about -52. `exl3_ext()` builds it `-Ofast` when the expert engine's CPU experts
are off and an activation option is set; with CPU experts on, the kernel above
runs instead. No test here drives it at such gates. The GPTQ INT3 kernel (`-O3`,
no fast-math) and the host's router sigmoid (the module's flags) divide by
infinity exactly, and the NVFP4 kernel uses a form that cannot overflow; none of
the three was run for this.

## Test selections on `82d55beadf`, 2026-12-24

hx's final gate did not finish (see Blockers), so its seven pytest checks were
run by hand from this branch with the same commands, through
`~/.hx/checks/divix01-pytest`, which reruns every failing test at the merge
base `cb42fe0b7b`.

| Selection | Result |
|---|---|
| DFLY unit tests and the arm's tests (CPU) | 147 passed |
| DFLY GPU tests (load, step, context, capture) | 16 passed |
| `test/registered/unit/spec` regression lane (CPU) | 515 passed, 8 failed, 1 skipped; all 8 also fail at base (`test_eagle_seeded_coins.py`, `test_fast_prefill_plan.py`) |
| `test/registered/spec/dspark` (GPU) | 239 passed, 1 error; it also fails at base (`test_mixed_prefill_and_speculative_peer_match_isolated_outputs`) |
| `unit/kernels` DSPARK and expert-stream lane (GPU, serial, 25 min) | 629 passed, 3 failed, 22 skipped; 2 also fail at base |
| Bring-up fixes' tests (hot-cache calibration and retire, DSV4.1 warm-ups) | 65 passed |

The third `unit/kernels` failure, `test_dspark_draft_cpu_thread.py::test_a_failure_fail_stops[fail-says0-shared]`,
passed at base. It is a child-process `TimeoutExpired`: rerun alone three times
it failed once (with a second parameter timing out beside it) and passed twice.
The branch changes no file under `test/registered/unit/kernels` or
`python/sglang/kernels`. It is recorded as load-sensitive, not as a regression.

The two checks for `test_dfly_fp4_kernel_gpu.py` and
`test_dfly_draft_graph_gpu.py` ran nothing: those files did not exist yet. On
`75060b69a7` (`dfly2-opt`), through the same wrapper:

| Selection | Result |
|---|---|
| `unit/spec/dfly`, `test_recipe.py`, `test_measurement.py`, `unit/mem_cache/test_hot_cache_{trial_capture,retire,calibration}.py` (CPU) | 227 passed |
| `test/manual/dsv41/test_dfly_*_gpu.py` (GPU) | 31 passed |
| `test/registered/spec/dspark/test_dspark_draft_graph.py` (GPU) | 3 passed |

## Red receipts

No initial failing receipt is recorded in the manifest or found in hx's
artifacts. For the capture integration, the verify completion context, the
worker and `test_request_validation.py`, the implementing tasks reported that
they had not seen or could not confirm a red run (R9). `failed_attempts` in the
manifest is empty for this reason, not because every attempt passed.

## Comparing existing tests

Run the lanes of the regression selection with identical commands on both
commits. One difference is expected: the `predicate_fake_consumers` lane holds
`test_pool_configurator.py`, which gained
`TestSWAPoolFloor::test_dsv4_dfly_reserves_no_draft_kv`. Count that node with
the new DFLY coverage, not as an existing test.
`test_dsv41_candidate_graph_variants.py` in the same lane changed its fake only.

The registration lint (`scripts/lint/check_registered_tests.py`) fails on
`hx/F220` as it does on `cd42e9b091`, with identical output. The owner accepted
this as a base failure for F220. The manifest's `registration_lint` entry lists
the files.

New DFLY tests are under `test/registered/unit/spec/dfly/` and
`test/manual/dsv41/test_dfly_*_gpu.py`, outside the existing lanes.

## Source audit

The ledger reconciliation lists the sites, the additions and the coverage of
each category. In short:

- D5 specifies 50 call sites without listing them. The survey finds 51 outside
  `spec_info.py` and 10 inside it, so the extra site cannot be identified.
- Triton, HIP-radix and NPU sites are unchanged. DFLY is refused on those
  platforms at launch; their code is not executed by any F220 test.
- Draft-only and unrelated-algorithm sites are covered through capability
  answers, not by executing each site.
- No test drives the unified-memory-pool DFLY refusal.

## Open points for bring-up

- The 409,600-token KV pin held on the real launch (`bringup-dfly-5`).
- `HOT_GPU_MB` in `arm.py` (6,144) starts the cache at 497 slots; the startup
  calibration settled at 482.
- The top-k capture's `max_rows` must cover the largest padded verify batch
  (batch bucket times 6): rows beyond it are dropped without an error.
