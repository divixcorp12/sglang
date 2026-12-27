# DFly2 against production DSpark: measurement arms

`arm.py` serves one isolated arm on port 30061: production's recipe (`arm_env.py`, unchanged), either as it is
(`DSPARK`) or with the drafter swapped for DFly2 (`DFLY`). `measure.py` measures the arm that is serving. You start
both by hand on divix01. Neither runs as a batch check, and neither touches `launch_prod.sh` or the production port.

## Before a run

- Work in a private worktree at the pushed commit, with no tracked changes
  (`.claude/rules/divix01-run-protocol.md`).
- Stop every GPU compute process, production included. `arm.py` refuses a busy GPU.
- `arm.py` takes `rowimg-disk.lock` and then `cc-gpu.lock`, and holds both while the server runs. Do not wrap it in
  another `flock` in the reverse order.
- `launch_prod.sh`'s pre-launch memory floor is not applied here. Check free memory on node 1 yourself.

```bash
cd /data/models/slang/nvfp4-work/wt-<name>
export PYTHONPATH=$PWD/python
PY=/data/models/slang/.venv-upstream/bin/python
DFLY=benchmarks/dsv41_baseline/dfly
OUT=/data/models/slang/nvfp4-work/dfly-ab/<date>
$PY -c 'import sglang; print(sglang.__file__)'
```

Every arm needs a new `--run-dir`, and every report has its own file name, so failed attempts stay on disk.

## Smoke

Start the arm in one shell and wait until it answers `/health`:

```bash
$PY $DFLY/arm.py DSPARK --run-dir $OUT/dspark
```

`arm.py DSPARK --capture-dir DIR` is the same arm that also records drafter training data into `DIR` (DSPARK only); adding `--capture-probe-verifies N` also records the drafter's full step logits for the first `N` verifies of each session that carry drafter probabilities.

`arm.py DSPARK --dspark-draft-path DIR` is the same arm serving the draft directory `DIR` instead of production's: only `--speculative-draft-model-path` changes, so the draft's CPU experts and the hot cache stay as in production. Before serving, the safetensors headers of `DIR` are compared with those of production's draft directory (`arm_env.DSPARK_DRAFT`), and a missing, unexpected, misshapen or differently typed tensor is refused by name; how the tensors are spread over shards does not matter. The option cannot be given with `--dspark-gpu-draft-path`.

In a second shell:

```bash
taskset -c 22-25 $PY $DFLY/measure.py smoke --run-dir $OUT/dspark
```

Smoke sends the memo prompt greedy and at temperature 0.6 / top-p 0.95. The launch fails unless the gate resolves
EXL3 and the KV pool holds exactly 409,600 tokens. A failed launch is not a result.

## Acceptance (the accept-length gate)

Run this on the arm that passed smoke. Measure DSPARK first, stop it, then serve DFLY and pass DSPARK's report as
the baseline:

```bash
taskset -c 22-25 $PY $DFLY/measure.py acceptance --run-dir $OUT/dspark
# Stop the DSPARK server.
$PY $DFLY/arm.py DFLY --run-dir $OUT/dfly
taskset -c 22-25 $PY $DFLY/measure.py smoke --run-dir $OUT/dfly
taskset -c 22-25 $PY $DFLY/measure.py acceptance --run-dir $OUT/dfly \
  --baseline $OUT/dspark/acceptance-<stamp>.json
```

The frozen inputs are the memo (`SAMPLE_PROMPT_DIVIX01.md`), a coding prompt and a long-context prompt, greedy and
sampled, three repeats of 512 tokens each. Accept length is committed tokens over verifies, pooled across prompts,
warm-up steps included. The gate passes when DFLY's sampled accept length is at least DSPARK's.

Each report records the commit, both commands, the recipe environment, the checkpoint config hashes, the resolved
expert format, the KV pool, the configured hot cache and its calibration log lines, and free VRAM after the
requests.

`--hot-gpu-mb` sets the DFLY arm's starting hot cache. At the default, 6144, the startup calibration settled at
482 slots (2026-12-24).

Serve the DFLY arm with `--victim-lanes 4`. The drafter keeps 8.24 GiB of experts on the GPU, which leaves the hot
cache fewer slots than production's 8 victim lanes require (16 a layer), and the launch is refused without it.
The DSPARK arm keeps production's 8.

## gsm8k

Run sgl-eval from its own virtualenv, at the version pinned in the `test` extra of `python/pyproject.toml`, once per
serving arm that passed smoke, with the same sgl-eval version:

```bash
taskset -c 22-25 $PY $DFLY/measure.py gsm8k --run-dir $OUT/dfly --sgl-eval <sgl-eval venv>/bin/sgl-eval
```

Both arms use the model's recommended generation settings: temperature 1.0, top-p 0.95, thinking on, reasoning
effort `max`. The command writes sgl-eval's output to `gsm8k-<stamp>.log` and the run's record (launch, command,
exit status, KV pool, hot cache, free VRAM) to `gsm8k-<stamp>.json` in the run directory. Read both scores from the
logs, then record the verdict (DFLY within 3 points of DSPARK). It refuses records that differ in commit, model
config or eval settings:

```bash
$PY $DFLY/measure.py gsm8k --run-dir $OUT/dfly \
  --dfly-record $OUT/dfly/gsm8k-<stamp>.json --dfly-score <score> \
  --dspark-record $OUT/dspark/gsm8k-<stamp>.json --dspark-score <score>
```

## Timed A/B arm: deferred

There is no `-prod-dfly` timed arm. It is written only after the acceptance gate passes and the packed-expert kernel
and draft-graph GPU parity receipts exist. If the gate fails, the work stops with that result.

## EXL3 draft experts (F222)

The drafter's routed experts can be converted to EXL3 and served through DSPARK's draft machinery, all on the GPU or
split between a GPU resident set and CPU experts. Four steps, each from a worktree at the pushed commit:

```bash
CORPUS=/mnt/nvme4/nvfp4-work/razor1214/fit3m/data2
X=/data/models/slang/nvfp4-work/dfly-exl3

# 1. Record the draft layers' inputs on calibration traffic (the draft stays eager while recording).
$PY $DFLY/arm.py DFLY --hot-gpu-mb 6144 --victim-lanes 4 --draft-inputs-dir $X/inputs --run-dir $OUT/capture
CUDA_VISIBLE_DEVICES= taskset -c 18-21 $PY $DFLY/corpus_replay.py --corpus-dir $CORPUS --splits A,B,C \
  --out $OUT/capture.records.jsonl
# Stop the server.

# 2. Convert (GPU, about ten minutes, no lock). --exllamav3-dir is a checkout whose extension is built for this
#    environment; the out dir must not exist.
taskset -c 0-27,56-83 $PY $DFLY/convert_experts.py --draft-dir /mnt/nvme0/dsv41-1214/dfly2-b6 \
  --inputs-dir $X/inputs --out-dir $X/converted --exllamav3-dir $X/exllamav3

# 3. Choose the experts that stay on the GPU (CPU only).
CUDA_VISIBLE_DEVICES= $PY $DFLY/resident_set.py $X/inputs $X/resident.json --gpu-share 0.93

# 4. Serve, and measure accept length on held-out turns.
$PY $DFLY/arm.py DFLY --expert-path $X/converted --draft-resident-path $X/resident.json --hot-gpu-mb 10752 \
  --run-dir $OUT/tiered
CUDA_VISIBLE_DEVICES= taskset -c 18-21 $PY $DFLY/corpus_replay.py --corpus-dir $CORPUS --splits dev \
  --out $OUT/tiered.records.jsonl
```

- `--expert-path` alone keeps every converted expert on the GPU; the drafter is then nearly as large as with FP4
  experts, so keep `--hot-gpu-mb 6144 --victim-lanes 4`.
- With `--draft-resident-path` the arm keeps production's victim lanes and draft CPU experts. Production's hot-cache
  size is refused (the drafter is 3.94 GB, DSPARK's 2.25 GB); 10,752 MiB launches.
- `corpus_replay.py` sends each assistant turn of a history as one request, appends one record a turn and skips the
  turns already recorded, so a stopped replay resumes. It prints accept length pooled and by domain.

## Results

| Proof | State |
|---|---|
| Launch and smoke, DSPARK and DFLY | passed, 2026-12-24 (DFLY with `--victim-lanes 4`) |
| Accept length, greedy and sampled, and the gate | DFLY 3.52 / 3.13, DSPARK 3.58 / 3.49; gate failed |
| gsm8k, 200 examples | not run: the gate failed first |
| Timed A/B against `-prod` | not admitted |
| EXL3 draft experts, accept length on 224 dev turns, sampled (2026-12-25) | FP4 2.62, EXL3 all on the GPU 2.60, EXL3 resident set + CPU experts 2.59, DSPARK 3.19 |
| EXL3 resident set + CPU experts, launch at production's 8 victim lanes | healthy with `--hot-gpu-mb 10752` (846 hot-cache slots, KV pin held); refused at production's hot-cache size |

[report.md](report.md) has the run directories, the per-prompt numbers and the failed bring-up attempts.
