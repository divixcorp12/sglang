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

## Results

| Proof | State |
|---|---|
| Launch and smoke, DSPARK and DFLY | passed, 2026-12-24 (DFLY with `--victim-lanes 4`) |
| Accept length, greedy and sampled, and the gate | DFLY 3.52 / 3.13, DSPARK 3.58 / 3.49; gate failed |
| gsm8k, 200 examples | not run: the gate failed first |
| Timed A/B against `-prod` | not admitted |

[report.md](report.md) has the run directories, the per-prompt numbers and the failed bring-up attempts.
