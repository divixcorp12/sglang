# DSPARK drafter training capture and parity

A DSPARK arm with `--capture-dir` records, for each request, the target features the drafter reads, the target's
next-token distributions and the drafter's proposals. These tools run that arm, check what it wrote and time it.
An offline PyTorch copy of the drafter loads a decoded cache of the served draft and is compared with what serving
recorded.

**Every served run needs the owner's yes first.** The request for it states the expected card hours and disk use. The
served run holds `rowimg-disk.lock` and then `cc-gpu.lock`, one server runs at a time, and it listens on port 30061.
The served check below has not been run.

## Tools

The arm, the driver and the timing client run by hand on divix01. No check or batch job runs them against a server.

### The arm: `benchmarks/dsv41_baseline/dfly/arm.py`

```bash
$PY $DFLY/arm.py DSPARK --capture-dir $CAPTURE --run-dir $RUN
```

This is the production recipe plus `SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_DIR=DIR`, DSPARK only. Give an absolute path:
the server resolves a relative one against the repository root. The arm drops `SGLANG_*` variables from your shell, so
the top-K sizes are the defaults in `environ.py` (target 128, drafter 16). Capture needs at most one request per engine
step, which production's request turns give.

`--capture-probe-verifies N` (N at least 1, only with `--capture-dir`) adds only
`SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_PROBE_VERIFIES=N`. The setting is 0 by default, which copies nothing extra, and
a negative value is refused at launch. With N above 0 the recorder also stores, for the first N verifies of each
session that carry drafter probabilities, the full corrected step logits and, with a confidence head, its outputs.
That costs a copy off the device, outside the confidence cut's timing brackets, and about 2.6 MB of disk per probed
verify.

A request with non-trivial logit adjustments (custom logit processor, penalty, logit bias) or a grammar is served as
without capture, leaves no session, and has its reason written to `DIR/unrecorded.jsonl`.

### The driver: `capture_driver.py`

```bash
$PY analysis/dspark_finetune/capture_driver.py --url http://127.0.0.1:30061 \
  --capture-dir $CAPTURE --prompts $PROMPTS [--session-timeout-s 60]
```

`$CAPTURE` is the directory the arm was started with. `$PROMPTS` is JSONL, one object per line with `id`, `messages`,
`sampling` (request fields such as `temperature`) and `max_tokens`. The driver sends one request at a time, loads and
checks each session, and appends one line per prompt to `$CAPTURE/manifest.jsonl`: `prompt_id`, `sampling`,
`session_id`, `prompt_token_count`, `generated_token_count` (all committed tokens, which can exceed the response) and
`response_token_ids`. A rerun skips prompts whose session loads. SIGINT stops after the current request. It exits 0
when done, 1 on a failure and 130 when SIGINT leaves prompts unrun. A capture directory is tied to the prompt list it
was started with.

### The timing client: `capture_timing.py`

```bash
$PY analysis/dspark_finetune/capture_timing.py --url http://127.0.0.1:30061 --prompts $PROMPTS --out $RESULTS
```

It reads the same list. For each prompt it sends a 1-token request and then the full one, each after `/flush_cache`,
and takes decode tok/s from the server's counters. It overwrites `$RESULTS`: one line per prompt, and a last line
marked `"summary": true` with `decode_tok_s`, `tokens_per_verify`, `completion_tokens` and `decode_s`. It exits 1 and
names the prompt on a failed flush, a non-positive decode time or a missing counter (a full request with no verify
counts as one); the file then has no summary line.

### The reader: `capture_reader.py`

It has no command line. `load_session(path)` checks one session and `iter_sessions(capture_dir)` every published one;
a broken session raises `SessionError`, which names the session and the check. To load everything:

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=analysis/dspark_finetune $PY -c \
  'import sys; from capture_reader import iter_sessions; print(sum(1 for _ in iter_sessions(sys.argv[1])))' $CAPTURE
```

The session files, `meta.json` and both schema versions are documented in [the reader's docstring](capture_reader.py).

### The decode tool: `dense_cache.py`

```bash
SGLANG_EXL3_SRC=<exllamav3 checkout> $PY analysis/dspark_finetune/dense_cache.py \
  --draft-dir $DRAFT --target-dir $TARGET --out $CACHE
```

It decodes the served draft directory, and the target's input embedding and output head, into a new cache directory.
The EXL3 decode runs on the GPU with the engine's extension. The source directories are only read. It exits 0 and
prints `--out`. It exits 2 with the reason when it refuses the input: `--out` exists or lies inside a source directory,
the draft is not the DeepSeek V4 DSPARK draft, or a drafter tensor is missing, unexpected or wrongly shaped. A
directory without `manifest.json` is not a cache; after a failed build, use a new `--out`. The cache format is
documented in [the module's docstring](dense_cache.py).

### The offline drafter: `offline_drafter.py`

It has no command line. `OfflineDrafter(cache=, experts=, device=)` takes an open cache (`dense_cache.open_cache`)
and a routed-expert provider (`expert_provider.CachedExperts`, with a byte budget). For a batch of verifies it returns
the corrected step logits of every draft position and the confidence outputs, on the CPU or one GPU, without a server.
`trainable_tensors()` lists what gets a gradient; the routed experts, the input embedding and the output head do not.
See [the module](offline_drafter.py).

The server keeps the drafter's key rows, which are also its value rows, in its paged FP8 store (`KVLayout.V4`): of
each row's 512 values, the 448 outside RoPE are e4m3 with one power-of-two scale per 64 values, and the 64 RoPE
values are bf16. `OfflineDrafter(..., fp8_key_store=True)` reads its rows back through the same rounding
(`drafter_attention.fp8_key_store`, written from the kernel source `main_norm_rope.cuh`; it has not been compared
with the kernel's output on the card). The default keeps exact rows. The parity tool turns it on.

### The parity tool: `parity_check.py`

```bash
$PY analysis/dspark_finetune/parity_check.py --capture-dir $CAPTURE --cache $CACHE --out $REPORT \
  [--device cpu] [--max-verifies-per-session N]
```

`--device` defaults to `cpu`. `--max-verifies-per-session` takes evenly spaced usable verifies for the top-K
comparison only; every usable probed verify is compared. It checks the cache's tensor digests and refuses a session of
another draft, target or block size. A verify without drafter probabilities, or whose context was not fully stored, is
skipped and counted under that reason.

The offline drafter it builds reads its key rows through the FP8 store (`fp8_key_store=True`, above), as the server's
drafter does.

The report is one JSON file with each bar's limit, value, count and result (`passed`, `failed` or `not evaluated`),
pooled and per-position figures, the offline and the served expected acceptance, and the skip counts.

| Exit | Meaning |
|---|---|
| 0 | top-K positions were compared and every evaluated bar passed |
| 1 | a bar was missed; the report is written |
| 2 | nothing could be compared, or an input was refused; no report is written, so an older file at `--out` stays |

The bars; only the owner changes one. TV is the total variation distance, one value per (verify, draft position). A
non-finite value fails its bar.

| Comparison | Bar |
|---|---|
| Top-K: TV over the session's K ids plus one bucket for the rest | pooled mean at most 0.02, p99 at most 0.20 |
| Top-K: offline argmax equals the session's first id | at least 98% of positions |
| Probe: full-vocabulary TV | pooled mean at most 0.02, p99 at most 0.20 |
| Probe: absolute confidence difference | pooled mean at most 0.02, p99 at most 0.10 |
| Probe: expected acceptance, offline minus served | pooled mean within 0.005 of zero |

Expected acceptance of a draft position is the chance that the target accepts a token drawn from the drafter: the sum,
over the ids the session recorded for the target, of the smaller of the target's and the drafter's probability, both
at the request temperature. `top_p` and `top_k` are not applied. It is taken where the session holds the target's
distribution of a draft position, which is each probed verify's accepted drafts and the first one it refused, once
from the offline step logits and once from the probe's. The bar is on the mean of the differences, so positions that
differ in opposite directions cancel.

**These are not the bars the first comparison was run against.** They were fixed before it with both distance p99
limits at 0.10 and no acceptance bar, and it missed those two limits ("Results" below). On 2026-12-27, after seeing
that result and its cause, the owner approved three changes together: the offline drafter reads its key rows through
the FP8 store, the two distance p99 limits become 0.20, and the acceptance bar is added. The other five bars are as
they were.

A capture without probe arrays can exit 0 on the top-K bars alone; its probe bars are `not evaluated`, which is not a
pass. No trained result counts until top-K, full-distribution, confidence and acceptance parity have all passed.

### The prompt lists: `prompt_sets.py`

```bash
CUDA_VISIBLE_DEVICES= $PY analysis/dspark_finetune/prompt_sets.py \
  --magicoder $SOURCES/magicoder-oss-instruct-75k/train-0000.parquet \
  --strandset $SOURCES/strandset-rust-v1/train-00000-of-00001.parquet \
  --chat-corpus $CHAT_CORPUS --heldout-seed $SEED_PROMPTS --out $SETS [--seed N]
```

It builds the frozen lists of a capture and of the held-out measurement from two public datasets (Python and Rust
problems of Magicoder-OSS-Instruct-75K, Rust tasks of Strandset-Rust-v1), a corpus of rendered chat conversations
and a seed list. The sources are only read. It writes a new `$SETS`:

| File | Holds |
|---|---|
| `capture.jsonl` | the dev prompts (ids `dev-...`), then the fit prompts (ids `fit-...`): the list a capture runs |
| `heldout-code.jsonl` | the seed list as it is, then held-out Python and Rust prompts |
| `heldout-chat.jsonl` | held-out chat prompts |
| `manifest.json` | the seed, quotas, counts, and the path and digest of every input and output |

It exits 0 and prints `$SETS`. It exits 2 with the reason when `$SETS` exists, an input cannot be read or a source
is too small for a quota; nothing is written then.

No family is in two splits: a Strandset crate, a Magicoder problem and a chat conversation each land in fit, dev or
held-out by a hash of the seed. A held-out prompt is never captured for training and never picks a checkpoint. A
prompt id is `<split>-<stratum>-<key>`, with stratum `py-mc`, `rs-mc`, `rs-ss-<category>` or `chat`. Capture prompts
ask for 1,024 tokens, one in four greedy and the others at temperature 0.6 with top-p 0.95; held-out prompts ask for
512 tokens, as the seed list does. The dev and the fit prompts are each ordered so that every prefix holds each
stratum in proportion, so a capture stopped early is a balanced sample of the whole list. The quotas, shares and
length caps are constants of [the module](prompt_sets.py), whose docstring documents the source formats.

## The prompt lists of 2026-12-27

Built on divix01 from tree `7937b30ee9` with the default seed 20261227, into
`/data/models/slang/nvfp4-work/dspark-prompts/sets-20261227` (read-only). No capture has run on them. The owner
chose the public sources and approved their download that day; they are in `dspark-prompts/sources/`, with
`SHA256SUMS` and `SOURCE.txt`.

| Source | Licence | Revision | Used for |
|---|---|---|---|
| `ise-uiuc/Magicoder-OSS-Instruct-75K`, parquet conversion | MIT | `3af5a10e86` of main `5f839b1f36` | Python and Rust problems |
| `Fortytwo-Network/Strandset-Rust-v1`, train split | Apache-2.0 | `0a8d223302` | Rust tasks of 2,383 crates |
| `acceptance1017-capture-20261025/corpus1017.jsonl` (already on the box) | WildChat-1M rows | | chat conversations |
| `dspark-capture/20261226/prompts.jsonl` (already on the box) | written here | | the 20 seed prompts |

| List | Prompts | sha256 |
|---|---|---|
| `capture.jsonl` | 16,134: 134 dev, then 16,000 fit | `374afb7a5095...` |
| `heldout-code.jsonl` | 60: the 20 seed prompts, 20 Python, 20 Rust | `c5d6bc66ee37...` |
| `heldout-chat.jsonl` | 14 | `f90955c56d93...` |

| Stratum | Fit | Dev | Held out |
|---|---|---|---|
| Python, Magicoder (`py-mc`) | 8,000 | 60 | 20 |
| Rust, Magicoder (`rs-mc`) | 3,000 | 22 | 8 |
| Rust, Strandset: write a function | 2,000 | 15 | 6 |
| Rust, Strandset: refactor | 700 | 5 | 2 |
| Rust, Strandset: find and fix a bug | 700 | 5 | 2 |
| Rust, Strandset: write tests | 600 | 5 | 2 |
| Rust, Strandset: optimize | 500 | 4 | 0 |
| Rust, Strandset: review | 250 | 2 | 0 |
| Rust, Strandset: explain | 250 | 2 | 0 |
| Chat | 0 | 14 | 14 |

The fit list is half Python and half Rust, and so is every prefix of it. Left out: 32,554 rows of other languages
or domains, 99,650 Strandset tasks of categories without a template (naming, comments, summaries, completions of a
few characters), 9,241 prompts over the length cap (2,400 characters for code, 8,000 for a conversation), 972
repeats and 2 unreadable tasks.

What the lists do not have:

- **No chat prompts to fit on.** Only 45 of the corpus's 112 conversations are under the length cap, and they are
  split between dev and held-out. Chat can be measured, not trained on; protecting it during training would need
  another source.
- **A fit prompt is about 290 tokens and asks for 1,024.** At the capture rate of the served check (22 tokens a
  second end to end at 512 tokens a prompt) that is about 1,700 prompts and 1.7 M generated tokens a day, so the
  whole fit list is about nine days and a one-day capture reaches about a tenth of it. These rates are estimates:
  no capture has run on prompts of this length.
- **Some Strandset tasks hold `\n` as two characters** where the source code had a line break: at most 79 of the
  5,000 in the fit list (the count includes code that writes `\n` in a string). They are passed on as the dataset
  has them.

## Disk use

A feature row is 30.7 KB. Of the prompt, only rows inside the drafter's attention window (128 rows today, read from
the draft model) are stored; generated tokens add one row each, except the last. A session's features are therefore
at most 30.7 KB x (window + generated tokens - 1). The other arrays are much smaller. Timing runs on a capture arm
write sessions too. Each probed verify adds about 2.6 MB.

## Served check

An operator step, on the owner's yes, after the branch is ready. Read "Before a run" in the
[arm README](../../benchmarks/dsv41_baseline/dfly/README.md) first: a private worktree with no tracked changes, no
other GPU process, and `arm.py` takes both locks itself.

```bash
cd /data/models/slang/nvfp4-work/wt-<name>
export PYTHONPATH=$PWD/python
PY=/data/models/slang/.venv-upstream/bin/python
DFLY=benchmarks/dsv41_baseline/dfly
FT=analysis/dspark_finetune
OUT=/data/models/slang/nvfp4-work/dspark-capture/<date>
PROMPTS=$OUT/prompts.jsonl   # the same 20 prompts for every run, from an owner-approved source
URL=http://127.0.0.1:30061
mkdir -p $OUT
```

Each arm start below runs in the foreground in one shell with a new `--run-dir`. Wait for `/health`, run the clients in
a second shell with the same variables, then stop the server before the next start. After every start, the smoke check
must pass:

```bash
CUDA_VISIBLE_DEVICES= taskset -c 22-25 $PY $DFLY/measure.py smoke --run-dir <that arm's run dir>
```

1. **Baseline 1, capture off.**

   ```bash
   $PY $DFLY/arm.py DSPARK --run-dir $OUT/base1
   # second shell, after the smoke check
   CUDA_VISIBLE_DEVICES= taskset -c 18-21 $PY $FT/capture_timing.py --url $URL --prompts $PROMPTS \
     --out $OUT/base1.jsonl
   ```

2. **Capture on, timed.**

   ```bash
   $PY $DFLY/arm.py DSPARK --capture-dir $OUT/capture-timing --run-dir $OUT/timing
   # second shell, after the smoke check
   CUDA_VISIBLE_DEVICES= taskset -c 18-21 $PY $FT/capture_timing.py --url $URL --prompts $PROMPTS \
     --out $OUT/capture.jsonl
   ```

3. **Baseline 2, capture off.**

   ```bash
   $PY $DFLY/arm.py DSPARK --run-dir $OUT/base2
   # second shell, after the smoke check
   CUDA_VISIBLE_DEVICES= taskset -c 18-21 $PY $FT/capture_timing.py --url $URL --prompts $PROMPTS \
     --out $OUT/base2.jsonl
   ```

4. **Capture on, driver.** A new arm start with its own capture directory, so timing sessions do not mix with these.

   ```bash
   $PY $DFLY/arm.py DSPARK --capture-dir $OUT/capture-driver --run-dir $OUT/driver
   # second shell, after the smoke check
   CUDA_VISIBLE_DEVICES= taskset -c 18-21 $PY $FT/capture_driver.py --url $URL \
     --capture-dir $OUT/capture-driver --prompts $PROMPTS
   ```

   The driver must exit 0 with 20 manifest lines. Then load every session with the reader command above, on
   `$OUT/capture-driver`; it must load them all. The smoke requests' sessions are in that directory too, so the count
   can exceed 20.

### Comparing

Take the summary line of each of the three timing files. The pooled baseline is
`(completion_tokens of base1 + base2) / (decode_s of base1 + base2)`. The noise is the difference between the two
baselines' `decode_tok_s`. Report the capture run's `decode_tok_s` against the pooled baseline, next to that noise.
Report it separately from component results.

| Served result | Value |
|---|---|
| Baseline 1 decode tok/s | 29.98 (4.240 tokens per verify) |
| Capture-on decode tok/s | 29.06 (4.173 tokens per verify) |
| Baseline 2 decode tok/s | 28.67 (4.163 tokens per verify) |
| Capture against pooled baseline, and noise | -0.8% against 29.31; the two baselines differ by 4.5% |
| Driver run: every session loads | exit 0, 20 manifest lines, all 22 sessions load |

Run on 2026-12-26 at `649c6970c8`, 20 prompts of 512 tokens (10,240 completion tokens per run), in
`dspark-capture/20261226/run1`. The three runs slowed down in the order they ran and the cause is not known, so an
overhead below the 4.5% between the baselines cannot be told from this run.

Component results (recorder, reader, driver and timing client against synthetic data and a fake server, and the
recipe comparison) are in the check receipts of F223's final gate. They say nothing about the served numbers.

## Parity steps

Three steps, run by the operator on divix01 in a private worktree, never by a task or a check. Read "Before a run" in
the [arm README](../../benchmarks/dsv41_baseline/dfly/README.md) first. Set the variables of the served check above,
and:

```bash
CC=/data/models/slang/nvfp4-work/cc-expert-prediction
DRAFT=$CC/dsv41-1214-dspark-draft   # arm_env.DSPARK_DRAFT
TARGET=$CC/dsv41-1214-target        # arm_env.MODEL_PATH
CACHE=$OUT/dense-cache
GPU_LOCK=/data/models/slang/nvfp4-work/cc-gpu.lock
```

The card times below are estimates for the request, not measurements. Check the free space under `$OUT` first.

### 1. Decode

**Needs the card and the owner's yes, with `cc-gpu.lock` held and no server on the card.** State in the request: a few
minutes of card time and about 30 GB of disk.

```bash
flock $GPU_LOCK taskset -c 0-27,56-83 env SGLANG_EXL3_SRC=/data/models/slang/nvfp4-work/exllamav3 \
  $PY $FT/dense_cache.py --draft-dir $DRAFT --target-dir $TARGET --out $CACHE
```

### 2. Probe capture

**Needs the card and the owner's yes.** `arm.py` takes `rowimg-disk.lock` and then `cc-gpu.lock` itself. State in the
request: about an hour of card time (one arm start, the smoke check and 20 prompts) and the disk use, which is 2.6 MB
x N x sessions for the probes plus the ordinary sessions ("Disk use" above). With N = 32 the 20 prompts' probes are
about 1.7 GB.

```bash
$PY $DFLY/arm.py DSPARK --capture-dir $OUT/capture-probe --capture-probe-verifies 32 --run-dir $OUT/probe
# second shell: first the smoke check above with --run-dir $OUT/probe, then
CUDA_VISIBLE_DEVICES= taskset -c 18-21 $PY $FT/capture_driver.py --url $URL \
  --capture-dir $OUT/capture-probe --prompts $PROMPTS
```

The driver must exit 0 with 20 manifest lines. Stop the server, then load every session with the reader command above
on `$OUT/capture-probe`; it must load them all.

### 3. Parity

Run the tool on the probe capture and on the served check's driver capture, `$OUT/capture-driver`, so the served check
comes first. That capture has no probe arrays (schema version 1, or version 2 with no probed verify), so only its top-K
bars are evaluated.

On the CPU with the GPU hidden it needs **neither the card, a lock nor the owner's yes**:

```bash
for run in probe driver; do
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 taskset -c 0-51,56-107 $PY $FT/parity_check.py \
    --capture-dir $OUT/capture-$run --cache $CACHE --out $OUT/parity-$run.json
  echo "EXIT=$?"
done
```

On the GPU it **needs the card, `cc-gpu.lock` and the owner's yes**: state up to an hour of card time and only the
report files on disk. Put `flock $GPU_LOCK taskset -c 0-27,56-83` before `$PY` in place of the CPU settings, and add
`--device cuda`.

### Results

| Step | Result |
|---|---|
| Cache build | exit 0, 29 GB, 3 minutes on the card |
| Probe capture: driver exits 0 and every session loads | exit 0, 20 manifest lines, all 22 sessions load, 2.0 GB |

**First run: exact key rows, the bars fixed before it. Parity did not pass.**

| Parity bar | Limit | Probe capture | Served check capture |
|---|---|---|---|
| `topk_distance_mean` | at most 0.02 | 0.0113 passed | 0.0104 passed |
| `topk_distance_p99` | at most 0.10 | **0.1457 failed** | **0.1223 failed** |
| `argmax_match_rate` | at least 0.98 | 0.9871 passed | 0.9862 passed |
| `full_distance_mean` | at most 0.02 | 0.0150 passed | not evaluated |
| `full_distance_p99` | at most 0.10 | **0.1691 failed** | not evaluated |
| `confidence_difference_mean` | at most 0.02 | 0.0045 passed | not evaluated |
| `confidence_difference_p99` | at most 0.10 | 0.0371 passed | not evaluated |

Run on 2026-12-26 at `7f1afae758` in `dspark-capture/20261226/parity1`, on the CPU, with
`--max-verifies-per-session 40`: 840 verifies (4,200 positions) per capture for the top-K bars and 672 probed verifies
(3,360 positions). Both runs exit 1.

What the miss is, from CPU runs on the same captures (scripts and outputs are next to the reports):

- The server keeps the drafter's key and value rows in the paged FP8 store (`KVLayout.V4`: 448 e4m3 values with one
  power-of-two scale per 64, and 64 bf16 RoPE values), and the offline drafter attends over exact rows.
- Quantizing the offline rows the same way improves every figure and still misses the p99 bars: probe capture top-K
  0.0096 mean and 0.127 p99, full 0.0122 and 0.140, argmax 0.9919; served check capture top-K 0.0089 and 0.120.
- With FP8 rows, 0.1% of noise ahead of the quantizer moves the offline drafter's own output by 0.007 mean and 0.10
  p99 (0.3%: 0.010 and 0.135), so a copy that is not bit-identical upstream sits at or above the p99 limit.
- Rounding the offline activations to bf16 and fp16 as serving does changes nothing.
- Expected acceptance against the recorded target, 1,685 positions: served 0.8305, offline 0.8310, offline with FP8
  rows 0.8301. Offline minus served is +0.0005, with a 95% interval of 0.0011 that treats positions as independent.

**Second run: key rows through the FP8 store, the bars the owner set on 2026-12-27. Parity passes.**

| Parity bar | Limit | Probe capture | Served check capture |
|---|---|---|---|
| `topk_distance_mean` | at most 0.02 | 0.0096 passed | 0.0089 passed |
| `topk_distance_p99` | at most 0.20 | 0.1273 passed | 0.1196 passed |
| `argmax_match_rate` | at least 0.98 | 0.9919 passed | 0.9900 passed |
| `full_distance_mean` | at most 0.02 | 0.0122 passed | not evaluated |
| `full_distance_p99` | at most 0.20 | 0.1400 passed | not evaluated |
| `confidence_difference_mean` | at most 0.02 | 0.0035 passed | not evaluated |
| `confidence_difference_p99` | at most 0.10 | 0.0320 passed | not evaluated |
| `expected_acceptance_difference` | at most 0.005 | 0.00025 passed | not evaluated |

Run on 2026-12-27 at `e4fbb9abb7`, on the CPU, with the same captures, cache and `--max-verifies-per-session 40`
selection as the first run; the reports are `parity2-probe.json` and `parity2-driver.json` beside the first ones, and
both runs exit 0. Expected acceptance, over 2,327 positions of the 672 probed verifies: offline 0.8499, served 0.8502.

What this pass does and does not say:

- It is a pass under limits that were changed after the first result. Against the first run's 0.10 limits the two
  distance p99 values, 0.127 and 0.140, would still fail.
- The bars pool the five draft positions. The fifth position alone has a p99 of 0.24 (top-K) and 0.23
  (full-vocabulary) on the probe capture; the first has 0.05 and 0.06.
- The FP8 store's rounding is taken from the kernel source and has not been compared with what the kernel writes on
  the card.
- The served check capture has no probe arrays, so its full-distribution, confidence and acceptance bars are not
  evaluated; they rest on the probe capture alone.

Component results (the probe, the launch refusals, the decode tool with a stand-in decode, the offline drafter and the
parity tool on small synthetic models) are in the check receipts of F224's final gate. They say nothing about parity
with the served drafter.

## When the driver stops

It prints the reason and exits 1. Finished prompts keep their sessions and manifest lines, so rerun the same command
once the cause is fixed. Each new attempt of a prompt gets a new session id, `<prompt id>.a<n>`.

- **"left no session: ..."**: the recorder's reason, also in `$CAPTURE/unrecorded.jsonl`. A request capture cannot
  record (penalty, logit bias, custom processor, grammar) fails the same way again. Fix the prompt's settings and start
  a new capture directory, since the prompt list is tied to the old one.
- **"no reason was recorded"**: nothing was published within `--session-timeout-s`. Check the server log and that
  `--capture-dir` matches the arm's. A failed capture writer stops all writing: restart the arm.
- **"moved to rejected/"**: the session failed the reader's checks, or its prompt token count or response token ids
  did not match the reply. It is in `$CAPTURE/rejected/`, which the reader never reads; keep it for diagnosis. A rerun
  runs the prompt again. On resume, a published session that no longer loads is moved there too.
- **"differs from the list"**: the prompt file changed. Restore it, or use a new capture directory.
- **An HTTP or connection error**: check the server, restart it if needed, and rerun.

An aborted request or a stopped server can leave directories under `$CAPTURE/partial/`. The reader never accepts them.
