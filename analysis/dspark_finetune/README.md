# DSPARK drafter capture, parity, training and export

A DSPARK arm with `--capture-dir` records, for each request, the target features the drafter reads, the target's
next-token distributions and the drafter's proposals. These tools run that arm, check what it wrote and time it.
An offline PyTorch copy of the drafter loads a decoded cache of the served draft and is compared with what serving
recorded. A trainer fits that copy's non-expert weights on captured sessions, a dev report scores them, and an export
writes a draft directory that production's DSPARK recipe serves with only the draft path changed.

**Every served run needs the owner's yes first.** The request for it states the expected card hours and disk use. The
served run holds `rowimg-disk.lock` and then `cc-gpu.lock`, one server runs at a time, and it listens on port 30061.
The results of the served check and of parity are recorded below; the training steps have not been run. Before this
branch serves any further capture or evaluation, run step 1 of "Training steps" (the served load check).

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

`--dspark-draft-path DIR` serves another draft directory, such as an export, with production's recipe otherwise
unchanged. See the [arm README](../../benchmarks/dsv41_baseline/dfly/README.md).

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

### The trainer: `train_drafter.py`

The trainer, the dev report and the export default to `--device cpu`. A CPU run needs no GPU: put
`CUDA_VISIBLE_DEVICES=` (empty) before its command.

```bash
$PY analysis/dspark_finetune/train_drafter.py --capture-dir $TRAIN_CAPTURE [--capture-dir DIR ...] --cache $CACHE \
  --out $TRAIN --batch-size N --steps N --checkpoint-every N --dev-every N [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--capture-dir` | required, repeatable | capture directories; `fit-` prompt ids train, `dev-` ids only evaluate |
| `--cache` | required | dense cache of the served draft; its tensor digests are checked |
| `--out` | required | run directory, which the trainer creates |
| `--train` | `plain,main_proj,attention,shared_experts` | weight groups to fit; the others are frozen |
| `--device` | `cpu` | |
| `--expert-budget-gb` | 8 | bytes (GiB) the routed-expert provider keeps |
| `--batch-size` | required | anchors per step |
| `--steps` | required | total steps |
| `--lr` | 5e-5 | |
| `--warmup-steps` | steps // 20 | linear warm-up, then cosine to 0 |
| `--position-decay` | 0.8 | weight of draft position k is decay^k, normalised to mean 1 |
| `--tv-weight` | 0.9 | finite, non-negative coefficient of total variation in the training loss |
| `--seed` | 0 | order of the anchors |
| `--checkpoint-every` | required | in steps |
| `--dev-every` | required | in steps |
| `--log-every` | 10 | in steps |
| `--max-anchors-per-session` | 32 | cap of the trainer's own dev evaluation |

The routed experts, the input embedding and the output head are never trained.

The loss is `0.1 × cross_entropy + tv_weight × total_variation + confidence`. Total variation is half the L1
distance over the recorded top-K tokens and one bucket for the rest. Setting `--tv-weight 1.8` therefore gives
L1 a coefficient of 0.9 on those buckets. The logged component losses stay unweighted. A different TV weight
requires a new run directory. Existing runs use the default of 0.9.

Running the same command again continues from the latest checkpoint. A `train` line is also written before a
checkpoint of unreported steps, so the `train` lines of `metrics.jsonl` cover every step once. A finished run is
reported as complete. A `run.json` that differs from this run's record (another cache, capture, group or setting) is
refused with the field named, so a capture that gained sessions is refused too. SIGINT lets the current step finish and
writes a checkpoint. On the CPU a resumed run ends with the same weights, bit for bit, as an uninterrupted one.
**GPU resumes are not bit-identical.**

Use a learning rate of **3e-5 to 7.5e-5** for this fine-tune. A public fine-tune of a DSPARK drafter lost about 5% of
accept length at **3e-4**.

| Exit | Meaning |
|---|---|
| 0 | the run reached `--steps` |
| 1 | a loss or gradient norm was not finite; the step it names changed no weight |
| 2 | an input was refused |
| 130 | stopped by SIGINT |

The run directory and `metrics.jsonl` are documented in [the trainer's docstring](train_drafter.py), checkpoints in
[training_checkpoint.py](training_checkpoint.py), the sessions and anchors in [training_data.py](training_data.py).

### The dev report: `dev_report.py`

```bash
$PY analysis/dspark_finetune/dev_report.py --capture-dir DIR [--capture-dir DIR ...] --cache $CACHE \
  [--checkpoint $TRAIN/checkpoints/step-<8 digits>] --out $REPORT [--device cpu] [--expert-budget-gb 8] \
  [--max-anchors-per-session N]
```

It scores the cache's weights (`start`) and, with `--checkpoint`, the checkpoint's on the same anchors of the dev
sessions, with the key rows read through the FP8 store. Without `--max-anchors-per-session` it uses every usable
anchor. It refuses an `--out` that exists or lies inside an input. It exits 0 when the report is written and 2 when an
input is refused (no usable dev anchor included). The report's format is in [the module's docstring](dev_report.py).

**Choosing a checkpoint.** The metric is the expected tokens per verify over the `py` and `rs` groups together: their
means weighted by anchor count. The highest wins among the checkpoints whose `chat` figure is at least 98% of the
starting weights' on the same anchors. If none qualifies, choose none. You apply the rule from the reports; no tool
selects or deletes a checkpoint. Only dev sessions are used to choose; the held-out prompts are not used here.

### The export: `export_draft.py`

```bash
$PY analysis/dspark_finetune/export_draft.py --draft-dir $DRAFT --cache $CACHE \
  --checkpoint $TRAIN/checkpoints/step-<8 digits> --capture-dir $TRAIN_CAPTURE [--capture-dir DIR ...] \
  --out $EXPORT [--exllamav3-dir CHECKOUT] [--device cpu] [--calibration-anchors 4096] [--expert-budget-gb 8]
```

It writes a new draft directory: the tensors of the checkpoint's groups in the source's names, dtypes and storage
form, EXL3 ones quantized again at their own bit rate, and every other byte, the routed experts included, copied from
the source. It reads the result back and verifies it before renaming it to `--out`. `--exllamav3-dir` (a checkout with
its extension built) is required when a trained group holds an EXL3 matrix and refused when none does.

EXL3 matrices are calibrated on the fit anchors of `--capture-dir`, never on dev sessions: the first
`--calibration-anchors` of a fixed permutation (all of them when fewer). Change that option to change the calibration
sample.

It refuses an `--out` or `<out>.partial` that exists or lies inside an input, a `--draft-dir` that is not the draft the
cache was decoded from, and a checkpoint that does not fit the cache. A failed export leaves `<out>.partial`, which the
next run refuses: delete it before retrying.

| Exit | Meaning |
|---|---|
| 0 | `--out` is written and verified |
| 1 | verification failed; nothing is at `--out` |
| 2 | an input was refused |

`export-report.json` in the new directory gives each written group's bit rate and weight error. Its format is in
[the export's docstring](export_draft.py) and [export_tensors.py](export_tensors.py).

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

## Training and export: memory and disk

These are estimates derived from tensor sizes, not measurements.

Memory on the training device, with all four groups (636 M trained elements):

- fp32 parameter, gradient and two AdamW moments per trained element: about **10 GB**. A frozen group costs only its
  parameters.
- the fp32 input embedding and output head (129,280 x 5,120 each): about 5 GB.
- the routed experts the provider keeps: `--expert-budget-gb`, 8 by default.
- activations, which grow with `--batch-size` and are not measured. Start small.

The export does not hold an optimizer, but holds the input Hessians of the EXL3 matrices, float64 [in, in] each: about
1.9 GB for the feature projection and 0.2 GB for each matrix fed by the 5,120-wide hidden state, about 5 GB with all
groups.

Disk:

- A checkpoint is about **7.6 GB** with all groups (12 bytes per trained element). Every checkpoint is kept, so size
  `--checkpoint-every` for the free space.
- An export is the size of the source draft, about 7 GB.
- The decoded cache of a draft is about **29 GB**, and an export needs its own to be evaluated.

Every start of the trainer reads the whole capture (to check its sessions) and the whole cache (to check digests); the
export and the dev report do the same.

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

## Training steps

Four steps on real weights, run by the operator on divix01 in a private worktree at this branch's commit, never by a
task or a check. **Each needs the owner's own yes before it starts**; a yes for one is not a yes for the next. The
card times and disk figures below are estimates for the request, not measurements. Only one job holds the card. Read
"Before a run" in the [arm README](../../benchmarks/dsv41_baseline/dfly/README.md) first. Set the variables of the
served check and of the parity steps above, and:

```bash
DISK_LOCK=/data/models/slang/nvfp4-work/rowimg-disk.lock
EXLLAMA=/data/models/slang/nvfp4-work/exllamav3
TRAIN_CAPTURE=<capture directory whose prompt ids begin fit- and dev->
TRAIN=$OUT/train
EXPORT=$OUT/export-draft
EXPORT_CACHE=$OUT/export-cache
```

`$CACHE` is the decoded cache of the parity steps' "Decode". Steps 2 and 3 need `$TRAIN_CAPTURE`: the trainer ignores
any other prompt id, so the 20 check prompts' captures do not serve. Capturing it is its own served run (the arm and
the driver above) with its own yes, and this section does not include it. The held-out prompts are not used here.

In steps 2 and 3 the commands that use the card take `rowimg-disk.lock` and then `cc-gpu.lock`, with no server
running. In steps 1 and 4 `arm.py` takes both locks itself: do not wrap it in `flock`.

### 1. Served load check of production's own draft

Production's draft directory goes through this branch's stricter draft loader. **Do this before the branch serves any
capture or evaluation. It needs the card and the owner's yes.** State in the request: at most the hour of card time of
one arm start with the smoke check and 20 prompts (this step sends no prompt list), and no disk beyond the run
directory's logs and report.

```bash
$PY $DFLY/arm.py DSPARK --run-dir $OUT/load-check
# second shell, after /health answers
CUDA_VISIBLE_DEVICES= taskset -c 22-25 $PY $DFLY/measure.py smoke --run-dir $OUT/load-check
```

Then stop the server. It passes when the server becomes healthy and the smoke check passes. If the loader refuses the
draft, its message names the tensors, and the branch serves no capture and no evaluation until that is resolved.

### 2. Short training run

**Needs the card and the owner's yes.** State in the request: up to an hour of card time and, with one checkpoint,
about 8 GB of disk.

```bash
flock $DISK_LOCK flock $GPU_LOCK taskset -c 0-27,56-83 $PY $FT/train_drafter.py --capture-dir $TRAIN_CAPTURE \
  --cache $CACHE --out $TRAIN --device cuda --batch-size 4 --steps 200 --checkpoint-every 200 --dev-every 100
```

Report, from the `train` lines of `$TRAIN/metrics.jsonl`, steps per second (`anchors_per_second` over the batch size)
and the expert provider's miss rate (`expert_misses` over `expert_hits` plus `expert_misses`).

### 3. Export, decode and dev report

**Needs the card and the owner's yes.** State in the request: up to two hours of card time and about 36 GB of disk (the
export about 7 GB and its decoded cache about 29 GB).

```bash
flock $DISK_LOCK flock $GPU_LOCK taskset -c 0-27,56-83 $PY $FT/export_draft.py --draft-dir $DRAFT --cache $CACHE \
  --checkpoint $TRAIN/checkpoints/step-00000200 --capture-dir $TRAIN_CAPTURE --out $EXPORT \
  --exllamav3-dir $EXLLAMA --device cuda
flock $DISK_LOCK flock $GPU_LOCK taskset -c 0-27,56-83 env SGLANG_EXL3_SRC=$EXLLAMA \
  $PY $FT/dense_cache.py --draft-dir $EXPORT --target-dir $TARGET --out $EXPORT_CACHE
flock $DISK_LOCK flock $GPU_LOCK taskset -c 0-27,56-83 $PY $FT/dev_report.py --capture-dir $TRAIN_CAPTURE \
  --cache $EXPORT_CACHE --out $OUT/dev-export.json --device cuda
```

The last report's `start` section is the exported draft. For the served draft and the checkpoint before export, run
`dev_report.py` with `--cache $CACHE --checkpoint $TRAIN/checkpoints/step-00000200` on the same capture, with the
same lock prefix, `--device cuda` and its own `--out`.

### 4. Served smoke check of the export

**Needs the card and the owner's yes.** State in the request: at most an hour of card time, and no disk beyond the run
directory's logs and report.

```bash
$PY $DFLY/arm.py DSPARK --dspark-draft-path $EXPORT --run-dir $OUT/export-smoke
# second shell, after /health answers
CUDA_VISIBLE_DEVICES= taskset -c 22-25 $PY $DFLY/measure.py smoke --run-dir $OUT/export-smoke
```

Stop the server afterwards. This checks that the export serves; it is not a measurement of its speed or acceptance.

### Results

| Step | Result |
|---|---|
| 1. Load check of production's draft: healthy and smoke passes | Passed 2026-12-29 on divix01 at `a9a6675d03`. The EXL3 draft loaded, `/health` returned 200 on port 30061, and smoke exited 0. Report at `/data/models/slang/nvfp4-work/dspark-train/20261229-step1/load-check/smoke-20261229-025358.json`. |
| 2. Training run: steps per second | 2.289 (200 steps in 87.36 s of training, batch size 4). The run took 18 min 10 s including startup, dev and checkpointing. Exit 0. |
| 2. Training run: expert provider miss rate | 11.20% (3,014 misses and 23,900 hits across the 20 train rows, excluding dev). |
| 2. Frozen-group control | 2.431 steps/s (200 steps in 82.25 s of training), 10.82% expert misses (2,932 misses, 24,176 hits). Exit 0 after 16 min 46 s overall. |
| 2. Frozen groups, 2,000 steps | 2.313 steps/s (864.67 s of training), 11.85% expert misses (32,412 misses, 241,006 hits). Exit 0 after 37 min 35 s overall. |
| 2. Frozen groups, 2,000 steps at 1e-5 with TV weight 1.8 | 2.341 steps/s (854.25 s of training), 11.52% expert misses (31,465 misses, 241,601 hits). Exit 0 after 36 min 50 s overall. |
| 3. Export: exit code and verified tensors | pending |
| 3. Decode of the export | pending |
| 3. Dev report on the export | pending |
| 4. Smoke check of the exported directory | pending |

Step 2 ran on divix01 on 2026-12-29 at `a9a6675d03` with the command above and default peak LR 5e-5.
The run directory is `/data/models/slang/nvfp4-work/dspark-train/20261229-step2/train`. All weights and optimizer
tensors in `checkpoints/step-00000200` were finite. The trainer's capped dev evaluation (32 anchors per session
at most) showed lower expected tokens per verify in every group. These are offline estimates before export.

| Dev group | Start | Step 100 | Step 200 |
|---|---:|---:|---:|
| Python | 4.490 | 4.142 | 4.223 |
| Rust | 4.330 | 4.019 | 4.091 |
| Chat | 3.338 | 3.169 | 3.203 |

The 2026-12-29 control used the same Step 2 command and commit, adding `--train plain,shared_experts` and setting
`TRAIN=/data/models/slang/nvfp4-work/dspark-train/20261229-step2-frozen/train`. This froze the `attention` and
`main_proj` groups. Attention sinks and Q/K normalization weights belong to `plain` and remained trainable.
All other run record fields matched. Replaying the sampler produced the same 800 anchor indices in order.
The starting dev reports matched exactly. The control saved 41 plain and 9 shared-expert tensors (177,326,946
parameters). All checkpoint weights and optimizer tensors were finite.

| Capped dev group | Start | Control step 100 | Control step 200 | Control change from start |
|---|---:|---:|---:|---:|
| Python | 4.4899 | 4.4597 | 4.4598 | −0.67% |
| Rust | 4.3304 | 4.3014 | 4.3079 | −0.52% |
| Code combined, weighted by anchor count | 4.4101 | 4.3805 | 4.3838 | −0.60% |
| Chat | 3.3379 | 3.3261 | 3.3296 | −0.25% |

At step 200 the combined code decline narrowed from 5.73% to 0.60%. Neither run improved on the starting
weights on this capped dev sample. These results do not measure served speed or held-out acceptance.

### Frozen groups over 2,000 steps

On 2026-12-29, divix01 ran the Step 2 trainer at `a9a6675d03` from the original cached weights in a fresh directory.
The trainer held the disk and GPU locks in that order. The run used 37 min 35 s of its 45 min budget and 8.0 GiB.

```bash
TRAIN=/data/models/slang/nvfp4-work/dspark-train/20261229-frozen-2000/train
flock $DISK_LOCK flock $GPU_LOCK timeout -s INT -k 25s 2670s taskset -c 0-27,56-83 $PY -u $FT/train_drafter.py \
  --capture-dir $TRAIN_CAPTURE --cache $CACHE --out $TRAIN --device cuda --batch-size 4 --steps 2000 \
  --checkpoint-every 500 --dev-every 500 --train plain,shared_experts --lr 5e-5
```

The starting dev report matched the 200-step control exactly. Replaying the sampler gave 8,000 distinct anchor
indices with the same first 800 in order. The longer schedule used 100 warmup steps instead of 10, so the comparison
changes both exposure and learning-rate schedule. All four checkpoints had the expected sampling positions,
41 plain and 9 shared-expert tensors, and finite weights and optimizer state.

| Step | Python | Rust | Combined code | Code change | Chat | Chat change |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.4899 | 4.3304 | 4.4101 | — | 3.3379 | — |
| 500 | 4.4050 | 4.2559 | 4.3305 | −1.81% | 3.2998 | −1.14% |
| 1,000 | 4.4033 | 4.2680 | 4.3356 | −1.69% | 3.2780 | −1.79% |
| 1,500 | 4.4309 | 4.2887 | 4.3598 | −1.14% | 3.2824 | −1.66% |
| 2,000 | 4.4345 | 4.2893 | 4.3619 | −1.09% | 3.2896 | −1.45% |

These are capped offline dev estimates of tokens per verify. Combined code weights Python and Rust by anchor count.
All four checkpoints retained at least 98% of starting chat performance on this sample. Step 2,000 had the best
combined code score of these four, below both the 200-step control (4.3838) and the starting weights (4.4101).

### Frozen groups over 2,000 steps at 1e-5

On 2026-12-29, divix01 repeated the preceding command at `a9a6675d03` with `--lr 1e-5` and a fresh
`TRAIN=/data/models/slang/nvfp4-work/dspark-train/20261229-frozen-2000-lr1e-5/train`. All other recorded settings
matched, including the 100-step warmup. The starting dev reports matched exactly. Replaying both samplers gave
the same 8,000 distinct anchor indices in order. Each logged learning rate was one fifth of the previous run's.

| Step | Python | Rust | Combined code | Code change | Chat | Chat change |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.4899 | 4.3304 | 4.4101 | — | 3.3379 | — |
| 500 | 4.4778 | 4.3135 | 4.3956 | −0.330% | 3.3370 | −0.028% |
| 1,000 | 4.4844 | 4.3192 | 4.4018 | −0.189% | 3.3376 | −0.009% |
| 1,500 | 4.4859 | 4.3267 | 4.4063 | −0.087% | 3.3362 | −0.051% |
| 2,000 | 4.4854 | 4.3262 | 4.4058 | −0.098% | 3.3377 | −0.007% |

The best capped dev code estimate was at step 1,500. All four checkpoints improved on the corresponding 5e-5
checkpoint and remained below the starting code score. No held-out or served performance was measured.

The trainer exited 0 after 37 min 27 s within the 45 min budget. The run used 8.0 GiB. Training took 866.43 s
(2.308 steps/s) with 31,532 expert misses and 241,558 hits (11.55% misses). All four checkpoints had the expected
sampling positions and the same 50 weight names as the 5e-5 run. All weights and optimizer tensors were finite.

### Frozen groups over 2,000 steps at 1e-5 with TV weight 1.8

On 2026-12-29, divix01 ran the preceding 1e-5 command at `f4ba8b108d` with `--tv-weight 1.8` and a fresh
`TRAIN=/data/models/slang/nvfp4-work/dspark-train/20261229-frozen-2000-lr1e-5-tv1.8/train`. Only the TV
coefficient differed in the run records. The starting dev report and all 200 logged learning rates matched.
Replaying the samplers gave the same 8,000 distinct anchor indices in order. The run used 8.0 GiB and finished
within the 45 min budget. Each checkpoint had the expected sampling position, 41 plain and 9 shared-expert
weight tensors, and 150 optimizer tensors. All were finite.

The table reports capped offline dev estimates of tokens per verify. Combined code weights Python and Rust
by anchor count. The TV 0.9 comparison uses the 1e-5 checkpoint at the same step.

| Step | Python | Rust | Combined code | Code vs start | Code vs TV 0.9 | Chat | Chat vs start |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.4899 | 4.3304 | 4.41015 | — | — | 3.3379 | — |
| 500 | 4.4766 | 4.3156 | 4.39606 | −0.319% | +0.010% | 3.3412 | +0.098% |
| 1,000 | 4.4837 | 4.3226 | 4.40317 | −0.158% | +0.030% | 3.3364 | −0.045% |
| 1,500 | 4.4877 | 4.3288 | 4.40822 | −0.044% | +0.043% | 3.3395 | +0.048% |
| 2,000 | 4.4894 | 4.3302 | 4.40978 | −0.008% | +0.090% | 3.3405 | +0.077% |

Step 2,000 had the highest code score in this run. All four code scores exceeded their TV 0.9 counterparts
and remained below the starting score. Across the 200 training intervals, mean unweighted TV fell from 0.197095
to 0.196442 and cross-entropy rose from 0.832639 to 0.845090. These small dev differences come from a single
paired run. No export, held-out evaluation or served measurement was performed.

Component results (trainer, dev report, export, arm option and draft load check, on synthetic drafts and sessions) are
in the check receipts of F225's final gate. They say nothing about the real weights or the served numbers, and do not
show that production's draft loads.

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
