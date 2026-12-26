# DSPARK drafter training capture

A DSPARK arm with `--capture-dir` records, for each request, the target features the drafter reads, the target's
next-token distributions and the drafter's proposals. These tools run that arm, check what it wrote and time it.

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

The session files and `meta.json` are documented in [the reader's docstring](capture_reader.py).

## Disk use

A feature row is 30.7 KB. Of the prompt, only rows inside the drafter's attention window (128 rows today, read from
the draft model) are stored; generated tokens add one row each, except the last. A session's features are therefore
at most 30.7 KB x (window + generated tokens - 1). The other arrays are much smaller. Timing runs on a capture arm
write sessions too.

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
| Baseline 1 decode tok/s | pending |
| Capture-on decode tok/s | pending |
| Baseline 2 decode tok/s | pending |
| Capture against pooled baseline, and noise | pending |
| Driver run: every session loads | pending |

Component results (recorder, reader, driver and timing client against synthetic data and a fake server, and the
recipe comparison) are in the check receipts of F223's final gate. They say nothing about the served numbers.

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
