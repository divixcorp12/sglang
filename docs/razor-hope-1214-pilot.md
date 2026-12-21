# RAZOR-HOPE 1214 EXL3 pilot on divix01

**Decision** — Text prefill capture and full-chunk weighted replay passed the checks below. Keep all 384 experts. The sampled Gram shortcut, decode reproducibility and pruning quality remain unqualified.

## Measurements

The paired runs used the local 2.9 bpw export, with DSpark disabled. A single RTX 5090 ran the private SGLang target. The 49 synthetic code and math prompts are truncated prefixes of generated numerical problems, 48 × 2,048 and one × 1,696 tokens. The first four are the 8K subset. Eight greedy output tokens per request are excluded from capture. These data cannot establish performance on real agent histories, long contexts or vision.

| Arm | Prompt tokens | Request seconds | Input tokens/s | Sampled peak GPU MiB | Minimum free MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 8,192 | 48.79 | 167.91 | 27,059 | 5,113 |
| Capture | 8,192 | 54.98 | 149.00 | 27,089 | 5,083 |
| Baseline | 100,000 | 590.43 | 169.37 | 27,213 | 4,959 |
| Capture | 100,000 | 689.95 | 144.94 | 27,293 | 4,879 |

Timing sums client request durations including decode and excludes startup, explicit cache flushes, final checksumming and offline analysis. Capture added 16.85% request time at 100K. The 1,960 activation files totaled 76.48 GiB. The 100K capture process group reached 127.06 GiB summed RSS, which can double-count shared pages. Device-wide samples include warm-up and may miss shorter spikes. These are single paired runs with no cold/warm replication.

## Correctness and limits

* The first generated token and its returned log probability matched exactly on every prompt at both sizes. This is not a full vocabulary logit check. Later decode varied. At 8K, 19/32 generated IDs matched between arms and 16/32 matched between two uninstrumented runs. At 100K, 217/392 matched and only 2/49 completions matched in full. Decode requires a separate investigation before quality comparisons.
* Replay using captured IDs and weights at original prefill batch sizes reproduced all 327,680 routed output rows exactly at 8K and all 200,000 rows tested on layers 17 and 18 at 100K. Runtime weights sum to one. This path applies the 1.5 factor after BF16 conversion.
* Independent CPU selection using checkpoint gates differed on 4/327,680 and 52/4,000,000 token-layer sets. Maximum sixth-to-seventh score gaps among mismatches were 9.54e-7 and 3.82e-6. Runtime decisions remain authoritative. Exact tie handling across kernels is unverified.
* All 40 layers contributed 100,000 rows each, totaling 24 million routed selections. Of 15,360 layer-specific IDs, 4,723 never activated. Distinct coactive pairs per layer ranged from 2,646 to 16,020 out of 73,536. Do not infer safety from missing observations.
* The sampled eager replay used 512 rows per selected layer and drifted from the original full batches. Single-score Spearman fell below 0.98 on layers 1 (0.9594) and 39 (0.9170). The sampled Gram comparison is inconclusive. No held-out shortlist regret gate passed. Use full-chunk direct replay for these diagnostics.

## Two diagnostic deletions

For each layer the first prompt selected its most coactive pair. The next 24 prompts estimated normalized damage and the final 24 evaluated it. The single prediction sums individual damage estimates. The pair prediction includes the signed interaction. Damage is summed squared routed-output difference divided by original routed energy, at fixed captured inputs. Scores were recomputed only for affected routes and the original batch shape was retained.

| Layer | K | Original IDs | Single | Pair | Observed |
| --- | ---: | --- | ---: | ---: | ---: |
| 17 | 3 | 105, 285 | 0.288845 | 0.303554 | 0.301740 |
| 18 | 2 | 28, 271 | 0.078556 | 0.081097 | 0.080527 |

The pair estimate was closer in both examples. These are two stress tests on synthetic histories, with no global mask, independent benchmark, convergence study, export or deployment decision.

## Provenance and reproduction

The pilot worktree on divix01 is `/data/models/slang/nvfp4-work/wt-razor1214-pilot` at `061cde8ced6eadd817ec82831507a9b3a0eb7a6e`. The audit worktree is `/data/models/slang/nvfp4-work/wt-razor1214-audit` at `616b8ff26bb56e9b5bee381b73fcd7e6ca2a5d26`. The initial independent audit used `21f9907b94`. The audit script did not change between these revisions.

Evidence lives in `/mnt/nvme4/nvfp4-work/razor1214/v3` on divix01. See `RUN.json`, `corpus.json`, `tests.log`, `baseline-*/result.json`, `capture-*/result.json`, `resources.jsonl` within each arm, `repeat/baseline-8192`, `audit-{8192,100000}.json`, `oracle-8192/result.json` and `direct-{8192,100000}.jsonl`. The manifest SHA-256 is `e354b9e57f4c74be33ec15c9bf418d9841858dab6981d1e918e69c98f1b8be72`. The parent directory retains the verified inventory, auxiliary hashes and earlier attempts. Exclude those earlier serving runs from timing and correctness comparisons.

The fork's bounded decoder replay skipped all but 128 positions past layer 20. The final private recipe disabled it, hierarchical cache and the dependent layer-major driver. It used an 8,192 context, 16,384 total-token cap, 10,752 MiB hot expert budget and 0.73 static fraction. This is a full-row server capture, not the proposed standalone layer-major loader. Never extrapolate serving throughput from it.

The following CPU selection passed six tests with one unknown pytest asyncio_mode option warning in the pilot worktree.

```bash
PYTHONPATH="$PWD/python" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 taskset -c 0-51,56-107 \
  /data/models/slang/.venv-upstream/bin/python -m pytest \
  test/registered/unit/razor_hope/test_oracle.py test/registered/unit/razor_hope/test_capture.py -q -p no:randomly
```

Use a fresh output directory containing the pinned inventory for any new run. Verify HEAD, import path, model and auxiliary hashes, available resources and port 31984 first. Use the fork's divix01 protocol with disk lock before GPU lock. Server arms use cores 0-5,56-61 so the expert engine can assign its own threads. Wait for the listening socket and TIME-WAIT entries to clear between arms. Run the CPU prepare stage before baseline and capture for each size. Run the sampled oracle at 8K only. Run the independent audit with CUDA hidden and the direct script on cores 0-27,56-83 under both locks. The latter two scripts take the run directory and token count as positional arguments. No service, checkpoint, or production recipe change is needed.
