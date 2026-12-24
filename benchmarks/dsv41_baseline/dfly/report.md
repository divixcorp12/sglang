# DFly2 on DeepSeek V4.1 Flash: experimental delivery report (F220)

**Delivery is not complete.** No served measurement exists, so there is no
accept-length result, no gsm8k score, no timing and no ship or no-ship
recommendation. Production is not authorized to change, and neither is moving
draft experts into the expert engine's tiers.

Records: [evidence manifest](evidence-manifest.json),
[capability sites](capability-sites.json),
[regression selection](regression-selection.json).

## Blockers

- No hx check receipt id is linked. Test results and existing-test count
  comparisons are to be cited from F220's hx final-gate receipts; until then
  every manifest entry stays `pending`.

The served proofs have not been run; they are owner-started. The
[README](README.md) in this directory has the commands. The DFly2 section of
`DeepSeek-V4_1.mdx` (section 3.7, C8) exists and records the result as pending.

## Results

| Proof | Criterion | State |
|---|---|---|
| Component tests (CPU) | C2, C3 | pending receipt |
| Context parity, graph capture, real load, finite step (GPU) | C1, C3, C4 | pending receipt |
| Existing tests, branch against `cd42e9b091` | C7 | pending receipt |
| Launch and smoke, greedy and temperature 0.6 / top-p 0.95 | C1 | pending: not yet run (owner-started), see [README](README.md) |
| Accept length, DFLY and DSPARK | C5 | pending: not yet run (owner-started), see [README](README.md) |
| gsm8k, 200 examples | S§2 | pending: not yet run (owner-started), see [README](README.md) |
| Served A/B against `-prod` | C6 | pending, not admitted until the accept-length gate passes |
| Unchanged production | C7 | static search only; diff and checkout check pending |

The accept-length gate is **pending, not negative**. Milestone-2 work (packed
FP4 kernel, draft CUDA graph, timed arm) stays deferred: no parity or speed
claim is made. A result below DSPARK's at production sampling ends the work
there; a result at least equal admits milestone 2, and this report then needs
the optimization and A/B evidence.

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

- Confirm the 409,600-token KV pin on a real launch. DFLY takes the
  non-speculative answer from the post-capture KV sizing rule, unlike DSPARK;
  a missed pin is a failed launch.
- `HOT_GPU_MB` in `arm.py` is a starting value that has not been measured.
- The top-k capture's `max_rows` must cover the largest padded verify batch
  (batch bucket times 6): rows beyond it are dropped without an error.
