"""Make a DSpark draft resident-set file from a routes probe: each stage's N most-routed experts stay on the GPU.

  python analysis/dsv41-drive/dspark/draft_resident_set.py ROUTES.jsonl N OUT.json
N is one size for every stage, or one per stage from stage 0 up ("48,48,16").
ROUTES.jsonl is the output of the draft_routes_path of SGLANG_EXPERT_STREAM_TRACE (ab_cpu_draft.py's "routes" arm), or of
SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH for a DFLY drafter. The server reads OUT.json through SGLANG_EXPERT_STREAM_DRAFT_RESIDENT_PATH.
"""

import sys

from sglang.srt.layers.moe.cpu_experts.draft_resident import top_n_resident_set, write_resident_set


def main():
    routes, out = sys.argv[1], sys.argv[3]
    sizes = [int(size) for size in sys.argv[2].split(",")]
    with open(routes) as f:
        stages = top_n_resident_set(f, sizes[0] if len(sizes) == 1 else dict(enumerate(sizes)))
    write_resident_set(out, stages, n=max(sizes), source=routes)
    for layer, ids in stages.items():
        print(f"stage {layer}: {len(ids)} resident: {ids}")


if __name__ == "__main__":
    main()
