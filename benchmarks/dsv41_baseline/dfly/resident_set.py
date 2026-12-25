"""Choose the DFLY draft experts that stay on the GPU: in each layer, the fewest that get the wanted share of its picks.

  python resident_set.py SOURCE OUT.json [--gpu-share 0.93] [--held-out SOURCE]
A SOURCE is a directory from arm.py's --draft-inputs-dir or a file from its --draft-routes-path. arm.py takes OUT.json
as --draft-resident-path. --held-out also prints the set's share on picks it was not built from.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from collections.abc import Mapping, Sequence

from sglang.srt.layers.moe.cpu_experts.draft_resident import top_n_resident_set, write_resident_set
from sglang.srt.speculative.dfly_components.dfly_routes import draft_input_rows, read_draft_inputs

# The share DSpark's production set reached on its calibration routes.
GPU_SHARE = 0.93


def read_routes(source: str) -> list[str]:
    """The source's picks as route-recorder lines."""
    if not os.path.isdir(source):
        with open(source) as routes:
            return routes.readlines()
    lines, layer = [], 0
    while draft_input_rows(source, layer):
        _, ids = read_draft_inputs(source, layer)
        lines.append(json.dumps({"layer": layer, "ids": ids.tolist()}))
        layer += 1
    return lines


def count_picks(lines: Sequence[str], source: str) -> dict[int, collections.Counter]:
    picks: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    for line in lines:
        record = json.loads(line)
        picks[record["layer"]].update(expert for row in record["ids"] for expert in row)
    if not picks:
        raise ValueError(f"{source} holds no expert picks")
    return dict(sorted(picks.items()))


def smallest_size(picks: collections.Counter, gpu_share: float) -> int:
    """How many of the most-picked experts it takes to receive ``gpu_share`` of the picks."""
    covered = 0
    for size, (_, count) in enumerate(picks.most_common(), start=1):
        covered += count
        if covered / picks.total() >= gpu_share:
            return size
    raise AssertionError("every expert together receives every pick")


def coverage(
    picks: Mapping[int, collections.Counter], stages: Mapping[int, Sequence[int]], layers: Sequence[int]
) -> float:
    resident = sum(picks[layer][expert] for layer in layers for expert in stages[layer])
    return resident / sum(picks[layer].total() for layer in layers)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--gpu-share", type=float, default=GPU_SHARE)
    parser.add_argument("--held-out")
    args = parser.parse_args(argv)
    if not 0 < args.gpu_share <= 1:
        raise ValueError(f"--gpu-share must be over 0 and at most 1, got {args.gpu_share}")

    lines = read_routes(args.source)
    sources = [("", count_picks(lines, args.source))]
    if args.held_out is not None:
        sources.append(("held out ", count_picks(read_routes(args.held_out), args.held_out)))
    sizes = {layer: smallest_size(picks, args.gpu_share) for layer, picks in sources[0][1].items()}
    stages = top_n_resident_set(lines, sizes)
    write_resident_set(
        args.out, stages, n=max(sizes.values()), source=f"{args.source}, {args.gpu_share} of each layer's picks"
    )

    rows = [(f"layer {layer}", [layer]) for layer in stages] + [("all layers", list(stages))]
    for name, layers in rows:
        shares = ", ".join(f"{label}{coverage(picks, stages, layers):.4f}" for label, picks in sources)
        print(f"{name}: {sum(sizes[layer] for layer in layers)} resident, share of picks {shares}")


if __name__ == "__main__":
    main()
