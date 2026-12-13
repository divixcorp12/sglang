"""Check SGLANG_TEST_EXPERT_VERIFY_DUMP_DIR's dumps: each layer's in-graph GPTQ INT3 MoE output against the CPU INT3
kernel (sglang.test.kernels.gptq_int3_gpu_reference) on the same fp16 input, routes and fp16 weights.

  python scripts/mimo/verify_dump_check.py DUMP_DIR --export EXPORT --sha256 SHA [--seqs 120-140] [--explain SEQ:LAYER]

Prints, per checked verify, its worst layers' relative L2 per token; --explain prints one layer's lanes and how well
each route's contribution, added or removed once, explains the layer's error.
"""

import argparse
import glob
import os
import re

import torch

from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES, ExportedExperts
from sglang.test.kernels.gptq_int3_gpu_reference import CpuInt3Reference, relative_l2

TOP_K = 8


def _seq_range(text: str) -> range:
    lo, _, hi = text.partition("-")
    return range(int(lo), int(hi or lo) + 1)


def _load_dumps(directory: str, seqs: range | None) -> dict[int, dict]:
    dumps = {}
    for path in sorted(glob.glob(os.path.join(directory, "verify-*.pt"))):
        seq = int(re.search(r"verify-(\d+)\.pt", path).group(1))
        if seqs is None or seq in seqs:
            dumps[seq] = torch.load(path, weights_only=False)
    return dumps


def _routes(layer: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Expert ids and fp16-rounded weights, [tokens, TOP_K] each."""
    tokens = layer["x16"].shape[0]
    routes = tokens * TOP_K
    ids = layer["lane_routes"][:routes].view(tokens, TOP_K)
    weights = layer["weight_sorted"].float()[layer["inv_order"][:routes]].view(tokens, TOP_K)
    return ids, weights


class LayerExperts:
    """One layer's experts of the export, loaded once, on the CPU INT3 kernel."""

    def __init__(self, export: ExportedExperts, layer_id: int, experts: list[int], threads: int):
        self.index = {e: i for i, e in enumerate(experts)}
        planes = [export.load(layer_id, e) for e in experts]
        slabs = {name: torch.stack([p[name] for p in planes]) for name in SLAB_NAMES}
        self.cpu = CpuInt3Reference(slabs, 0.0, threads=threads)

    def forward(self, x16: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        slots = ids.clone().apply_(lambda e: self.index[e] if e >= 0 else -1)
        return self.cpu.forward(x16, slots, weights)


def check(dumps: dict[int, dict], export: ExportedExperts, threads: int, bound: float, layers: range | None) -> None:
    layer_ids = sorted({lid for d in dumps.values() for lid in d["layers"] if layers is None or lid in layers})
    worst: dict[int, list[tuple[float, int, list[float]]]] = {seq: [] for seq in dumps}
    for layer_id in layer_ids:
        items = [(seq, d["layers"][layer_id]) for seq, d in dumps.items() if layer_id in d["layers"]]
        experts = sorted({int(e) for _, layer in items for e in _routes(layer)[0].flatten().tolist() if e >= 0})
        experts_ref = LayerExperts(export, layer_id, experts, threads)
        per_seq = {}
        for seq, layer in items:
            if float(layer["keep"][0]) <= 0.0:
                continue
            ids, weights = _routes(layer)
            want = experts_ref.forward(layer["x16"], ids, weights)
            rel = relative_l2(layer["out"], want).tolist()
            worst[seq].append((max(rel), layer_id, rel))
            per_seq[seq] = max(rel)
        flagged = {seq: round(v, 5) for seq, v in per_seq.items() if v > bound}
        print(f"layer {layer_id}: {len(experts)} experts, {len(items)} verifies, max rel "
              f"{max(per_seq.values(), default=0.0):.2e}, over bound {flagged}", flush=True)
    for seq in sorted(worst):
        rows = sorted(worst[seq], reverse=True)
        bad = [r for r in rows if r[0] > bound]
        d = dumps[seq]
        print(
            f"seq {seq} overflowed={d['overflowed']} positions={d['batch'].get('positions', torch.empty(0)).tolist()} "
            f"input_ids={d['batch'].get('input_ids', torch.empty(0)).tolist()} bad layers {len(bad)}; worst "
            + ", ".join(f"L{lid} {[round(v, 5) for v in rel]}" for _, lid, rel in rows[:3])
        )


def explain(dumps: dict[int, dict], export: ExportedExperts, threads: int, seq: int, layer_id: int) -> None:
    layer = dumps[seq]["layers"][layer_id]
    ids, weights = _routes(layer)
    experts = sorted({int(e) for e in ids.flatten().tolist() if e >= 0})
    ref = LayerExperts(export, layer_id, experts, threads)
    want = ref.forward(layer["x16"], ids, weights)
    diff = layer["out"].double() - want.double()
    torch.set_printoptions(linewidth=200)
    for name in sorted(layer):
        t = layer[name]
        if t.numel() <= 600 and name not in ("x16", "out"):
            print(f"{name}: {t.tolist()}")
    print(f"ids: {ids.tolist()}\nweights: {weights.tolist()}")
    print(f"rel L2 per token: {relative_l2(layer['out'], want).tolist()}")
    for t in range(ids.shape[0]):
        norm = diff[t].norm().item()
        if norm == 0.0:
            continue
        for k in range(TOP_K):
            if int(ids[t, k]) < 0:
                continue
            one = torch.full_like(ids, -1)
            one[t, k] = ids[t, k]
            c = ref.forward(layer["x16"], one, weights)[t].double()
            a = (diff[t] @ c / (c @ c)).item()
            left = (diff[t] - a * c).norm().item() / norm
            print(f"token {t} route {k} expert {int(ids[t, k])} w {weights[t, k]:.4f}: diff ~ {a:+.4f} x route, "
                  f"residual {left:.4f} of |diff| {norm:.4e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--export", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--seqs", type=_seq_range)
    parser.add_argument("--layers", type=_seq_range)
    parser.add_argument("--explain")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bound", type=float, default=1e-3)
    args = parser.parse_args()
    export = ExportedExperts(args.export, expected_manifest_sha256=args.sha256)
    if args.explain:
        seq, layer_id = (int(v) for v in args.explain.split(":"))
        explain(_load_dumps(args.directory, _seq_range(str(seq))), export, args.threads, seq, layer_id)
    else:
        check(_load_dumps(args.directory, args.seqs), export, args.threads, args.bound, args.layers)


if __name__ == "__main__":
    main()
