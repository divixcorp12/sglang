"""Replay the same chunk boundaries as streamed prefill. Diagnostic masks only."""
import json
import os
import sys
import time
from pathlib import Path

import torch

from razor_inventory import MODEL, require
from sglang.srt.calibration.razor_hope.capture import checksum
from sglang.srt.calibration.razor_hope.oracle import normalize, rank
from sglang.srt.calibration.razor_hope.replay import load_layer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/dsv41_baseline"))
import arm_env


def routed(x, ids, weights, w13, w2):
    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan, exl3_moe_accumulate_planned

    plan = Exl3RoutePlan.from_topk(ids)
    out = torch.zeros_like(x, dtype=torch.float32)
    exl3_moe_accumulate_planned(out, x, weights, plan, w13, w2, 10., plan.experts)
    return (out.to(x.dtype) * 1.5).float()


def challenge(ids):
    # Stress pair competition. Choose once from the first prompt only.
    pair = torch.triu_indices(6, 6, 1, device=ids.device)
    ordered = ids.long().sort().values
    keys = ordered[:, pair[0]] * 384 + ordered[:, pair[1]]
    return divmod(int(torch.bincount(keys.flatten(), minlength=384**2).argmax()), 384)


def layer_report(root, files, layer, index):
    start = time.monotonic()
    w13, w2, gate = load_layer(MODEL, layer, index)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    records = []
    pair = None
    for name in sorted(files):
        if not name.startswith(f"layer-{layer:02}-"):
            continue
        path = root / name
        require(checksum(path) == files[name], name)
        data = torch.load(path, map_location="cuda", weights_only=True)
        x, ids, weights = data["x"], data["ids"], data["weights"]
        require(torch.allclose(weights.sum(1), torch.ones(len(x), device=x.device), atol=1e-5), "scale")
        y = routed(x, ids, weights, w13, w2)
        reference = data["y"].float()
        record = dict(file=name, tokens=len(x), energy=float(reference.square().sum(dtype=torch.double)),
                      replay_error=float((y-reference).square().sum(dtype=torch.double)),
                      different_rows=int((y != reference).any(1).sum()))
        if layer in (17, 18):
            if pair is None:
                pair = challenge(ids)
            logits = x.float() @ gate[0].T
            damages = []
            affected = []
            for removed in ([pair[0]], [pair[1]], list(pair)):
                keep = torch.ones(384, dtype=torch.bool, device=x.device)
                keep[removed] = False
                alt, scores = rank(logits, gate[1], gate[2], torch.zeros(len(x), dtype=torch.bool,
                                    device=x.device), keep, width=6)
                changed = (~keep[ids.long()]).any(1)
                alt = torch.where(changed[:, None], alt, ids.long())
                new_weights = torch.where(changed[:, None], normalize(scores) / 1.5, weights)
                require(keep[alt].all(), "deleted expert selected")
                variant = routed(x, alt, new_weights, w13, w2)
                damages.append(float((variant-y).square().sum(dtype=torch.double)))
                affected.append(int(changed.sum()))
            record.update(affected=affected, damage=damages, interaction=damages[2]-sum(damages[:2]))
        records.append(record)
    result = dict(layer=layer, load_seconds=loaded-start, replay_seconds=time.monotonic()-loaded,
                  tokens=sum(r["tokens"] for r in records), rows_changed=sum(r["different_rows"] for r in records),
                  relative_l2=(sum(r["replay_error"] for r in records)/sum(r["energy"] for r in records))**.5,
                  pair=pair, records=records)
    if pair is not None:
        # Keep the challenge-selection prompt out of both estimation and evaluation.
        split = 1 + (len(records)-1)//2
        def rates(items):
            energy = sum(r["energy"] for r in items)
            return [sum(r["damage"][i] for r in items)/energy for i in range(3)]
        first, second, joint = rates(records[1:split])
        actual = rates(records[split:])[2]
        result.update(split=split, single_prediction=first+second, pair_prediction=joint, observed=actual)
    return result


@torch.inference_mode()
def main(out, count):
    os.environ.update(arm_env.base_env())
    root = out / f"capture-{count}"
    files = json.loads((root / "result.json").read_text())["files"]
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    layers = range(40) if count == 8192 else [17, 18]
    with (out / f"direct-{count}.jsonl").open("x") as stream:
        for layer in layers:
            result = layer_report(root, files, layer, index)
            require(result["tokens"] == count, "missing rows")
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            print(layer, result["rows_changed"], result["relative_l2"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
