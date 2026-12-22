"""Matched-batch sensitivity checks and all-keep Gram sufficient statistics."""
import json
import os
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from razor_direct import MODEL, arm_env, checksum, load_layer, require, routed
from sglang.srt.calibration.razor_hope.oracle import alternatives, coefficients, losses, normalize


def batch(data, packed, direct=False, take=None, *, per_token=False):
    w13, w2, gate = packed
    x, original = data["x"], data["ids"].long()
    scores = F.softplus(x.float() @ gate[0].T).sqrt()
    selection = (scores + gate[1]).scatter(1, original, -torch.inf)
    backups = selection.argsort(dim=1, descending=True, stable=True)[:, :2]
    ids = torch.cat((original, backups), 1)
    slots, weights, sparse = alternatives(scores.gather(1, ids))
    # Preserve runtime cutoff decisions and pre-down weights even at ties.
    sparse[:, 0, :6] = data["weights"] * 1.5
    flat = ids.reshape(-1, 1)
    expanded = x.repeat_interleave(8, dim=0)
    from sglang.srt.layers.quantization.exl3.ops import Exl3RoutePlan, exl3_moe_accumulate_planned

    plan = Exl3RoutePlan.from_topk(flat)
    out = torch.zeros_like(expanded, dtype=torch.float32)
    exl3_moe_accumulate_planned(out, expanded, torch.ones_like(flat, dtype=torch.float32),
                               plan, w13, w2, 10., plan.experts)
    del expanded
    vectors = out.view(len(x), 8, -1)
    # At the all-keep parent the loss of doing nothing is exactly zero.
    # Use delta weights to avoid cancellation from subtracting three large norms.
    gram = losses(vectors, sparse, gram=True)
    require(torch.isfinite(gram).all() and (gram[:, 0] == 0).all(), "invalid Gram")
    if per_token and not direct:
        return ids, gram
    result = coefficients(ids[:take], gram[:take])
    if not direct:
        return result
    target = data["y"].float()
    cross = losses(vectors, sparse, target, gram=True)
    del vectors, out
    teacher = routed(x, original, data["weights"], w13, w2)
    require(torch.equal(teacher, target), "full batch replay drift")
    observed = torch.zeros_like(gram)
    for k in range(1, len(slots)):
        y = routed(x, ids[:, slots[k]], weights[:, k] / 1.5, w13, w2)
        observed[:, k] = (y - teacher).square().sum(1)
    require(torch.isfinite(observed).all(), "nonfinite direct")
    if per_token:
        return ids, observed
    return coefficients(ids[:take], observed[:take]), result, coefficients(ids[:take], cross[:take])


def compare(parts):
    from scipy.stats import spearmanr

    def singles(subset, arm):
        return sum(p[arm][1] for p in subset)

    direct = singles(parts, 0)
    counts = sum(p[0][3] for p in parts)
    supported = counts > 0
    train = singles(parts[:2], 0)
    held = singles(parts[2:], 0)
    eligible = (sum(p[0][3] for p in parts[:2]) >= 10) & (sum(p[0][3] for p in parts[2:]) >= 10)
    size = min(8, int(eligible.sum()) // 2)
    require(size > 0, "no supported shortlist")
    def choose(v):
        return v.masked_fill(~eligible, torch.inf).argsort(stable=True)[:size]
    ref = choose(train)
    result = dict(support=int(supported.sum()), shortlist=int(eligible.sum()), picks=size)
    for arm, name in [(1, "delta"), (2, "cross")]:
        approx = singles(parts, arm)
        choice = choose(singles(parts[:2], arm))
        bias = float((approx.sum()-direct.sum()) / direct.sum())
        rho = float(spearmanr(direct[supported], approx[supported]).statistic)
        regret = float((held[choice].sum()-held[ref].sum()) / held[ref].sum().clamp_min(1e-12))
        result[name] = dict(bias=bias, spearman=rho, single_shortlist_regret=regret,
                            passes=abs(bias) <= .02 and rho >= .98 and regret <= .02)
    return result


@torch.inference_mode()
def main(root, output):
    os.environ.update(arm_env.base_env())
    torch.set_float32_matmul_precision("highest")
    files = json.loads((root / "capture-8192/result.json").read_text())["files"]
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    with output.open("x") as stream:
        for layer in json.loads((root / "RUN.json").read_text())["direct_layers"]:
            packed = load_layer(MODEL, layer, index)
            parts = []
            for name in sorted(files):
                if name.startswith(f"layer-{layer:02}-"):
                    path = root / "capture-8192" / name
                    require(checksum(path) == files[name], name)
                    parts.append(batch(torch.load(path, map_location="cuda", weights_only=True), packed, True))
            del packed
            require(len(parts) == 4, "incomplete layer")
            report = dict(layer=layer, **compare(parts))
            print(json.dumps(report, allow_nan=False), file=stream, flush=True)
            print(report, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
