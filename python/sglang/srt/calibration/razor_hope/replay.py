"""Weighted eager EXL3 replay against captured routed outputs, one packed layer at a time."""
import json
import time

import torch
from safetensors import safe_open
from torch.nn import functional as F

from .capture import checksum
from .oracle import alternatives, coefficients, losses, normalize, rank


def load_layer(model, layer, index):
    from sglang.srt.layers.quantization.exl3.ops import Exl3Tensors

    handles = {}

    def tensor(name):
        key = f"layers.{layer}.ffn.{name}"
        filename = index[key]
        if filename not in handles:
            handles[filename] = safe_open(model / filename, framework="pt")
        return handles[filename].get_tensor(key).cuda()

    def projection(i, p):
        t = Exl3Tensors(*(tensor(f"experts.{i}.w{p}.{name}") for name in ("trellis", "suh", "svh")), True)
        if t.bits != (2 if 18 <= layer <= 22 else 3):
            raise ValueError("wrong bit width")
        return t

    return ([tuple(projection(i, p) for p in (1, 3)) for i in range(384)],
            [projection(i, 2) for i in range(384)],
            [tensor(f"gate.{key}").float() for key in ("weight", "bias", "bias_vl")])


def replay_layer(root, files, model, index, layer):
    from scipy.stats import spearmanr
    from sglang.srt.layers.quantization.exl3.ops import exl3_moe_loop

    start = time.monotonic()
    w13, w2, gate = load_layer(model, layer, index)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    totals = []
    errors = []
    drift = []
    mismatches = count = 0
    for filename in sorted(files):
        if not filename.startswith(f"layer-{layer:02}-"):
            continue
        if files[filename] != checksum(root / filename):
            raise ValueError("changed capture")
        data = torch.load(root / filename, weights_only=True, map_location="cuda")
        x = data["x"]
        ids, scores = rank(F.linear(x.float(), gate[0]), gate[1], gate[2],
                           torch.zeros(len(x), device=x.device, dtype=torch.bool),
                           torch.ones(384, device=x.device, dtype=torch.bool))
        mismatches += int((ids[:, :6].sort().values != data["ids"].sort().values).any(1).sum())
        count += len(x)
        # Bounded direct sample per chunk. This is not a full fast-path qualification.
        sample = torch.arange(0, len(x), max(1, len(x)//128), device=x.device)
        x, ids, scores = x[sample], ids[sample], scores[sample]
        slots, weights, sparse = alternatives(scores)
        original = data["weights"][sample]
        mass = original.float().sum(1)
        if torch.allclose(mass, torch.ones_like(mass), atol=.001):
            scale = 1.5
        elif torch.allclose(mass, torch.full_like(mass, 1.5), atol=.001):
            scale = 1.
        else:
            raise ValueError("unknown route scaling")
        teacher = (exl3_moe_loop(x, original, data["ids"][sample], w13, w2, 10.) * scale).float()
        drift.append((teacher - data["y"][sample].float()).norm() / teacher.norm().clamp_min(1e-12))
        direct = torch.stack([(exl3_moe_loop(x, weights[:, i] / scale, ids[:, slot], w13, w2, 10.).mul(scale).float()
                               - teacher).square().sum(1) for i, slot in enumerate(slots)], 1)
        vectors = exl3_moe_loop(x.repeat_interleave(8, 0), torch.ones_like(scores).reshape(-1, 1),
                                ids.reshape(-1, 1), w13, w2, 10.).reshape(len(x), 8, -1)
        approx = losses(vectors, sparse, teacher, gram=True)
        if not torch.isfinite(direct).all() or not torch.isfinite(approx).all():
            raise ValueError("nonfinite replay")
        totals.append((coefficients(ids, direct), coefficients(ids, approx)))
        errors.append((approx[:, 1:] - direct[:, 1:]).abs().flatten().cpu())
    actual, estimate = [[sum(chunk[arm][i] for chunk in totals) for i in range(5)] for arm in range(2)]
    support = actual[3] > 0
    rho = spearmanr(actual[1][support].numpy(), estimate[1][support].numpy()).statistic
    torch.save(dict(direct=actual, gram=estimate), root.parent / f"oracle-{count}" / f"sums-{layer}.pt")
    return dict(tokens=count, sample_tokens=int(actual[3].sum())//6, route_disagreements=mismatches,
                load_seconds=loaded-start, replay_seconds=time.monotonic()-loaded,
                relative_runtime_drift=float(torch.stack(drift).max()),
                single_bias=float((estimate[1]-actual[1]).sum()/actual[1].sum().clamp_min(1e-12)),
                absolute_error_p99=float(torch.cat(errors).quantile(.99)),
                supported_ids=int(support.sum()), spearman=float(rho) if rho == rho else None,
                peak_bytes=torch.cuda.max_memory_allocated())


@torch.inference_mode()
def compare(root, model, manifest):
    capture = json.loads((root / "result.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    result = {}
    for layer in manifest["direct_layers"]:
        torch.cuda.reset_peak_memory_stats()
        result[layer] = replay_layer(root, capture["files"], model, index, layer)
        print(layer, result[layer], flush=True)
    return dict(layers=result, verdict="inconclusive",
                reason="Eager sample only. Fused parity, vision and independent shortlist regret required.")
