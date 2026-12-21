"""Independently check all captured text routes, chunks, outputs and support counts."""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from razor_inventory import MODEL, digest, require
from sglang.srt.calibration.razor_hope.capture import checksum
from sglang.srt.calibration.razor_hope.oracle import normalize, rank


def read(path):
    return json.loads(path.read_text())


def timing(root, count):
    requests = read(root / "result.json")["requests"]
    seconds = sum(r["seconds"] for r in requests)
    return dict(seconds=seconds, prompt_tokens_per_wall_second=count / seconds,
                resources=read(root / "resources.json"))


def audit(out, count):
    run = read(out / "RUN.json")
    require(checksum(out / "corpus.json") == run["corpus"], "corpus drift")
    require(checksum(out / "inventory.json") == run["inventory"], "inventory drift")
    inventory = read(out / "inventory.json")
    for name, expected in inventory["hashes"].items():
        require(digest(MODEL / name) == expected, name)
    corpus = read(out / "corpus.json")[:4 if count == 8192 else 49]
    require(sum(len(h["ids"]) for h in corpus) == count, "wrong count")
    baseline = out / f"baseline-{count}"
    capture = out / f"capture-{count}"
    a = read(baseline / "result.json")["requests"]
    b = read(capture / "result.json")
    require(len(a) == len(b["requests"]) == len(corpus), "incomplete histories")
    require(len(b["files"]) == 40 * len(a), "missing or extra captures")
    same = 0
    logprob = []
    for left, right in zip(a, b["requests"], strict=True):
        require(len(left["output"]) == len(right["output"]) == 8, "short output")
        same += sum(x == y for x, y in zip(left["output"], right["output"], strict=True))
        for x, y in zip(left["logprobs"], right["logprobs"], strict=True):
            logprob.append(abs(x[0] - y[0]))
    require(len(logprob) == 8 * len(a), "incomplete log probabilities")
    index = read(MODEL / "model.safetensors.index.json")["weight_map"]
    layers = []
    for layer in range(40):
        prefix = f"layers.{layer}.ffn.gate."
        params = []
        for key in (prefix + "weight", prefix + "bias"):
            with safe_open(MODEL / index[key], framework="pt") as shard:
                params.append(shard.get_tensor(key).float())
        weight, bias = params
        support = torch.zeros(384, dtype=torch.long)
        pairs = torch.zeros(384, 384, dtype=torch.long)
        histories = torch.zeros_like(support)
        mismatch = 0
        largest_gap = error = energy = 0.
        for i, item in enumerate(corpus):
            name = f"layer-{layer:02}-{i:06}.pt"
            require(checksum(capture / name) == b["files"][name], name)
            data = torch.load(capture / name, weights_only=True, map_location="cpu")
            x = data["x"].float()
            require(len(x) == len(item["ids"]), name)
            ids, scores = rank(x @ weight.T, bias, bias, torch.zeros(len(x), dtype=torch.bool),
                               torch.ones(384, dtype=torch.bool))
            actual, order = data["ids"].long().sort()
            expected, positions = ids[:, :6].sort()
            differ = (expected != actual).any(1)
            mismatch += int(differ.sum())
            if differ.any():
                boundary = scores + bias[ids]
                largest_gap = max(largest_gap, float((boundary[differ, 5] - boundary[differ, 6]).max()))
            if (~differ).any():
                observed = data["weights"].gather(1, order)
                reference = (normalize(scores[:, :6]) / 1.5).gather(1, positions)
                error = max(error, float((observed - reference)[~differ].abs().max()))
            counts = actual.flatten().bincount(minlength=384)
            support += counts
            histories += counts > 0
            j, k = torch.triu_indices(6, 6, 1)
            pairs += (384 * actual[:, j] + actual[:, k]).flatten().bincount(minlength=384**2).view(384, 384)
            energy += float(data["y"].float().square().sum(dtype=torch.double))
        require(support.sum() == count * 6 and pairs.sum() == count * 15, "count mismatch")
        layers.append(dict(layer=layer, support=support.tolist(), histories=histories.tolist(),
                           coactive_pairs=int((pairs > 0).sum()), energy=energy,
                           different_sets=mismatch, max_cutoff_gap=largest_gap, max_weight_error=error))
        print(layer, mismatch, largest_gap, error, flush=True)
    return dict(manifest=checksum(out / "RUN.json"), tokens=count, layers=layers,
                same_generated=same, generated=len(logprob), max_logprob_delta=max(logprob),
                baseline=timing(baseline, count), capture=timing(capture, count))


if __name__ == "__main__":
    root, size = Path(sys.argv[1]), int(sys.argv[2])
    result = audit(root, size)
    with (root / f"audit-{size}.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
