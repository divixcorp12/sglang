"""CPU sanity check on checkpoint gates. Random inputs are never calibration data."""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from razor_inventory import MODEL, require
from sglang.srt.calibration.razor_hope.oracle import normalize, rank


def check():
    torch.manual_seed(1214)
    x = torch.randn(128, 5120)
    image = torch.arange(len(x)) % 2 == 1
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    result = {}
    for layer in range(40):
        prefix = f"layers.{layer}.ffn.gate."
        params = []
        for suffix in ("weight", "bias", "bias_vl"):
            key = prefix + suffix
            with safe_open(MODEL / index[key], framework="pt") as shard:
                params.append(shard.get_tensor(key).float())
        w, bias, vision = params
        logits = x @ w.T
        mask = torch.ones(384, dtype=torch.bool)
        ids, raw = rank(logits, bias, vision, image, mask)
        scores = torch.logaddexp(logits.double(), torch.zeros_like(logits).double()).sqrt()
        selection = scores + torch.where(image[:, None], vision, bias)
        reference = selection.topk(8).indices
        require(torch.equal(ids[:, :6].sort().values, reference[:, :6].sort().values), layer)
        weights = normalize(raw[:, :6])
        torch.testing.assert_close(weights.sum(1), torch.full((len(x),), 1.5))
        mask[ids[0, :2]] = False
        changed, _ = rank(logits, bias, vision, image, mask)
        require(mask[changed].all() and torch.equal(changed[0, :6], ids[0, 2:]), layer)
        result[layer] = dict(k=2 if 18 <= layer <= 22 else 3, removed=ids[0, :2].tolist(),
                             rerouted=int((changed[:, :6] != ids[:, :6]).any(1).sum()))
    return dict(scope="CPU random inputs, checkpoint gates only", layers=result)


if __name__ == "__main__":
    result = check()
    with Path(sys.argv[1]).open("x") as stream:
        json.dump(result, stream, indent=2)
