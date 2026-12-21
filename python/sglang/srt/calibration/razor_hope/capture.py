"""Per-instance SGLang forward hook. Only armed during a private prefill."""
import hashlib
from pathlib import Path

import torch


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def factory(config):
    root = Path(config["root"])
    layer = int(config["layer"])
    if not 0 <= layer < 40:
        raise ValueError("draft or unknown layer")
    index = 0

    def hook(module, inputs, output):
        nonlocal index
        if not (root / "armed").exists() or (inputs[0].is_cuda and torch.cuda.is_current_stream_capturing()):
            return
        x, routing = inputs[:2]
        if len(x) <= 1:
            return
        ids = routing.topk_ids
        weights = routing.topk_weights
        if ids.shape != (len(x), 6) or x.shape != output.shape or x.shape[1] != 5120:
            raise ValueError("unexpected expert dispatch")
        path = root / f"layer-{layer:02}-{index:06}.pt"
        payload = dict(x=x, ids=ids, weights=weights, y=output)
        with path.with_suffix(".tmp").open("xb") as f:
            torch.save({k: v.detach().to("cpu", copy=True).contiguous() for k, v in payload.items()}, f)
        path.with_suffix(".tmp").rename(path)
        index += 1

    return hook


def specs(root):
    return [dict(name=f"razor_{i}", target_modules=[f"model.layers.{i}.mlp.experts"],
                 hook_factory="sglang.srt.calibration.razor_hope.capture:factory",
                 config=dict(root=str(root), layer=i)) for i in range(40)]


def verify(root, tokens):
    records = {}
    for layer in range(40):
        count = 0
        for path in sorted(root.glob(f"layer-{layer:02}-*.pt")):
            data = torch.load(path, map_location="cpu", weights_only=True)
            if not all(torch.isfinite(v).all() for v in data.values()):
                raise ValueError(f"nonfinite {path}")
            ids = data["ids"]
            if ids.min() < 0 or ids.max() >= 384 or (ids.sort().values.diff() == 0).any():
                raise ValueError(f"illegal routes {path}")
            count += len(ids)
            records[path.name] = checksum(path)
        if count != tokens:
            raise ValueError(f"layer {layer} captured {count}, expected {tokens}")
    return records
