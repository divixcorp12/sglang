"""A small sealed MiMo-style GPTQ INT3 export on disk, for tests of what reads one (``ExportedExperts``, row images).

The layout and manifest are the real export's (``experts/layer-LL/expert-EEE/weights.safetensors`` under an
``export-manifest.json`` that lists each payload's size and SHA-256); only the dims and counts are small.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch

POLICY = {"quant_method": "gptq", "bits": 3, "group_size": 128, "sym": True, "desc_act": False}


def pack(code: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """GPTQ's 3-bit stream along ``dim`` (32 codes in 3 int32 words), written by a slow independent loop."""
    a = code.movedim(dim, 0).numpy().astype(np.uint32)
    out = np.zeros((len(a) * 3 // 32, *a.shape[1:]), dtype=np.uint32)
    for index, row in enumerate(a):
        word, shift = divmod(index * 3, 32)
        out[word] |= row << shift
        if shift > 29:
            out[word + 1] |= row >> (32 - shift)
    return torch.from_numpy(out.view(np.int32)).movedim(0, dim).contiguous()


def projection(n: int, k: int, seed: int) -> dict[str, torch.Tensor]:
    """Canonical GPTQ tensors of an ``n``-output, ``k``-input projection: random codes, signed nonzero scales."""
    rng = torch.Generator().manual_seed(seed)
    code = torch.randint(0, 8, (n, k), dtype=torch.uint8, generator=rng)
    scale = ((torch.rand((k // 128, n), generator=rng) + 0.1) * 0.02).half()
    scale[:, ::2] *= -1
    return dict(
        qweight=pack(code.t()),
        qzeros=pack(torch.full((k // 128, n), 3, dtype=torch.uint8), 1),
        scales=scale,
        g_idx=torch.arange(k, dtype=torch.int32) // 128,
    )


def write_fake_int3_export(
    root: str, *, layers: list[int], experts: int, hidden: int = 256, intermediate: int = 128
) -> str:
    """Write the export under ``root`` and return its manifest's SHA-256 (what a caller must trust)."""
    from safetensors.torch import save

    files = {}
    for layer in layers:
        for expert in range(experts):
            seed = 1000 * layer + 10 * expert
            dims = {"gate_proj": (intermediate, hidden), "up_proj": (intermediate, hidden), "down_proj": (hidden, intermediate)}
            prefix = f"model.layers.{layer}.mlp.experts.{expert}."
            raw = save(
                {
                    f"{prefix}{name}.{field}": tensor
                    for i, (name, (n, k)) in enumerate(dims.items())
                    for field, tensor in projection(n, k, seed + i).items()
                }
            )
            relative = f"experts/layer-{layer:02d}/expert-{expert:03d}/weights.safetensors"
            os.makedirs(os.path.join(root, os.path.dirname(relative)), exist_ok=True)
            with open(os.path.join(root, relative), "wb") as f:
                f.write(raw)
            files[relative] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = {"status": "completed", "format": "mimo-hybrid-gptq-v1", "expert_policy": dict(POLICY), "files": files}
    encoded = json.dumps(manifest).encode()
    with open(os.path.join(root, "export-manifest.json"), "wb") as f:
        f.write(encoded)
    return hashlib.sha256(encoded).hexdigest()
