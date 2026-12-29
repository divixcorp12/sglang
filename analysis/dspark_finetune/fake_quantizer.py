"""A stand-in for the EXL3 quantizer, whose parts fake_draft.fake_decode turns into the weight it reports."""

from typing import NamedTuple

import torch
from fake_draft import fake_decode

# The largest trellis value the common scale maps the weight to, inside int16.
_TRELLIS_PEAK = 32000


class FakeQuantized(NamedTuple):
    """The fields of convert_experts.Quantized."""

    tensors: dict
    proxy_err: float
    weight_q: torch.Tensor


def fake_quantize(
    *, weight: torch.Tensor, hessian: torch.Tensor, rows: int, name: str, depth: int = 80
) -> FakeQuantized:
    """Quantize weight [in, out]; depth is the trellis depth, by default the synthetic draft's."""
    in_features, out_features = weight.shape
    blocks, cols = in_features // 16, out_features // 16
    weight = weight.float().cpu()
    # One scale, split over suh and svh so that neither is subnormal in fp16.
    half_scale = (weight.abs().max().clamp(min=1e-8) / _TRELLIS_PEAK).sqrt().half()
    suh = half_scale.expand(in_features).clone()
    svh = half_scale.expand(out_features).clone()
    cells = (weight / (half_scale.float() ** 2)).reshape(blocks, 16, cols, 16).permute(0, 2, 1, 3)
    cells = cells.reshape(blocks, cols, 256)
    # fake_decode reads cell position p from trellis entry p % depth: store the mean over an entry's positions.
    index = torch.arange(256) % depth
    sums = cells.new_zeros(blocks, cols, depth).index_add_(2, index, cells)
    trellis = (sums / torch.bincount(index, minlength=depth).clamp(min=1)).round().clamp(-32768, 32767)
    tensors = {
        "trellis": trellis.to(torch.int16),
        "suh": suh,
        "svh": svh,
        "mul1": torch.tensor(1, dtype=torch.int32),
    }
    weight_q = fake_decode(**tensors).float()
    return FakeQuantized(tensors, float((weight_q - weight).norm() / weight.norm()), weight_q)
