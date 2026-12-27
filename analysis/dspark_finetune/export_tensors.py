"""One trained fp32 tensor as the source tensors that store it, with its report entry.

The cache manifest decides the form: a `stored` tensor is written plainly in its source dtype and layout, an
`in_out` matrix as an EXL3 group at the bit rate of its own source trellis. A report entry holds group, source_name,
form ("plain" or "exl3"), bit_rate, weight_rel_err (norm of stored minus trained over norm of trained),
quantizer_err and calibration_rows; the last two are null for a plain tensor.
"""

import sys
from pathlib import Path
from typing import Callable, Iterable, NamedTuple

import torch
from calibration import InputHessian
from dense_cache import EXL3_SUFFIXES, DenseCache
from draft_files import read_source_tensor
from weight_groups import group_of

_QUANTIZER_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "dsv41_baseline" / "dfly"


class ExportError(ValueError):
    pass


class Encoded(NamedTuple):
    tensors: dict
    entry: dict


def source_bits(trellis_shape) -> int:
    if len(trellis_shape) != 3 or trellis_shape[-1] <= 0 or trellis_shape[-1] % 16:
        raise ExportError(f"trellis shape {tuple(trellis_shape)} has no depth that is a multiple of 16")
    return trellis_shape[-1] // 16


def _require_finite(*, tensor: torch.Tensor, what: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ExportError(f"{what} holds a value that is not finite")


def _manifest_entry(*, name: str, trained: torch.Tensor, cache: DenseCache, layout: str) -> dict:
    entry = cache.manifest["tensors"][name]
    if entry["layout"] != layout:
        raise ExportError(f"{name} has layout {entry['layout']}, not {layout}")
    if list(trained.shape) != entry["shape"]:
        raise ExportError(f"{name} has shape {list(trained.shape)}, the cache holds {entry['shape']}")
    _require_finite(tensor=trained, what=f"trained {name}")
    return entry


def _report(
    *, name: str, source_name: str, form: str, bit_rate: int, stored, trained, quantizer_err, calibration_rows
) -> dict:
    error = (stored.double() - trained.double()).norm()
    return {
        "group": group_of(name),
        "source_name": source_name,
        "form": form,
        "bit_rate": bit_rate,
        "weight_rel_err": float(error / trained.double().norm()) if error else 0.0,
        "quantizer_err": quantizer_err,
        "calibration_rows": calibration_rows,
    }


def encode_plain(*, name: str, trained: torch.Tensor, cache: DenseCache) -> Encoded:
    trained = trained.detach().cpu()
    entry = _manifest_entry(name=name, trained=trained, cache=cache, layout="stored")
    dtype = getattr(torch, entry["dtype"])
    stored = trained.to(dtype, copy=True).contiguous()
    _require_finite(tensor=stored, what=f"{name} as {entry['dtype']}")
    report = _report(
        name=name,
        source_name=entry["source_name"],
        form="plain",
        bit_rate=torch.finfo(dtype).bits,
        stored=stored,
        trained=trained,
        quantizer_err=None,
        calibration_rows=None,
    )
    return Encoded({entry["source_name"]: stored}, report)


def _checked_parts(*, name: str, parts, source: dict) -> dict:
    if set(parts) != set(source):
        raise ExportError(f"quantizer parts of {name} are {sorted(parts)}, not {sorted(source)}")
    checked = {}
    for suffix, expected in source.items():
        part = parts[suffix].detach().cpu().contiguous()
        if (part.dtype, part.shape) != (expected.dtype, expected.shape):
            raise ExportError(
                f"quantizer part {suffix} of {name} is {part.dtype} {list(part.shape)}, "
                f"the source holds {expected.dtype} {list(expected.shape)}"
            )
        _require_finite(tensor=part, what=f"quantizer part {suffix} of {name}")
        checked[suffix] = part
    return checked


def encode_exl3(
    *,
    name: str,
    trained: torch.Tensor,
    hessian: InputHessian,
    cache: DenseCache,
    draft_dir,
    quantize: Callable,
) -> Encoded:
    """Quantize trained [in, out]; quantize has the bit rate of the matrix's source group."""
    trained = trained.detach().cpu().float()
    entry = _manifest_entry(name=name, trained=trained, cache=cache, layout="in_out")
    source_name = entry["source_name"]
    source = {
        suffix: read_source_tensor(draft_dir=draft_dir, name=f"{source_name}.{suffix}") for suffix in EXL3_SUFFIXES
    }
    bit_rate = source_bits(source["trellis"].shape)

    result = quantize(
        weight=trained.clone().contiguous(), hessian=hessian.matrix.float(), rows=hessian.rows, name=name
    )
    parts = _checked_parts(name=name, parts=result.tensors, source=source)
    weight_q = result.weight_q.detach().cpu().float()
    if weight_q.shape != trained.shape:
        raise ExportError(f"quantized weight of {name} has shape {list(weight_q.shape)}, not {list(trained.shape)}")
    _require_finite(tensor=weight_q, what=f"quantized weight of {name}")

    report = _report(
        name=name,
        source_name=source_name,
        form="exl3",
        bit_rate=bit_rate,
        stored=weight_q,
        trained=trained,
        quantizer_err=float(result.proxy_err),
        calibration_rows=hessian.rows,
    )
    return Encoded({f"{source_name}.{suffix}": part for suffix, part in parts.items()}, report)


def _on_device(*, quantize: Callable, device: torch.device) -> Callable:
    def moved(*, weight, hessian, rows, name):
        return quantize(weight=weight.to(device), hessian=hessian.to(device), rows=rows, name=name)

    return moved


def load_quantizers(*, exllamav3_dir, bits: Iterable[int], device: torch.device) -> dict[int, Callable]:
    """One exllamav3 quantizer per bit rate; each moves its weight and Hessian to the device."""
    if str(_QUANTIZER_DIR) not in sys.path:
        sys.path.insert(0, str(_QUANTIZER_DIR))
    from convert_experts import exl3_quantizer

    return {
        rate: _on_device(
            quantize=exl3_quantizer(exllamav3_dir=str(exllamav3_dir), bits=rate, device=device), device=device
        )
        for rate in sorted(set(bits))
    }
