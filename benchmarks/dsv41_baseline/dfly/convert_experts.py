"""Convert a DFly2 drafter's routed experts from packed FP4 to EXL3, calibrated on recorded draft inputs.

Each expert's w1 and w3 are quantised against the Hessian of the rows routed to it, and its w2 against
the Hessian of its own gated activation on those rows, computed with the FP4 weights. An expert no row
was routed to is quantised uncalibrated. The quantiser is exllamav3's, from a checkout given on the
command line; nothing here imports it at module level.

  python convert_experts.py --draft-dir DRAFT --inputs-dir INPUTS --out-dir OUT --exllamav3-dir CHECKOUT
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections.abc import Callable, Mapping

import msgspec
import numpy as np
import torch
import torch.nn.functional as F

from sglang.srt.layers.moe.exl3_expert_layout import read_safetensors_header
from sglang.srt.speculative.dfly_components.dfly_config import DFlySpec
from sglang.srt.speculative.dfly_components.dfly_expert_dir import (
    PARTS,
    DFlyExpertDirSpec,
    write_expert_dir_spec,
    write_expert_layer,
)
from sglang.srt.speculative.dfly_components.dfly_fp4 import decode_fp4_packed
from sglang.srt.speculative.dfly_components.dfly_routes import read_draft_inputs

REPORT_FILENAME = "conversion-report.json"
# The order an expert's matrices are quantised and reported in: both input projections, then the output one.
QUANTISE_ORDER = ("w1", "w3", "w2")
_ROW_CHUNK = 8192
# Rows an expert's output error is measured on; the Hessians use every row.
_OUTPUT_ERROR_ROWS = 4096


class Quantized(msgspec.Struct, frozen=True, kw_only=True):
    """One matrix out of the quantiser: its EXL3 tensors by part name, and the weight they decode to, [in, out]."""

    tensors: Mapping[str, torch.Tensor]
    proxy_err: float
    weight_q: torch.Tensor


class ExpertHessians(msgspec.Struct, frozen=True, kw_only=True):
    rows: int
    inputs: torch.Tensor
    mid: torch.Tensor


class MatrixReport(msgspec.Struct, frozen=True, kw_only=True):
    projection: str
    proxy_err: float
    weight_rel_err: float


class ExpertReport(msgspec.Struct, frozen=True, kw_only=True):
    expert: int
    rows: int
    # Relative error of the expert's output on its own rows; None when it has none.
    output_rel_err: float | None
    matrices: tuple[MatrixReport, ...]


def _expert_output(x: torch.Tensor, *, w1: torch.Tensor, w3: torch.Tensor, w2: torch.Tensor, limit: float):
    """(mid, out) of one expert for rows x; weights are [out, in]."""
    mid = F.silu((x @ w1.T).clamp(max=limit)) * (x @ w3.T).clamp(-limit, limit)
    return mid, mid @ w2.T


def expert_hessians(
    *,
    rows: torch.Tensor,
    ids: torch.Tensor,
    expert: int,
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    swiglu_limit: float,
) -> ExpertHessians:
    """x^T x over the rows routed to ``expert``, and the same for its gated activation.

    Args:
        rows: [N, hidden] recorded draft inputs, on the weights' device.
        ids: int [N, top_k] expert ids each row was routed to, on the same device.
        w1, w3, w2: the expert's dense weights, [out, in]; w2 is not used.

    Returns:
        float64 Hessians, [hidden, hidden] and [intermediate, intermediate], unnormalised.
    """
    routed = rows[(ids == expert).any(dim=1)]
    inputs = torch.zeros((w1.shape[1], w1.shape[1]), dtype=torch.float64, device=w1.device)
    mid_hessian = torch.zeros((w1.shape[0], w1.shape[0]), dtype=torch.float64, device=w1.device)
    for start in range(0, routed.shape[0], _ROW_CHUNK):
        x = routed[start : start + _ROW_CHUNK].float()
        mid, _ = _expert_output(x, w1=w1, w3=w3, w2=w2, limit=swiglu_limit)
        inputs += (x.T @ x).double()
        mid_hessian += (mid.T @ mid).double()
    return ExpertHessians(rows=routed.shape[0], inputs=inputs, mid=mid_hessian)


def convert_layer(
    *,
    layer: int,
    num_experts: int,
    read_expert: Callable[[int], Mapping[str, torch.Tensor]],
    rows: torch.Tensor,
    ids: torch.Tensor,
    swiglu_limit: float,
    quantize: Callable[..., Quantized],
    device: torch.device,
) -> tuple[list[dict[str, torch.Tensor]], list[ExpertReport]]:
    """Quantise every expert of one layer.

    Args:
        read_expert: an expert's dense FP4 weights by projection, [out, in].
        quantize: called with weight [in, out], hessian [in, in] (float32, unnormalised), rows and name.

    Returns:
        Per expert, its tensors keyed ``<projection>.<part>`` on the CPU, and its report.
    """
    rows, ids = rows.to(device), ids.to(device)
    layer_tensors, reports = [], []
    for expert in range(num_experts):
        dense = {name: weight.to(device).float() for name, weight in read_expert(expert).items()}
        stats = expert_hessians(rows=rows, ids=ids, expert=expert, swiglu_limit=swiglu_limit, **dense)
        tensors, decoded, matrices = {}, {}, []
        for projection in QUANTISE_ORDER:
            weight = dense[projection].T.contiguous()
            hessian = stats.mid if projection == "w2" else stats.inputs
            result = quantize(
                weight=weight,
                hessian=hessian.float(),
                rows=stats.rows,
                name=f"layers.{layer}.ffn.experts.{expert}.{projection}",
            )
            weight_q = result.weight_q.to(device).float()
            decoded[projection] = weight_q.T
            tensors.update({f"{projection}.{part}": result.tensors[part].cpu() for part in PARTS})
            matrices.append(
                MatrixReport(
                    projection=projection,
                    proxy_err=float(result.proxy_err),
                    weight_rel_err=float((weight_q - weight).norm() / weight.norm()),
                )
            )
        output_rel_err = None
        if stats.rows:
            routed = rows[(ids == expert).any(dim=1)][:_OUTPUT_ERROR_ROWS].float()
            _, reference = _expert_output(routed, limit=swiglu_limit, **dense)
            _, converted = _expert_output(routed, limit=swiglu_limit, **decoded)
            output_rel_err = float((converted - reference).norm() / reference.norm())
        layer_tensors.append(tensors)
        reports.append(
            ExpertReport(expert=expert, rows=stats.rows, output_rel_err=output_rel_err, matrices=tuple(matrices))
        )
    return layer_tensors, reports


class Fp4ExpertReader:
    """Reads the routed experts of a DFly2 checkpoint as dense weights.

    The checkpoint stores E2M1 codes as I8 and scales as F8_E8M0; a typed safetensors read decodes both
    wrongly, so the bytes are taken as stored.
    """

    def __init__(self, draft_dir: str):
        self._sources = {}
        for shard in sorted(glob.glob(os.path.join(glob.escape(draft_dir), "*.safetensors"))):
            data_start, header = read_safetensors_header(shard)
            for name, entry in header.items():
                if ".ffn.experts." in name:
                    self._sources[name] = (shard, data_start, entry)
        if not self._sources:
            raise ValueError(f"{draft_dir} has no routed-expert tensors")

    def _raw(self, name: str) -> torch.Tensor:
        shard, data_start, entry = self._sources[name]
        begin, end = entry["data_offsets"]
        data = np.memmap(shard, np.uint8, "r", offset=data_start + begin, shape=(end - begin,))
        return torch.from_numpy(np.array(data)).reshape(entry["shape"])

    def read(self, *, layer: int, expert: int) -> dict[str, torch.Tensor]:
        """float32 [out, in] per projection."""
        prefix = f"model.layers.{layer}.ffn.experts.{expert}"
        return {
            projection: decode_fp4_packed(
                self._raw(f"{prefix}.{projection}.weight"), self._raw(f"{prefix}.{projection}.scale")
            )
            for projection in ("w1", "w2", "w3")
        }


def convert(
    *,
    draft_dir: str,
    inputs_dir: str,
    out_dir: str,
    num_layers: int,
    num_experts: int,
    swiglu_limit: float,
    bits: int,
    quantize: Callable[..., Quantized],
    device: torch.device,
    source: Mapping,
) -> None:
    """Write the converted expert directory and its report (``conversion-report.json``) to ``out_dir``."""
    reader = Fp4ExpertReader(draft_dir)
    layers = []
    for layer in range(num_layers):
        started = time.monotonic()
        rows, ids = read_draft_inputs(inputs_dir, layer)
        tensors, reports = convert_layer(
            layer=layer,
            num_experts=num_experts,
            read_expert=lambda expert, layer=layer: reader.read(layer=layer, expert=expert),
            rows=rows,
            ids=ids,
            swiglu_limit=swiglu_limit,
            quantize=quantize,
            device=device,
        )
        write_expert_layer(out_dir, layer, tensors)
        layers.append(
            {
                "layer": layer,
                "rows": rows.shape[0],
                "experts_without_rows": [report.expert for report in reports if not report.rows],
                "experts": [msgspec.to_builtins(report) for report in reports],
            }
        )
        print(f"layer {layer}: {rows.shape[0]} rows, {time.monotonic() - started:.0f} s", flush=True)
    write_expert_dir_spec(
        out_dir, DFlyExpertDirSpec(num_layers=num_layers, num_experts=num_experts, bits=bits), source=source
    )
    with open(os.path.join(out_dir, REPORT_FILENAME), "w") as out:
        json.dump({"source": dict(source), "layers": layers}, out, indent=1)


def exl3_quantizer(*, exllamav3_dir: str, bits: int, device: torch.device) -> Callable[..., Quantized]:
    """exllamav3's ``quantize_exl3`` behind ``convert_layer``'s quantiser interface."""
    sys.path.insert(0, exllamav3_dir)
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    def quantize(*, weight: torch.Tensor, hessian: torch.Tensor, rows: int, name: str) -> Quantized:
        hessian_data = {
            "H": hessian.clone(),
            "first_key": name,
            "count": rows,
            "finalized": False,
            "num_total": rows * weight.shape[0],
            "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
            "device": device,
        }
        quant_args = {
            "seed": 0,
            "K": bits,
            "devices": [device.index or 0],
            "device_ratios": None,
            "apply_out_scales": True,
            "mul1": True,
        }
        weight_q, proxy_err, tensors = quantize_exl3(weight.clone(), hessian_data, quant_args, True)
        return Quantized(tensors=tensors, proxy_err=float(proxy_err), weight_q=weight_q)

    return quantize


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft-dir", required=True, help="the DFly2 checkpoint")
    parser.add_argument("--inputs-dir", required=True, help="draft inputs recorded by a served DFLY arm")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--exllamav3-dir", required=True, help="an exllamav3 checkout whose extension is built")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if os.path.exists(args.out_dir):
        raise SystemExit(f"REFUSE: {args.out_dir} exists")

    with open(os.path.join(args.draft_dir, "config.json")) as config:
        spec = DFlySpec.from_config(json.load(config))
    device = torch.device(args.device)
    convert(
        draft_dir=args.draft_dir,
        inputs_dir=args.inputs_dir,
        out_dir=args.out_dir,
        num_layers=spec.num_layers,
        num_experts=spec.num_experts,
        swiglu_limit=spec.swiglu_limit,
        bits=args.bits,
        quantize=exl3_quantizer(exllamav3_dir=args.exllamav3_dir, bits=args.bits, device=device),
        device=device,
        source={
            "draft_dir": args.draft_dir,
            "inputs_dir": args.inputs_dir,
            "quantiser": "exllamav3 quantize_exl3",
            "exllamav3_dir": args.exllamav3_dir,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
