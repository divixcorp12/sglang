"""Converting the draft's FP4 experts to EXL3: what each matrix is calibrated on, and what the report says."""

import json
import struct
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import convert_experts  # noqa: E402

from sglang.srt.speculative.dfly_components.dfly_expert_dir import (  # noqa: E402
    read_expert_dir_spec,
    read_expert_layer,
)
from sglang.srt.speculative.dfly_components.dfly_fp4 import decode_fp4_packed  # noqa: E402
from sglang.srt.speculative.dfly_components.dfly_routes import DFlyInputRecorder  # noqa: E402

HIDDEN, INTER, EXPERTS, LIMIT = 64, 32, 4, 1.5


def _dense(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "w1": torch.randn((INTER, HIDDEN), generator=generator) * 0.2,
        "w3": torch.randn((INTER, HIDDEN), generator=generator) * 0.2,
        "w2": torch.randn((HIDDEN, INTER), generator=generator) * 0.2,
    }


def _rows(count: int, seed: int = 0) -> torch.Tensor:
    return torch.randn((count, HIDDEN), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


class FakeQuantizer:
    """Stands in for the EXL3 quantiser: returns the weight scaled by ``keep`` and remembers its calls."""

    def __init__(self, keep: float = 1.0):
        self.keep = keep
        self.calls = []

    def __call__(self, *, weight, hessian, rows, name):
        self.calls.append({"name": name, "weight": weight.clone(), "hessian": hessian.clone(), "rows": rows})
        inputs, outputs = weight.shape
        tensors = {
            "suh": torch.ones(inputs, dtype=torch.float16),
            "svh": torch.ones(outputs, dtype=torch.float16),
            "mul1": torch.tensor(7, dtype=torch.int32),
            "trellis": torch.zeros((inputs // 16, outputs // 16, 64), dtype=torch.int16),
        }
        return convert_experts.Quantized(tensors=tensors, proxy_err=0.25, weight_q=weight * self.keep)


def _convert_layer(*, rows, ids, quantize, experts=EXPERTS):
    return convert_experts.convert_layer(
        layer=1,
        num_experts=experts,
        read_expert=lambda expert: _dense(expert),
        rows=rows,
        ids=torch.tensor(ids, dtype=torch.int16),
        swiglu_limit=LIMIT,
        quantize=quantize,
        device=torch.device("cpu"),
    )


def test_an_experts_input_hessian_sums_exactly_the_rows_routed_to_it():
    rows = _rows(4)
    ids = torch.tensor([[0, 1, 2], [3, 1, 0], [2, 3, 1], [1, 0, 3]], dtype=torch.int16)

    stats = convert_experts.expert_hessians(rows=rows, ids=ids, expert=2, swiglu_limit=LIMIT, **_dense(2))

    routed = rows[[0, 2]].float()
    assert stats.rows == 2
    assert torch.allclose(stats.inputs, (routed.T @ routed).double(), rtol=1e-5, atol=1e-6)


def test_an_experts_mid_hessian_is_of_its_clamped_gated_activation():
    rows = _rows(6) * 8  # large enough that the limit clamps some entries
    ids = torch.zeros((6, 3), dtype=torch.int16)
    dense = _dense(0)

    stats = convert_experts.expert_hessians(rows=rows, ids=ids, expert=0, swiglu_limit=LIMIT, **dense)

    x = rows.float()
    mid = F.silu((x @ dense["w1"].T).clamp(max=LIMIT)) * (x @ dense["w3"].T).clamp(-LIMIT, LIMIT)
    assert (x @ dense["w3"].T).abs().max() > LIMIT
    assert torch.allclose(stats.mid, (mid.T @ mid).double(), rtol=1e-4, atol=1e-5)


def test_w1_and_w3_are_quantised_on_the_input_hessian_and_w2_on_the_mid_one():
    rows = _rows(5)
    ids = [[0, 1, 2]] * 5
    quantize = FakeQuantizer()

    _convert_layer(rows=rows, ids=ids, quantize=quantize, experts=1)

    stats = convert_experts.expert_hessians(
        rows=rows, ids=torch.tensor(ids, dtype=torch.int16), expert=0, swiglu_limit=LIMIT, **_dense(0)
    )
    calls = {call["name"]: call for call in quantize.calls}
    assert sorted(calls) == ["layers.1.ffn.experts.0.w1", "layers.1.ffn.experts.0.w2", "layers.1.ffn.experts.0.w3"]
    for projection, hessian in (("w1", stats.inputs), ("w3", stats.inputs), ("w2", stats.mid)):
        call = calls[f"layers.1.ffn.experts.0.{projection}"]
        assert call["rows"] == 5
        assert torch.equal(call["hessian"], hessian.float())
        # The quantiser takes a weight as [in, out].
        assert torch.equal(call["weight"], _dense(0)[projection].T)


def test_a_layer_returns_each_experts_tensors_under_the_directory_formats_keys():
    tensors, _ = _convert_layer(rows=_rows(3), ids=[[0, 1, 2]] * 3, quantize=FakeQuantizer())

    assert len(tensors) == EXPERTS
    assert sorted(tensors[3]) == sorted(
        f"{projection}.{part}" for projection in ("w1", "w2", "w3") for part in ("suh", "svh", "mul1", "trellis")
    )
    assert tensors[3]["w2.trellis"].shape == (INTER // 16, HIDDEN // 16, 64)


def test_an_expert_no_row_was_routed_to_is_quantised_uncalibrated_and_reported_so():
    quantize = FakeQuantizer()

    _, reports = _convert_layer(rows=_rows(3), ids=[[0, 1, 2]] * 3, quantize=quantize)

    unrouted = [call for call in quantize.calls if ".experts.3." in call["name"]]
    assert [call["rows"] for call in unrouted] == [0, 0, 0]
    assert all(not call["hessian"].any() for call in unrouted)
    assert (reports[3].rows, reports[3].output_rel_err) == (0, None)
    assert (reports[0].rows, reports[0].output_rel_err) == (3, 0.0)


def test_the_report_gives_each_matrixs_error_and_the_experts_output_error():
    _, reports = _convert_layer(rows=_rows(8), ids=[[0, 1, 2]] * 8, quantize=FakeQuantizer(keep=0.9))

    report = reports[0]
    assert [(m.projection, m.proxy_err) for m in report.matrices] == [("w1", 0.25), ("w3", 0.25), ("w2", 0.25)]
    assert all(m.weight_rel_err == pytest.approx(0.1, rel=1e-4) for m in report.matrices)
    assert 0.05 < report.output_rel_err < 0.5


def _write_fp4_checkpoint(path: Path, *, layers: int) -> dict:
    """A shard of packed FP4 experts the way the DFly2 checkpoint stores them; returns the packed tensors."""
    generator = torch.Generator().manual_seed(11)
    header, blobs, packed, offset = {}, [], {}, 0
    for layer in range(layers):
        for expert in range(EXPERTS):
            for projection, (outputs, inputs) in (("w1", (INTER, HIDDEN)), ("w3", (INTER, HIDDEN)), ("w2", (HIDDEN, INTER))):
                weight = torch.randint(0, 256, (outputs, inputs // 2), generator=generator, dtype=torch.uint8)
                scale = torch.randint(124, 129, (outputs, inputs // 32), generator=generator, dtype=torch.uint8)
                for part, dtype, tensor in (("weight", "I8", weight), ("scale", "F8_E8M0", scale)):
                    name = f"model.layers.{layer}.ffn.experts.{expert}.{projection}.{part}"
                    header[name] = {"dtype": dtype, "shape": list(tensor.shape), "data_offsets": [offset, offset + tensor.numel()]}
                    blobs.append(tensor.numpy().tobytes())
                    offset += tensor.numel()
                packed[(layer, expert, projection)] = (weight, scale)
    encoded = json.dumps(header).encode()
    path.mkdir()
    with open(path / "model-00001-of-00001.safetensors", "wb") as shard:
        shard.write(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))
    return packed


def test_an_fp4_expert_is_read_from_the_checkpoints_raw_bytes(tmp_path):
    packed = _write_fp4_checkpoint(tmp_path / "draft", layers=2)

    reader = convert_experts.Fp4ExpertReader(str(tmp_path / "draft"))
    dense = reader.read(layer=1, expert=2)

    assert sorted(dense) == ["w1", "w2", "w3"]
    for projection in ("w1", "w2", "w3"):
        assert torch.equal(dense[projection], decode_fp4_packed(*packed[(1, 2, projection)]))


def test_convert_writes_a_directory_the_serving_reader_accepts_and_a_report(tmp_path):
    _write_fp4_checkpoint(tmp_path / "draft", layers=2)
    inputs_dir = str(tmp_path / "inputs")
    passthrough = type("Experts", (), {"apply": staticmethod(lambda x, expert_ids, weights: x)})()
    for layer, expert_ids in ((0, [[0, 1, 2]] * 4), (1, [[1, 2, 3]] * 2)):
        DFlyInputRecorder(experts=passthrough, layer=layer, directory=inputs_dir).apply(
            _rows(len(expert_ids), seed=layer), torch.tensor(expert_ids), None
        )

    convert_experts.convert(
        draft_dir=str(tmp_path / "draft"),
        inputs_dir=inputs_dir,
        out_dir=str(tmp_path / "out"),
        num_layers=2,
        num_experts=EXPERTS,
        swiglu_limit=LIMIT,
        bits=4,
        quantize=FakeQuantizer(),
        device=torch.device("cpu"),
        source={"quantiser": "fake"},
    )

    spec = read_expert_dir_spec(str(tmp_path / "out"))
    assert (spec.num_layers, spec.num_experts, spec.bits) == (2, EXPERTS, 4)
    assert len(read_expert_layer(str(tmp_path / "out"), 1)) == EXPERTS * 12
    report = json.loads((tmp_path / "out" / "conversion-report.json").read_text())
    assert report["source"] == {"quantiser": "fake"}
    assert [layer["rows"] for layer in report["layers"]] == [4, 2]
    assert report["layers"][0]["experts_without_rows"] == [3]
    assert report["layers"][1]["experts_without_rows"] == [0]
    assert len(report["layers"][1]["experts"]) == EXPERTS
