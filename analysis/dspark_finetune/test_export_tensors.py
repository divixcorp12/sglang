import os
import subprocess
import sys
import types
from functools import partial
from pathlib import Path

import pytest
import torch
from calibration import InputHessian
from dense_cache import build_cache, open_cache
from export_tensors import ExportError, encode_exl3, encode_plain, load_quantizers, source_bits
from fake_draft import fake_decode, write_draft_and_target
from fake_quantizer import fake_quantize
from safetensors.torch import load_file, save_file

MAIN_NORM = "stages.0.main_norm.weight"
ATTN_SINK = "stages.0.self_attn.attn_sink"
GATE = "stages.0.mlp.gate.weight"
WKV = "stages.0.self_attn.wkv"
WQ_A = "stages.1.self_attn.wq_a"


@pytest.fixture(scope="module")
def draft(tmp_path_factory):
    """The synthetic draft with one group at 3 bits and the others at 5, and its dense cache."""
    root = tmp_path_factory.mktemp("export_tensors")
    draft_dir, target_dir = write_draft_and_target(root)
    tensors = load_file(draft_dir / "model.safetensors")
    trellis = "mtp.1.attn.wq_a.trellis"
    tensors[trellis] = tensors[trellis][:, :, :48].clone()
    save_file(tensors, draft_dir / "model.safetensors")
    cache = build_cache(draft_dir=draft_dir, target_dir=target_dir, out=root / "cache", decode=fake_decode)
    return draft_dir, open_cache(cache)


def _trained(cache, name, seed=0):
    shape = cache.manifest["tensors"][name]["shape"]
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * 0.1


def _hessian(cache, name, rows=7):
    size = cache.manifest["tensors"][name]["shape"][0]
    return InputHessian(torch.eye(size, dtype=torch.float64), rows)


def _encode_exl3(draft, name, quantize, trained=None):
    draft_dir, cache = draft
    trained = _trained(cache, name) if trained is None else trained
    return encode_exl3(
        name=name,
        trained=trained,
        hessian=_hessian(cache, name),
        cache=cache,
        draft_dir=draft_dir,
        quantize=quantize,
    )


@pytest.mark.parametrize(
    "name, source_name, dtype",
    [
        (MAIN_NORM, "mtp.0.main_norm.weight", torch.bfloat16),
        (ATTN_SINK, "mtp.0.attn.attn_sink", torch.float32),
        (GATE, "mtp.0.ffn.gate.weight", torch.float16),
    ],
)
def test_plain_tensor_takes_its_source_dtype_and_shape(draft, name, source_name, dtype):
    draft_dir, cache = draft
    trained = torch.nn.Parameter(_trained(cache, name))
    encoded = encode_plain(name=name, trained=trained, cache=cache)
    assert list(encoded.tensors) == [source_name]
    stored = encoded.tensors[source_name]
    assert stored.dtype == dtype
    assert stored.shape == load_file(draft_dir / "model.safetensors")[source_name].shape
    assert torch.equal(stored, trained.detach().to(dtype))
    assert not stored.requires_grad


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e6])
def test_plain_value_not_finite_before_or_after_conversion(draft, value):
    _, cache = draft
    trained = _trained(cache, GATE)
    trained[1, 2] = value  # 1e6 is finite in fp32 and overflows fp16.
    with pytest.raises(ExportError, match=GATE.replace(".", r"\.")):
        encode_plain(name=GATE, trained=trained, cache=cache)


def test_plain_report_figures(draft):
    _, cache = draft
    # bf16 has 7 mantissa bits, so 1 + 2^-10 is stored as 1.
    trained = torch.full((32,), 1 + 2**-10)
    assert encode_plain(name=MAIN_NORM, trained=trained, cache=cache).entry == {
        "group": "plain",
        "source_name": "mtp.0.main_norm.weight",
        "form": "plain",
        "bit_rate": 16,
        "weight_rel_err": pytest.approx(2**-10 / (1 + 2**-10)),
        "quantizer_err": None,
        "calibration_rows": None,
    }


def test_source_bits():
    assert source_bits((2, 2, 80)) == 5
    assert source_bits(torch.Size([1, 4, 48])) == 3
    for shape in [(2, 2, 40), (2, 2, 0), (2, 80)]:
        with pytest.raises(ExportError):
            source_bits(shape)


@pytest.mark.parametrize("name, depth, bits", [(WKV, 80, 5), (WQ_A, 48, 3)])
def test_exl3_group_keeps_its_own_bit_rate(draft, name, depth, bits):
    draft_dir, cache = draft
    encoded = _encode_exl3(draft, name, partial(fake_quantize, depth=depth))
    source_name = cache.manifest["tensors"][name]["source_name"]
    source = load_file(draft_dir / "model.safetensors")
    assert set(encoded.tensors) == {f"{source_name}.{suffix}" for suffix in ("trellis", "suh", "svh", "mul1")}
    for tensor_name, tensor in encoded.tensors.items():
        assert (tensor.dtype, tensor.shape) == (source[tensor_name].dtype, source[tensor_name].shape)
    assert encoded.entry["bit_rate"] == bits


def test_exl3_report_figures_and_quantizer_inputs(draft):
    draft_dir, cache = draft
    calls = []

    def quantize(*, weight, hessian, rows, name):
        calls.append((weight, hessian, rows, name))
        result = fake_quantize(weight=weight, hessian=hessian, rows=rows, name=name)
        return result._replace(proxy_err=0.25, weight_q=weight * 0.5)

    trained = torch.nn.Parameter(_trained(cache, WKV))
    encoded = _encode_exl3(draft, WKV, quantize, trained=trained)
    ((weight, hessian, rows, name),) = calls
    assert weight.dtype == hessian.dtype == torch.float32
    assert torch.equal(weight, trained.detach())
    assert (rows, name) == (7, WKV)
    assert encoded.entry == {
        "group": "attention",
        "source_name": "mtp.0.attn.wkv",
        "form": "exl3",
        "bit_rate": 5,
        "weight_rel_err": pytest.approx(0.5),
        "quantizer_err": 0.25,
        "calibration_rows": 7,
    }


@pytest.mark.parametrize(
    "break_parts",
    [
        lambda parts: {k: v for k, v in parts.items() if k != "mul1"},
        lambda parts: {**parts, "scale": parts["suh"]},
        lambda parts: {**parts, "trellis": parts["trellis"].int()},
        lambda parts: {**parts, "svh": parts["svh"][:-1]},
        lambda parts: {**parts, "suh": torch.full_like(parts["suh"], float("inf"))},
    ],
    ids=["missing", "extra", "dtype", "shape", "non_finite"],
)
def test_wrong_quantizer_parts_are_refused_by_matrix(draft, break_parts):
    def quantize(**kwargs):
        result = fake_quantize(**kwargs)
        return result._replace(tensors=break_parts(result.tensors))

    with pytest.raises(ExportError, match=WKV.replace(".", r"\.")):
        _encode_exl3(draft, WKV, quantize)


def test_exl3_trained_value_not_finite(draft):
    trained = _trained(draft[1], WKV)
    trained[0, 0] = float("nan")
    with pytest.raises(ExportError, match=WKV.replace(".", r"\.")):
        _encode_exl3(draft, WKV, fake_quantize, trained=trained)


def test_fake_quantizer_parts_decode_to_its_weight():
    weight = torch.randn(32, 48, generator=torch.Generator().manual_seed(3))
    result = fake_quantize(weight=weight, hessian=torch.eye(32), rows=4, name="w")
    assert torch.equal(fake_decode(**result.tensors).float(), result.weight_q)
    assert result.weight_q.shape == weight.shape
    assert result.proxy_err == pytest.approx(float((result.weight_q - weight).norm() / weight.norm()))
    assert result.proxy_err < 1


def test_load_quantizers_makes_one_per_bit_rate(monkeypatch):
    made = []

    def exl3_quantizer(*, exllamav3_dir, bits, device):
        made.append((exllamav3_dir, bits, device))
        return lambda *, weight, hessian, rows, name: (bits, weight.device, hessian.device, rows, name)

    monkeypatch.setitem(sys.modules, "convert_experts", types.SimpleNamespace(exl3_quantizer=exl3_quantizer))
    monkeypatch.setattr(sys, "path", list(sys.path))
    device = torch.device("cpu")
    quantizers = load_quantizers(exllamav3_dir=Path("/checkout"), bits=[5, 3, 5], device=device)
    assert made == [("/checkout", 3, device), ("/checkout", 5, device)]
    assert quantizers[3](weight=torch.zeros(1), hessian=torch.zeros(1), rows=2, name="w") == (3, device, device, 2, "w")
    assert any(Path(entry).parts[-2:] == ("dsv41_baseline", "dfly") for entry in sys.path)


def test_import_loads_no_quantizer():
    code = "import sys, export_tensors; print(sorted({'exllamav3', 'convert_experts'} & set(sys.modules)))"
    here = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(here), *sys.path]))
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert done.stdout.strip().splitlines()[-1] == "[]"
