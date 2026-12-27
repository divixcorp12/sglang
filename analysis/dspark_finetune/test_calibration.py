import drafter_attention
import drafter_moe
import pytest
import torch
import torch.nn.functional as F
from calibration import CalibrationError, calibration_indices, collect_hessians
from dense_cache import open_cache
from expert_provider import CachedExperts
from fake_capture import build_training_cache
from offline_drafter import OfflineDrafter
from torch import nn
from training_batches import AnchorBatch, anchor_permutation

from sglang.srt.models.deepseek_v4_dspark import fit_fp16_rows

MAIN_PROJ = "stages.0.main_proj"


@pytest.fixture(scope="module")
def drafter(tmp_path_factory):
    cache = open_cache(build_training_cache(tmp_path_factory.mktemp("calibration")))
    experts = CachedExperts(cache=cache, device=torch.device("cpu"), budget_bytes=1 << 20)
    return OfflineDrafter(cache=cache, experts=experts, device=torch.device("cpu"))


def _batch(inputs: dict) -> AnchorBatch:
    # Calibration reads the inputs alone.
    return AnchorBatch(inputs, *[None] * (len(AnchorBatch._fields) - 1))


def _inputs(*, model, seed: int) -> dict:
    """Two anchors: one whose first three rows are padding, one whose first two rows lie before the window."""
    generator = torch.Generator().manual_seed(seed)
    window, block = model.window, model.block_size
    anchor_positions = torch.tensor([20, 30])
    positions = anchor_positions[:, None] - window + torch.arange(window)
    positions[1, :2] -= window
    valid = torch.ones(2, window, dtype=torch.bool)
    valid[0, :3] = False
    values = model.num_target_layers * model.hidden_size
    return {
        "features": torch.randn(2, window, values, generator=generator).bfloat16(),
        "feature_positions": positions,
        "feature_valid": valid,
        "anchor_tokens": torch.randint(model.vocab_size, (2,), generator=generator),
        "anchor_positions": anchor_positions,
        "proposed_tokens": torch.randint(model.vocab_size, (2, block), generator=generator),
        "sts_temperatures": torch.ones(2, block),
    }


def _context_valid(*, inputs: dict, window: int) -> torch.Tensor:
    age = inputs["anchor_positions"][:, None] - inputs["feature_positions"]
    return inputs["feature_valid"] & (age >= 1) & (age <= window)


def _assert_hessian(found, rows: list):
    stacked = torch.cat([part.reshape(-1, part.shape[-1]) for part in rows]).double()
    assert found.rows == len(stacked)
    assert found.matrix.dtype == torch.float64
    torch.testing.assert_close(found.matrix, stacked.T @ stacked, rtol=1e-10, atol=1e-12)



def test_main_proj_leaves_out_padded_and_out_of_window_context(drafter):
    model = drafter.model
    batches = [_inputs(model=model, seed=seed) for seed in (0, 1)]

    found = collect_hessians(drafter=drafter, names=[MAIN_PROJ], batches=[_batch(inputs) for inputs in batches])

    rows = []
    for inputs in batches:
        valid = _context_valid(inputs=inputs, window=model.window)
        rows.append(fit_fp16_rows(inputs["features"].float()[valid]))
    assert sum(len(part) for part in rows) == 2 * (2 * model.window - 5)
    _assert_hessian(found[MAIN_PROJ], rows)


def test_each_wo_a_slice_and_the_shared_down_matrix_have_their_own_inputs(drafter, monkeypatch):
    model = drafter.model
    outputs, shared = [], []
    rotate, swiglu = drafter_attention.rotate_rope_tail, drafter_moe._swiglu

    def record_rotate(**kwargs):
        out = rotate(**kwargs)
        # The inverse rotation is the attention output that the wo_a slices split between them.
        if kwargs.get("inverse"):
            outputs.append(out)
        return out

    def record_swiglu(**kwargs):
        if kwargs["scale"] is None:
            shared.append(kwargs)
        return swiglu(**kwargs)

    monkeypatch.setattr(drafter_attention, "rotate_rope_tail", record_rotate)
    monkeypatch.setattr(drafter_moe, "_swiglu", record_swiglu)
    slices = [
        f"stages.{stage}.self_attn.wo_a.slice.{group}"
        for stage in range(model.num_stages)
        for group in range(model.o_groups)
    ]
    downs = [f"stages.{stage}.mlp.shared_experts.down_proj" for stage in range(model.num_stages)]

    found = collect_hessians(drafter=drafter, names=slices + downs, batches=[_batch(_inputs(model=model, seed=0))])

    assert len(outputs) == len(shared) == model.num_stages
    for stage in range(model.num_stages):
        for group, part in enumerate(outputs[stage].flatten(2).chunk(model.o_groups, dim=-1)):
            _assert_hessian(found[f"stages.{stage}.self_attn.wo_a.slice.{group}"], [part])
        call = shared[stage]
        gate = (call["x"] @ call["gate"]).clamp(max=model.swiglu_limit)
        up = (call["x"] @ call["up"]).clamp(-model.swiglu_limit, model.swiglu_limit)
        _assert_hessian(found[downs[stage]], [F.silu(gate) * up])


def test_the_drafter_runs_as_outside_the_mode_without_gradients_on_the_fp8_key_store(drafter):
    inputs = _inputs(model=drafter.model, seed=0)
    inside = []
    hook = drafter.register_forward_hook(lambda module, args, output: inside.append(output))

    try:
        collect_hessians(drafter=drafter, names=[MAIN_PROJ], batches=[_batch(inputs)])
    finally:
        hook.remove()

    with torch.no_grad():
        outside = drafter(**inputs, fp8_key_store=True)
        exact = drafter(**inputs, fp8_key_store=False)
    assert len(inside) == 1
    assert not inside[0].step_logits.requires_grad
    for found, expected in zip(inside[0], outside):
        assert torch.equal(found, expected)
    assert not torch.equal(inside[0].step_logits, exact.step_logits)


class _EveryMatmul(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ("operator", "method", "function"):
            self.register_parameter(name=name, param=nn.Parameter(torch.ones(2, 3)))

    def forward(self, *, rows: torch.Tensor, fp8_key_store: bool):
        return rows @ self.operator.float(), rows.matmul(self.method.float()), torch.matmul(rows, self.function)


def test_every_way_a_matmul_arrives_is_collected():
    rows = torch.tensor([[1.0, 2.0], [0.0, 0.0], [3.0, 4.0]])
    names = ["operator", "method", "function"]

    found = collect_hessians(drafter=_EveryMatmul(), names=names, batches=[_batch({"rows": rows})])

    for name in names:
        assert found[name].rows == 2
        assert found[name].matrix.tolist() == [[10.0, 14.0], [14.0, 20.0]]


def test_a_chosen_matrix_without_rows_is_named(drafter):
    unused = "markov_head.markov_w1.weight"

    with pytest.raises(CalibrationError, match=unused):
        collect_hessians(
            drafter=drafter, names=[MAIN_PROJ, unused], batches=[_batch(_inputs(model=drafter.model, seed=0))]
        )


def test_the_sample_is_the_head_of_the_seed_0_permutation():
    permutation = anchor_permutation(count=10, seed=0, epoch=0).tolist()

    assert calibration_indices(count=10, limit=4) == permutation[:4]
    assert calibration_indices(count=10, limit=20) == permutation
