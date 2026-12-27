from types import SimpleNamespace

import offline_drafter
import pytest
import torch
from dense_cache import build_cache, open_cache
from expert_provider import CachedExperts
from fake_draft import fake_decode, write_draft_and_target
from offline_drafter import OfflineDrafter

from sglang.srt.models.dspark import DSparkConfidenceHead

STAGE_TRAINABLE = (
    "self_attn.wkv",
    "self_attn.wq_a",
    "self_attn.wq_b",
    "self_attn.wo_a.slice.0",
    "self_attn.wo_a.slice.1",
    "self_attn.wo_b",
    "self_attn.q_norm.weight",
    "self_attn.kv_norm.weight",
    "self_attn.attn_sink",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "hc_attn_fn",
    "hc_attn_base",
    "hc_attn_scale",
    "hc_ffn_fn",
    "hc_ffn_base",
    "hc_ffn_scale",
    "mlp.gate.weight",
    "mlp.shared_experts.gate_proj",
    "mlp.shared_experts.down_proj",
    "mlp.shared_experts.up_proj",
)
TRAINABLE = {f"stages.{stage}.{name}" for stage in range(3) for name in STAGE_TRAINABLE} | {
    "stages.0.main_proj",
    "stages.0.main_norm.weight",
    "stages.2.norm.weight",
    "markov_head.markov_w1.weight",
    "markov_head.markov_w2.weight",
    "confidence_head.proj.weight",
}
FIXED = {f"stages.{stage}.mlp.gate.e_score_correction_bias" for stage in range(3)} | {"embed_tokens", "lm_head"}


def _build(root, **config_overrides):
    draft_dir, target_dir = write_draft_and_target(root, **config_overrides)
    out = build_cache(draft_dir=draft_dir, target_dir=target_dir, out=root / "cache", decode=fake_decode)
    return open_cache(out)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("offline_drafter"))


@pytest.fixture
def drafter(cache):
    return OfflineDrafter(cache=cache, experts=object(), device=torch.device("cpu"))


def test_trainable_and_fixed_sets(drafter):
    trainable, fixed = drafter.trainable_tensors(), drafter.fixed_tensors()

    assert set(trainable) == TRAINABLE
    assert set(fixed) == FIXED
    assert all(value.requires_grad for value in trainable.values())
    assert not any(value.requires_grad for value in fixed.values())
    # What an optimizer built from parameters() would step.
    assert {id(value) for value in drafter.parameters()} == {id(value) for value in trainable.values()}


def test_values_are_the_cache_tensors_in_fp32(cache, drafter):
    for name, value in {**drafter.trainable_tensors(), **drafter.fixed_tensors()}.items():
        assert value.dtype == torch.float32, name
        assert torch.equal(value, cache.tensor(name).float()), name


def test_routed_experts_and_unused_tensors_are_not_loaded(cache, drafter):
    unused = {name for name, entry in cache.manifest["tensors"].items() if entry["unused_by_serving"]}
    assert unused

    assert set(drafter.state_dict()) == TRAINABLE | FIXED
    assert not unused & set(drafter.state_dict())


def test_writing_a_parameter_leaves_the_cache(cache, drafter):
    # attn_sink is stored in fp32, so a conversion alone would alias the mapped file.
    name = "stages.0.self_attn.attn_sink"
    before = cache.tensor(name).clone()
    with torch.no_grad():
        drafter.trainable_tensors()[name].add_(1.0)

    assert torch.equal(cache.tensor(name), before)


def _experts(cache):
    return CachedExperts(cache=cache, device=torch.device("cpu"), budget_bytes=1 << 30)


def _runnable(cache):
    return OfflineDrafter(cache=cache, experts=_experts(cache), device=torch.device("cpu"))


def _verifies(model, *, count=2, width=None):
    """Random verifies whose context rows end just before each anchor."""
    generator = torch.Generator().manual_seed(0)
    width = width or model.window
    anchor_positions = torch.arange(count) * 7 + 20
    values = model.hidden_size * model.num_target_layers
    return {
        "features": torch.randn(count, width, values, generator=generator).bfloat16(),
        "feature_positions": anchor_positions[:, None] - torch.arange(width, 0, -1),
        "feature_valid": torch.ones(count, width, dtype=torch.bool),
        "anchor_tokens": torch.randint(model.vocab_size, (count,), generator=generator),
        "anchor_positions": anchor_positions,
        "proposed_tokens": torch.randint(model.vocab_size, (count, model.block_size), generator=generator),
        "sts_temperatures": torch.linspace(0.7, 1.9, model.block_size).repeat(count, 1),
    }


def _assert_same(actual, expected):
    assert torch.equal(actual.step_logits, expected.step_logits)
    assert torch.equal(actual.confidence, expected.confidence)


def test_output_shapes_and_two_runs_agree(cache):
    model, drafter = cache.model, _runnable(cache)
    inputs = _verifies(model)
    first, second = drafter(**inputs), drafter(**inputs)

    assert first.step_logits.shape == (2, model.block_size, model.vocab_size)
    assert first.confidence.shape == (2, model.block_size)
    assert first.step_logits.dtype == first.confidence.dtype == torch.float32
    assert torch.isfinite(first.step_logits).all()
    _assert_same(second, first)


def test_the_fp8_key_store_changes_the_output_only_when_asked(tmp_path):
    # 64 values of each key lie outside RoPE: one tile of the served store.
    cache = _build(tmp_path, head_dim=80, qk_rope_head_dim=16)
    inputs = _verifies(cache.model)

    def run(**options):
        drafter = OfflineDrafter(cache=cache, experts=_experts(cache), device=torch.device("cpu"), **options)
        return drafter(**inputs)

    exact, stored = run(), run(fp8_key_store=True)

    _assert_same(run(fp8_key_store=False), exact)
    assert torch.isfinite(stored.step_logits).all()
    assert not torch.allclose(stored.step_logits, exact.step_logits)


def test_batch_equals_single_verifies_with_padding(cache):
    drafter = _runnable(cache)
    inputs = _verifies(cache.model, count=3)
    # A short context: what its padding rows hold must not matter.
    inputs["feature_valid"][1, :5] = False
    inputs["features"][1, :5] = float("nan")
    inputs["feature_positions"][1, :5] = 10**6
    batched = drafter(**inputs)

    for row in range(3):
        single = {name: value[row : row + 1] for name, value in inputs.items()}
        if row == 1:
            for name in ("features", "feature_positions", "feature_valid"):
                single[name] = single[name][:, 5:]
        output = drafter(**single)
        torch.testing.assert_close(output.step_logits, batched.step_logits[row : row + 1], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(output.confidence, batched.confidence[row : row + 1], rtol=1e-4, atol=1e-4)


def test_window_edges(cache):
    drafter = _runnable(cache)
    # One row more than the window holds: row 0 is just outside, row 1 the first inside.
    inputs = _verifies(cache.model, count=1, width=cache.model.window + 1)
    before = drafter(**inputs)

    outside = inputs["features"].clone()
    outside[:, 0] *= -3
    _assert_same(drafter(**{**inputs, "features": outside}), before)

    inside = inputs["features"].clone()
    inside[:, 1] *= -3
    assert not torch.equal(drafter(**{**inputs, "features": inside}).step_logits, before.step_logits)


def test_a_proposed_token_reaches_only_later_positions(cache):
    drafter = _runnable(cache)
    inputs = _verifies(cache.model, count=1)
    before = drafter(**inputs)
    for k in range(cache.model.block_size):
        proposed = inputs["proposed_tokens"].clone()
        proposed[:, k] = (proposed[:, k] + 1) % cache.model.vocab_size
        after = drafter(**{**inputs, "proposed_tokens": proposed})

        changed_logits = (after.step_logits != before.step_logits).any(dim=-1)[0]
        changed_confidence = (after.confidence != before.confidence)[0]
        # Teacher forcing: token k is the previous token of position k + 1 alone.
        expected = [position == k + 1 for position in range(cache.model.block_size)]
        assert changed_logits.tolist() == expected, k
        assert changed_confidence.tolist() == expected, k


def test_pre_is_carried_across_stages(cache, monkeypatch):
    calls = []
    real_sublayer = offline_drafter.lagged_sublayer

    def spy(**kwargs):
        streams, pre = real_sublayer(**kwargs)
        calls.append((kwargs["pre"], pre))
        return streams, pre

    monkeypatch.setattr(offline_drafter, "lagged_sublayer", spy)
    _runnable(cache)(**_verifies(cache.model))

    assert len(calls) == 2 * cache.model.num_stages
    # Without a pre, the first sublayer reads stream 0.
    assert calls[0][0] is None
    assert all(given is returned for (given, _), (_, returned) in zip(calls[1:], calls[:-1]))


@pytest.mark.parametrize("with_markov", [True, False])
def test_confidence_matches_the_serving_head(tmp_path, monkeypatch, with_markov):
    cache = _build(tmp_path, confidence_head_with_markov=with_markov)
    model, drafter = cache.model, _runnable(cache)
    inputs = _verifies(model)
    hidden = []
    combine = offline_drafter.combine_streams

    def spy(**kwargs):
        hidden.append(combine(**kwargs))
        return hidden[-1]

    monkeypatch.setattr(offline_drafter, "combine_streams", spy)
    output = drafter(**inputs)

    head = DSparkConfidenceHead(
        hidden_size=model.hidden_size, markov_rank=model.markov_rank, with_markov=with_markov, bias=False
    )
    head.proj.weight.data.copy_(cache.tensor("confidence_head.proj.weight"))
    head.sts_temperatures = inputs["sts_temperatures"][0]
    markov_w1 = cache.tensor("markov_head.markov_w1.weight").float()
    expected, _ = head.predict(
        hidden[-1],
        anchor_tokens=inputs["anchor_tokens"],
        draft_tokens=inputs["proposed_tokens"],
        markov_head=SimpleNamespace(get_prev_embeddings=lambda tokens: markov_w1[tokens]),
    )
    torch.testing.assert_close(output.confidence, expected)


def test_one_backward_pass_reaches_exactly_the_trainable_set(cache):
    routed = []
    provider = _experts(cache)

    def get(*, stage, expert):
        # Leaves that ask for a gradient, so one that reaches a routed expert shows.
        matrices = tuple(value.clone().requires_grad_() for value in provider.get(stage=stage, expert=expert))
        routed.extend(matrices)
        return matrices

    drafter = OfflineDrafter(cache=cache, experts=SimpleNamespace(get=get), device=torch.device("cpu"))
    output = drafter(**_verifies(cache.model, count=4))
    generator = torch.Generator().manual_seed(1)
    weighted = output.step_logits * torch.randn(output.step_logits.shape, generator=generator)
    (weighted.sum() + output.confidence.sum()).backward()

    for name, value in drafter.trainable_tensors().items():
        assert value.grad is not None and value.grad.abs().sum() > 0, name
    assert all(value.grad is None for value in drafter.fixed_tensors().values())
    assert routed and all(value.grad is None for value in routed)


def test_raw_confidence_is_the_head_output_before_temperature_and_sigmoid(cache):
    inputs = _verifies(cache.model)
    output = _runnable(cache)(**inputs)

    assert output.raw_confidence.shape == output.confidence.shape
    assert torch.equal(torch.sigmoid(output.raw_confidence / inputs["sts_temperatures"]), output.confidence)


@pytest.fixture(scope="module")
def stored_cache(tmp_path_factory):
    # 64 values of each key lie outside RoPE: one tile of the served store.
    return _build(tmp_path_factory.mktemp("stored_drafter"), head_dim=80, qk_rope_head_dim=16)


@pytest.mark.parametrize("built", [True, False])
def test_the_key_store_can_be_chosen_per_call(stored_cache, built):
    cache = stored_cache
    inputs = _verifies(cache.model)

    def drafter(fp8_key_store):
        return OfflineDrafter(
            cache=cache, experts=_experts(cache), device=torch.device("cpu"), fp8_key_store=fp8_key_store
        )

    one, other = drafter(built), drafter(not built)
    own = one(**inputs)
    overridden = one(**inputs, fp8_key_store=not built)

    assert not torch.equal(own.step_logits, overridden.step_logits)
    _assert_same(overridden, other(**inputs))
    # The override lasts one call.
    _assert_same(one(**inputs), own)
    _assert_same(one(**inputs, fp8_key_store=None), own)


def test_a_call_with_the_store_off_reaches_every_trainable_tensor(stored_cache):
    cache = stored_cache
    drafter = OfflineDrafter(cache=cache, experts=_experts(cache), device=torch.device("cpu"), fp8_key_store=True)
    output = drafter(**_verifies(cache.model, count=4), fp8_key_store=False)
    generator = torch.Generator().manual_seed(1)
    weighted = output.step_logits * torch.randn(output.step_logits.shape, generator=generator)
    (weighted.sum() + output.raw_confidence.sum()).backward()

    for name, value in drafter.trainable_tensors().items():
        assert value.grad is not None and value.grad.abs().sum() > 0, name


