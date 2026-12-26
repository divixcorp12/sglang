import pytest
import torch
from dense_cache import build_cache, open_cache
from fake_draft import fake_decode, write_draft_and_target
from offline_drafter import OfflineDrafter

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
    "confidence_head.proj.bias",
}
FIXED = {f"stages.{stage}.mlp.gate.e_score_correction_bias" for stage in range(3)} | {"embed_tokens", "lm_head"}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("offline_drafter")
    draft_dir, target_dir = write_draft_and_target(root)
    out = build_cache(draft_dir=draft_dir, target_dir=target_dir, out=root / "cache", decode=fake_decode)
    return open_cache(out)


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
