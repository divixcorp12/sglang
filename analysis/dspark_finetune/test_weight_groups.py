import pytest
import torch
from dense_cache import build_cache, open_cache
from fake_draft import fake_decode, write_draft_and_target
from offline_drafter import OfflineDrafter
from weight_groups import GROUPS, choose_groups, group_names, group_of, parse_groups


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("weight_groups")
    draft_dir, target_dir = write_draft_and_target(root)
    return open_cache(build_cache(draft_dir=draft_dir, target_dir=target_dir, out=root / "cache", decode=fake_decode))


@pytest.fixture
def drafter(cache):
    return OfflineDrafter(cache=cache, experts=object(), device=torch.device("cpu"))


def test_groups_partition_the_trainable_tensors(cache, drafter):
    per_group = [group_names(model=cache.model, groups=(group,)) for group in GROUPS]
    names = [name for group in per_group for name in group]

    assert all(per_group)
    assert len(names) == len(set(names))
    assert set(names) == set(drafter.trainable_tensors())
    assert {group_of(name) for name in drafter.fixed_tensors()} == {"fixed"}


def test_group_members(cache):
    assert group_names(model=cache.model, groups=("main_proj",)) == ["stages.0.main_proj"]
    assert set(group_names(model=cache.model, groups=("attention",))) == {
        f"stages.{stage}.self_attn.{name}"
        for stage in range(3)
        for name in ("wkv", "wq_a", "wq_b", "wo_a.slice.0", "wo_a.slice.1", "wo_b")
    }
    assert set(group_names(model=cache.model, groups=("shared_experts",))) == {
        f"stages.{stage}.mlp.shared_experts.{name}"
        for stage in range(3)
        for name in ("gate_proj", "down_proj", "up_proj")
    }


@pytest.mark.parametrize(
    "name",
    ["stages.0.mlp.experts.0.gate_proj", "stages.0.self_attn.new_norm.weight", "stages.1.main_proj", "embed"],
)
def test_a_name_without_a_rule_raises(name):
    with pytest.raises(ValueError, match=name):
        group_of(name)


def test_choose_groups_freezes_the_rest(cache, drafter):
    chosen = choose_groups(drafter=drafter, groups=("main_proj", "shared_experts"))

    assert list(chosen) == group_names(model=cache.model, groups=("main_proj", "shared_experts"))
    for name, value in drafter.trainable_tensors().items():
        assert value.requires_grad == (name in chosen), name
        assert name not in chosen or chosen[name] is value


@pytest.mark.parametrize("group", ["fixed", "experts", "embed_tokens", "lm_head"])
def test_fixed_and_routed_tensors_cannot_be_chosen(drafter, group):
    with pytest.raises(ValueError, match=group):
        choose_groups(drafter=drafter, groups=(group,))


def test_parse_groups_returns_group_order():
    assert parse_groups("shared_experts,plain") == ("plain", "shared_experts")
    assert parse_groups(",".join(GROUPS)) == GROUPS


@pytest.mark.parametrize("text", ["", "plain,", "plain,nope", "plain,plain", "fixed"])
def test_parse_groups_refuses(text):
    with pytest.raises(ValueError):
        parse_groups(text)
