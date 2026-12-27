"""The routed expert provider over a synthetic cache: values, byte budget and recency."""

import pytest
import torch
from dense_cache import build_cache, open_cache
from expert_provider import CachedExperts
from fake_draft import fake_decode, write_draft_and_target

A, B, C = (0, 0), (0, 1), (1, 2)


@pytest.fixture
def cache(tmp_path):
    draft_dir, target_dir = write_draft_and_target(tmp_path)
    out = build_cache(draft_dir=draft_dir, target_dir=target_dir, out=tmp_path / "cache", decode=fake_decode)
    return open_cache(out)


def _stored(cache, key):
    stage, expert = key
    prefix = f"stages.{stage}.mlp.experts.{expert}."
    return [cache.tensor(prefix + proj) for proj in ("gate_proj", "down_proj", "up_proj")]


def _expert_bytes(cache):
    return sum(tensor.nbytes for tensor in _stored(cache, A))


def _provider(cache, *, experts_kept):
    budget = int(experts_kept * _expert_bytes(cache))
    return CachedExperts(cache=cache, device=torch.device("cpu"), budget_bytes=budget)


def _get(provider, key):
    return provider.get(stage=key[0], expert=key[1])


def _spy_reads(cache, monkeypatch):
    """The experts read from the cache, one entry per read of a gate matrix."""
    reads = []
    tensor = cache.tensor

    def spy(name):
        parts = name.split(".")
        if parts[-1] == "gate_proj":
            reads.append((int(parts[1]), int(parts[4])))
        return tensor(name)

    monkeypatch.setattr(cache, "tensor", spy)
    return reads


def test_get_returns_gate_down_up_as_the_cache_holds_them(cache):
    provider = _provider(cache, experts_kept=3)
    for key in (A, B, C):
        got, expected = _get(provider, key), _stored(cache, key)
        assert len(got) == 3
        for matrix, stored in zip(got, expected):
            assert (matrix.dtype, matrix.shape) == (torch.float16, stored.shape)
            assert torch.equal(matrix, stored)
            assert not matrix.requires_grad


def test_the_least_recently_used_expert_is_evicted_and_read_again(cache, monkeypatch):
    # Room for two experts and a half: the half must not hold a third.
    provider = _provider(cache, experts_kept=2.5)
    budget = int(2.5 * _expert_bytes(cache))
    reads = _spy_reads(cache, monkeypatch)

    for key in (A, B, A, C):
        _get(provider, key)
        assert provider.kept_bytes <= budget
    assert reads == [A, B, C]

    # The second get of A made B the oldest, so C evicted B and not A.
    _get(provider, A)
    _get(provider, C)
    assert reads == [A, B, C]
    _get(provider, B)
    assert reads == [A, B, C, B]
    assert provider.kept_bytes == 2 * _expert_bytes(cache)


def test_get_counts_hits_and_misses_as_running_totals(cache):
    provider = _provider(cache, experts_kept=2)
    assert (provider.hits, provider.misses) == (0, 0)

    for key in (A, B, A, C, B):
        _get(provider, key)

    assert (provider.hits, provider.misses) == (1, 4)


def test_an_evicted_matrix_the_caller_still_holds_stays_valid(cache):
    provider = _provider(cache, experts_kept=1)
    held = _get(provider, A)
    _get(provider, B)
    for matrix, stored in zip(held, _stored(cache, A)):
        assert torch.equal(matrix, stored)


def test_a_budget_below_one_expert_is_refused(cache):
    with pytest.raises(ValueError, match="budget"):
        CachedExperts(cache=cache, device=torch.device("cpu"), budget_bytes=_expert_bytes(cache) - 1)
