"""A multi-layer EAGLE draft (MiMoV2MTP) reads only the index's shards that hold its own MTP layer or a name its model
loads outside the layers, and gets every tensor it loads exactly as when it read every shard (CPU)."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import sglang.srt.model_loader.loader as loader_module
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.models.mimo_v2_nextn import MiMoV2MTP
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

# The MiMo INT3 export's layout in miniature: MTP layer 0 straddles two shards, layers 1 and 2 share the last one.
SHARDS = {
    "nonexpert/shard-0000/weights.safetensors": ["model.layers.0.self_attn.o_proj.weight", "model.norm.weight"],
    "nonexpert/shard-0001/weights.safetensors": ["lm_head.weight", "model.embed_tokens.weight"],
    "nonexpert/shard-0002/weights.safetensors": [
        "model.mtp.layers.0.enorm.weight",
        "model.mtp.layers.0.self_attn.q_proj.weight",
    ],
    "nonexpert/shard-0003/weights.safetensors": [
        "model.mtp.layers.0.mlp.down_proj.weight",
        "model.mtp.layers.1.enorm.weight",
        "model.mtp.layers.1.mlp.down_proj.weight",
        "model.mtp.layers.2.enorm.weight",
    ],
}
FILES = sorted(SHARDS)


class _Draft(nn.Module):
    """The parts of MiMoV2MTP its loader hook reads: embed and head, bound to the target's when ``shared``."""

    _target_bound_weight_names = MiMoV2MTP._target_bound_weight_names
    weights_outside_mtp_layers = MiMoV2MTP.weights_outside_mtp_layers

    def __init__(self, *, shared):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=False)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Linear(2, 2, bias=False)
        self.lm_head = nn.Linear(2, 2, bias=False)
        self.model.embed_tokens.shares_target_weight = self.lm_head.shares_target_weight = shared


def _model_args(*, drop_cache=False):
    return SimpleNamespace(
        weight_loader_disable_mmap=False,
        weight_loader_prefetch_checkpoints=False,
        weight_loader_prefetch_num_threads=1,
        weight_loader_drop_cache_after_load=drop_cache,
        model_checksum=None,
    )


@pytest.fixture
def checkpoint(tmp_path):
    weight_map = {}
    for i, (rel, names) in enumerate(SHARDS.items()):
        (tmp_path / rel).parent.mkdir(parents=True)
        save_file({name: torch.full((2,), float(10 * i + j)) for j, name in enumerate(names)}, str(tmp_path / rel))
        weight_map.update(dict.fromkeys(names, rel))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return tmp_path


@pytest.fixture
def opened(monkeypatch):
    """The files each load hands the safetensors iterator."""
    monkeypatch.setattr(loader_module, "get_model", _model_args)
    monkeypatch.setattr(loader_module, "get_server_args", lambda: None)
    files = []
    real = loader_module.buffered_multi_thread_safetensors_weights_iterator

    def spy(hf_weights_files, *args, **kwargs):
        files.append(sorted(hf_weights_files))
        return real(hf_weights_files, *args, **kwargs)

    monkeypatch.setattr(loader_module, "buffered_multi_thread_safetensors_weights_iterator", spy)
    return files


def _load(path, *, draft_model_idx, draft=None, loader=None):
    source = DefaultModelLoader.Source(
        str(path),
        None,
        fall_back_to_pt=False,
        allow_patterns_overrides=["nonexpert/*/weights.safetensors"],
        mtp_weights_outside_layers=None if draft is None else draft.weights_outside_mtp_layers,
    )
    loader = loader or DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO, draft_model_idx=draft_model_idx))
    return {name: tensor.clone() for name, tensor in loader._get_weights_iterator(source)}


def _loaded(weights, *, shared):
    """What the draft's load_weights takes here, written out rather than asked of the hook under test: its layer
    (remapped to 0), and embed and head unless they are the target's."""
    own = set() if shared else {"lm_head.weight", "model.embed_tokens.weight"}
    return {n: t for n, t in weights.items() if n.startswith("model.mtp.layers.0.") or n in own}


def _rel(files, root):
    return [str(f).removeprefix(f"{root}/") for f in files]


@pytest.mark.parametrize(
    "draft_model_idx,shared,expected",
    [
        (0, True, FILES[2:]),
        (1, True, FILES[3:]),
        (2, True, FILES[3:]),
        (0, False, [FILES[1], *FILES[2:]]),
        (1, False, [FILES[1], FILES[3]]),
    ],
)
def test_a_draft_reads_only_its_shards_and_loads_what_reading_all_of_them_gave(
    checkpoint, opened, draft_model_idx, shared, expected
):
    draft = _Draft(shared=shared)
    everything = _load(checkpoint, draft_model_idx=draft_model_idx)
    narrowed = _load(checkpoint, draft_model_idx=draft_model_idx, draft=draft)
    assert [_rel(files, checkpoint) for files in opened] == [FILES, expected]
    assert _loaded(everything, shared=shared), "the draft loads nothing: the case proves nothing"
    assert _loaded(narrowed, shared=shared).keys() == _loaded(everything, shared=shared).keys()
    assert all(torch.equal(narrowed[n], everything[n]) for n in narrowed), "a tensor arrived under another name"


def test_without_an_index_a_draft_reads_every_shard_as_before(checkpoint, opened):
    (checkpoint / "model.safetensors.index.json").unlink()
    everything = _load(checkpoint, draft_model_idx=1)
    narrowed = _load(checkpoint, draft_model_idx=1, draft=_Draft(shared=True))
    assert [_rel(files, checkpoint) for files in opened] == [FILES, FILES]
    assert narrowed.keys() == everything.keys()
    assert all(torch.equal(narrowed[n], everything[n]) for n in narrowed)


def test_the_page_cache_drop_after_load_covers_only_the_shards_read(checkpoint, opened, monkeypatch):
    monkeypatch.setattr(loader_module, "get_model", lambda: _model_args(drop_cache=True))
    loader = DefaultModelLoader(LoadConfig(load_format=LoadFormat.AUTO, draft_model_idx=1))
    _load(checkpoint, draft_model_idx=1, draft=_Draft(shared=True), loader=loader)
    assert _rel(loader._drop_cache_files, checkpoint) == FILES[3:]


def test_a_target_load_reads_every_shard_even_from_a_model_with_the_hook(checkpoint, opened):
    _load(checkpoint, draft_model_idx=None, draft=_Draft(shared=True))
    assert [_rel(files, checkpoint) for files in opened] == [FILES]


def test_only_a_model_with_the_hook_narrows_its_load():
    config = SimpleNamespace(model_path="/unused", revision=None)
    draft = _Draft(shared=True)
    assert (
        DefaultModelLoader.Source.init_new(config, draft).mtp_weights_outside_layers == draft.weights_outside_mtp_layers
    )
    assert DefaultModelLoader.Source.init_new(config, SimpleNamespace()).mtp_weights_outside_layers is None
