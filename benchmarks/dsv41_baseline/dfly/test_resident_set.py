"""The DFLY resident-set builder: each layer's size follows from the wanted share of expert picks on the GPU."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import resident_set  # noqa: E402

from sglang.srt.layers.moe.cpu_experts.draft_resident import load_resident_set  # noqa: E402
from sglang.srt.speculative.dfly_components.dfly_routes import record_draft_inputs  # noqa: E402

# Ten picks a layer. Layer 0 is concentrated (expert 7 has 8 of 10), layer 1 is flat over five experts.
PICKS = {0: [[7, 7], [7, 7], [7, 7], [7, 7], [2, 9]], 1: [[0, 1], [2, 3], [4, 0], [1, 2], [3, 4]]}


def _routes_file(path, picks=PICKS):
    path.write_text("".join(json.dumps({"layer": layer, "ids": ids}) + "\n" for layer, ids in picks.items()))
    return path


def _inputs_dir(path, picks=PICKS):
    """The same picks as the serving input recorder writes them."""
    experts = SimpleNamespace(apply=lambda x, expert_ids, weights: x)
    draft = SimpleNamespace(layers=[SimpleNamespace(ffn=SimpleNamespace(routed_experts=experts)) for _ in picks])
    record_draft_inputs(draft, str(path))
    for layer, ids in picks.items():
        x = torch.zeros(len(ids), 4, dtype=torch.bfloat16)
        draft.layers[layer].ffn.routed_experts.apply(x, torch.tensor(ids), None)
    return path


@pytest.mark.parametrize(
    "gpu_share, stages",
    [
        (0.8, {0: [7], 1: [0, 1, 2, 3]}),
        (0.81, {0: [2, 7], 1: [0, 1, 2, 3, 4]}),
        (1.0, {0: [2, 7, 9], 1: [0, 1, 2, 3, 4]}),
    ],
)
def test_each_layer_keeps_the_fewest_experts_that_reach_the_share(gpu_share, stages, tmp_path):
    out = tmp_path / "resident.json"
    resident_set.main([str(_routes_file(tmp_path / "routes.jsonl")), str(out), "--gpu-share", str(gpu_share)])
    assert {layer: sorted(ids) for layer, ids in load_resident_set(str(out)).items()} == stages


def test_a_recorded_inputs_directory_gives_the_same_set_as_its_routes(tmp_path):
    routes, inputs = tmp_path / "routes.json", tmp_path / "inputs.json"
    resident_set.main([str(_routes_file(tmp_path / "routes.jsonl")), str(routes)])
    resident_set.main([str(_inputs_dir(tmp_path / "inputs")), str(inputs)])
    assert load_resident_set(str(inputs)) == load_resident_set(str(routes))


def test_it_prints_the_coverage_of_its_routes_and_of_held_out_ones(tmp_path, capsys):
    held_out = _routes_file(tmp_path / "dev.jsonl", {0: [[7, 7], [2, 5]], 1: [[0, 1], [2, 4]]})
    routes = _routes_file(tmp_path / "routes.jsonl")
    resident_set.main([str(routes), str(tmp_path / "out.json"), "--gpu-share", "0.8", "--held-out", str(held_out)])
    layer_0, layer_1, total = capsys.readouterr().out.splitlines()[:3]
    assert ("layer 0: 1 resident" in layer_0) and ("0.8000" in layer_0) and ("held out 0.5000" in layer_0)
    assert ("layer 1: 4 resident" in layer_1) and ("0.8000" in layer_1) and ("held out 0.7500" in layer_1)
    assert ("all layers: 5 resident" in total) and ("0.8000" in total) and ("held out 0.6250" in total)


@pytest.mark.parametrize("gpu_share", ["0", "1.1"])
def test_a_share_that_is_not_a_fraction_is_refused(gpu_share, tmp_path):
    with pytest.raises(ValueError, match="gpu-share"):
        resident_set.main([str(_routes_file(tmp_path / "r.jsonl")), str(tmp_path / "o.json"), "--gpu-share", gpu_share])


def test_a_source_without_picks_is_refused(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="empty.jsonl"):
        resident_set.main([str(empty), str(tmp_path / "o.json")])
