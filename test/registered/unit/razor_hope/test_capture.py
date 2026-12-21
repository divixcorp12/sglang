from types import SimpleNamespace

import pytest
import torch

from sglang.srt.calibration.razor_hope.capture import factory, specs, verify


def test_capture_and_reject_incomplete(tmp_path):
    x = torch.zeros(2, 5120)
    routes = SimpleNamespace(topk_ids=torch.arange(6).repeat(2, 1),
                             topk_weights=torch.full((2, 6), .25))
    hooks = [factory(spec["config"]) for spec in specs(tmp_path)]
    hooks[0](None, (x, routes), x)
    assert not list(tmp_path.glob("*.pt"))
    (tmp_path / "armed").touch()
    hooks[0](None, (x, routes), x)
    with pytest.raises(ValueError, match="layer 1 captured"):
        verify(tmp_path, 2)
    for hook in hooks[1:]:
        hook(None, (x, routes), x)
    assert len(verify(tmp_path, 2)) == 40
    hooks[0](None, (x, routes), x)
    with pytest.raises(ValueError, match="captured 4"):
        verify(tmp_path, 2)


def test_draft_forbidden(tmp_path):
    with pytest.raises(ValueError, match="draft"):
        factory(dict(root=tmp_path, layer=40))
