import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_stages import indices, parse, positional, select


def test_chunks():
    spans = [[0,1],[4094,4099],[8189,8195]]
    mask = np.concatenate([indices(spans,i,min(4096,8195-i)) for i in (0,4096,8192)])
    assert np.flatnonzero(mask).tolist()==[0,*range(4094,4099),*range(8189,8195)]
    assert positional(8316,7500)==[[0,1250],[1658,3533],[3941,8316]]


def test_turns():
    text = ("<｜System｜><function=example></function><｜User｜>task"
            "<｜Assistant｜><function=bash>pytest</function><｜User｜>1 failed"
            "<｜Assistant｜><function=bash>apply_patch</function><｜User｜>done"
            "<｜Assistant｜><function=bash>pytest</function><｜User｜>ok"
            "<｜Assistant｜><think>why</think>fixed<｜end▁of▁sentence｜>")
    tags,calls,results = parse(text,[(i,i+1) for i in range(len(text))])
    assert (calls,results)==(3,3)
    assert all(tags[k].any() for k in tags if k!="long")
    assert tags["final"].sum()==5
    repeat = np.arange(len(text))<38
    spans = select(tags,120,repeat)
    assert indices(spans,0,len(text)).sum()==120
    assert not (indices(spans,0,len(text)) & repeat).any()


def test_structured():
    text = ("<｜User｜>task<｜Assistant｜><｜DSML｜ calls><｜DSML｜ invoke name=a></｜DSML｜ invoke>"
            "</｜DSML｜ calls><｜User｜><tool_result>done</tool_result><｜Assistant｜>answer")
    tags,calls,results = parse(text,[(i,i+1) for i in range(len(text))])
    assert calls==results==1 and not tags["failure"].any()

def test_global_sequence(tmp_path):
    import json
    import pytest
    from razor_control import validate_sequence
    rows = [(dict(id="one",tokens=4097),None),(dict(id="two",tokens=3),None)]
    for name, numbers in [("one",[0,1]),("two",[2])]:
        folder = tmp_path/name
        folder.mkdir()
        paths = {f"layer-{l:02}-{i:06}.pt":"hash" for l in (0,39) for i in numbers}
        (folder/"sha.json").write_text(json.dumps(paths))
    assert validate_sequence(tmp_path,rows,(0,39))==3
    for invalid in (0,3):
        corrupt = dict(paths)
        corrupt[f"layer-39-{invalid:06}.pt"] = corrupt.pop("layer-39-000002.pt")
        (folder/"sha.json").write_text(json.dumps(corrupt))
        with pytest.raises(ValueError,match="mismatched"):
            validate_sequence(tmp_path,rows,(0,39))

