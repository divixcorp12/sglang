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
