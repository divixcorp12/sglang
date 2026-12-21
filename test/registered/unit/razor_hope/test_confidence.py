"""CPU checks for independent evidence and conservative mask selection."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_confidence import DOMAINS, choose, union
from razor_damage import paired
from razor_stream import windows


def observations(n=10, loss=1., noise=0.):
    return [dict(family=str(i),domain=d,energy=100.,noise=noise,
                 loss=dict(a=loss,b=1.),affected=dict(a=2,b=2))
            for i in range(n) for d in DOMAINS]


def test_bound():
    assert paired(observations(),"a","b")["status"]=="pass"
    assert paired(observations(loss=1.02),"a","b")["status"]=="fail"
    assert paired(observations(noise=1.),"a","b")["status"]=="inconclusive"
    assert paired(observations(9)*10,"a","b")["status"]=="inconclusive"
    rows = observations()
    rows[0]["loss"]["a"] = 1.15
    assert paired(rows,"a","b")["status"]=="inconclusive"
    rows[0]["loss"]["a"] = 100.
    for r in rows:
        if r["domain"]==rows[0]["domain"]:
            r["loss"]["a"]=1.1
    assert paired(rows,"a","b")["status"]=="fail"


def test_family_leakage():
    rows = [dict(id=i,family="one",split=s,scored=1,tokens=1) for i,s in enumerate(["A","held"])]
    with pytest.raises(Exception,match="cross-fold"):
        list(windows(rows,100))
    pin = dict.fromkeys(("inventory","codebook","mask","scale","target","fallback"))
    with pytest.raises(Exception,match="family"):
        union((rows[:1],[],pin,dict(manifest="m")),(rows[1:],[],pin,dict(parent="m")))


def test_protect_extremes_and_shrink_sparse_pairs():
    rows,stats = [],{}
    for d in DOMAINS:
        for i in range(31):
            key = (d,i)
            rows.append(dict(id=key,family=key,domain=d,scored=256))
            a = torch.arange(384,dtype=torch.float64)
            counts = torch.full((384,),4)
            counts[0] = 0
            stats[key] = dict(n=256,a=a,counts=counts,energy=1.,
                              edges=torch.tensor([[1],[90]]),support=torch.tensor([1]),
                              b=torch.tensor([-1e6]))
    result = choose(rows,stats,dict.fromkeys(DOMAINS,1),42)
    assert result["protected"]==4
    assert result["order"]==list(range(1,11))
