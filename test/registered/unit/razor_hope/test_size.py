import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_size import DOMAINS, partitions


def test_disjoint():
    rows = [dict(family=i,domain=DOMAINS[i%7]) for i in range(195)]
    for n in (45,55,65):
        g = partitions(rows+rows[:15],n,41)
        assert len(set.union(*g))==3*n and all(len(x)==n for x in g)
        assert all({rows[i]["domain"] for i in x}==set(DOMAINS) for x in g)

def test_projection():
    import numpy as np
    from razor_power import planning, support
    assert planning(10,0,1,2) is None
    assert planning(10,-1,1,2,.5)==40
    counts = np.array([[0,5],[0,1]])
    result = support(counts>0,counts,[0,1])
    assert result[0]["target"] is None and result[1]["target"]==34

