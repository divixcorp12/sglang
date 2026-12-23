import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_hybrid import ACTIVE, DOMAINS, estimate, match, rotated, select, windows


def test_intervals():
    for n in (2048,2054,4096,32760):
        w = windows(dict(domain="math",tokens=n))
        assert len(set(w["multi"])|set(w["held"]))==2048
        assert len(w["held"])==len(w["multi"])==1024
        assert w["held"][0]==n-1024
        assert set(windows(dict(domain="code",tokens=n)))=={"held"}


def test_blinded_assignment():
    rows = [dict(id=f"{d}{i}",source=d,domain=d,tokens=3000+i) for d in DOMAINS for i in range(7)]
    excluded = {d+"0" for d in DOMAINS}
    blocks = match(rows,excluded)
    assert blocks==match(rows,excluded)
    assert len(set(sum(blocks,[]))-excluded)==42
    for b in blocks:
        assert len(b)==(3 if b[0][:-1] in ACTIVE else 2)
        assert len({i[:-1] for i in b})==1
    assert not match([dict(r,tokens=3000*2**i) for i,r in enumerate(rows)],excluded)


def test_policy():
    screen = {i:dict(score=i) for i in range(3)}
    assert select([2,0,1],screen)==(2,1)
    assert select([2,0],{})==(2,0)
    assert rotated([2,0],{},{})==0
    assert rotated([2,0,1],screen,{i:i for i in screen})==pytest.approx(2/3)
    screen[0]["score"]=1
    assert select([2,0,1],screen)==(2,0)
    assert estimate(np.zeros(3),[(np.arange(3),np.arange(3)[None,:])],[1])["high"]==0
