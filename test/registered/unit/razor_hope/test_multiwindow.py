import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_multiwindow import DOMAINS, match, windows, interval


def test_nonoverlap():
    for n in (4096,4097,12005,32760):
        w = windows(n)
        assert len(set(np.concatenate(list(w.values()))))==3072
        assert all(len(x)==1024 for x in w.values())
        assert np.array_equal(w["held"],np.arange(n-1024,n))
        assert (np.diff(w["multi"])>1).sum()==3
    with pytest.raises(ValueError):
        windows(3000)


def test_fresh_blocks():
    rows = [dict(id=d+str(i),family=d+str(i),domain=d,source=d,tokens=4600+i)
            for d in DOMAINS for i in range(13)]
    excluded = {d+"0" for d in DOMAINS}
    blocks = match(rows,excluded)
    assert blocks==match(rows,excluded)
    assert len(set(sum(blocks,[])))==84
    assert not set(sum(blocks,[]))&excluded
    assert all(len({x["domain"] for x in rows if x["id"] in b})==1 for b in blocks)


def test_paired_interval():
    assert interval([0]*28,np.tile(np.arange(28),(10,1)))["high"]==0
