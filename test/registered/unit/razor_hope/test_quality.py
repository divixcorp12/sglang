import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_quality import candidates, guard, protected, IDS, CORE


def test_scope():
    for l in range(40):
        if l!=18:
            assert not protected(l)
            assert guard(l,list(IDS))==list(IDS)
    for i in IDS:
        with pytest.raises(ValueError,match="protected"):
            guard(18,[i])
        with pytest.raises(ValueError,match="protected"):
            candidates(18,CORE+[i])
    paths = candidates(18,CORE+[1,2,3])
    assert paths["7"]==CORE and paths["0"]==[]
    assert paths["swap7"]==CORE[:6]+[1]
    assert all(not set(v)&set(IDS) for v in paths.values())

def test_zero_and_boundary():
    import numpy as np
    from razor_quality_report import select, contrasts
    rows = dict(masks={"0":[],"1":[2],"2":[2,3]},stride=7)
    assert select(1,rows,{"1":False,"2":False})["size"]==0
    assert select(1,rows,{"1":True,"2":False})["size"]==7
    with pytest.raises(ValueError,match="protected"):
        select(18,dict(masks={"0":[],"1":[215]},stride=1),{"1":True})
    z = np.zeros(3)
    assert not contrasts(z,z,np.ones(3),z,np.eye(3),1.01)[0]
    assert contrasts(z,np.ones(3),np.ones(3),z,np.eye(3),1.01)[1]<0

