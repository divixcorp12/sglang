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
