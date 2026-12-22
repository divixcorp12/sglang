import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_equiv import decide,contrast


def test_two_sided():
    assert decide(.001,.005,True)=="equivalent"
    assert decide(0,.02,True)=="inconclusive"
    assert decide(-.03,.01,True)=="different"
    assert decide(.009,.002,True)=="inconclusive"
    assert decide(None,None,False)=="inconclusive"
    z = np.zeros(10)
    assert contrast(z,z,z,10,np.eye(10))[0] is None
    assert contrast(z+1,z+1,z,9,np.eye(10))[0] is None
