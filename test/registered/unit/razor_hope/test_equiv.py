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

def test_control_and_pair():
    from razor_coverage_pilot import inspect, metric, choose_block
    from razor_stagebank import near
    ids = np.tile(np.arange(6),(1024,1))
    weak = {"1":{"1":[5,50],"1-3":[0,0],"3-6":[0,0]}}
    hits = inspect(ids,weak["1"])
    assert hits=={"1":1024,"1-3":1024}
    m = metric({"1":hits},weak)
    assert m["single"]==m["pair"]==m["unseen"]==1
    assert choose_block(["random","b","c"],{"b":{"score":0},"c":m})==("random","c")
    assert near(set("abc"),[set("abcd")])

