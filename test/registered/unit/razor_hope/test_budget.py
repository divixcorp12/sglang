import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_budget import allocate, substitution


def test_mixed_budget():
    costs = {l:{k:k*(1 if l==18 else 2) for k in range(6,11)} for l in (1,18,39)}
    assert allocate(costs)[18]==10
    assert allocate(costs,True)[18]==8
    assert sum(allocate(costs).values())==24


def test_uncertain_substitution():
    draws = np.ones((1000,3))
    draws[:800,0] = 0
    draws[800:,0] = 2
    assert substitution(draws)[0]==372
    draws[:,2] = .7
    assert substitution(draws)[0]==373
