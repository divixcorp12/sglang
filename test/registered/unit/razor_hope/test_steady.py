"""CPU checks for the score-stability study: estimators, held-out cost and the frozen pass rule."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts/dsv41"))
from razor_confidence import DOMAINS, choose
from razor_steady import (METHODS, damage, estimate, freeze, measured, needed, noise, predicted, regret,
                          rho, score, select, units, values, verdict)

MIX = dict.fromkeys(DOMAINS,1)


def corpus(seed=0,families=12):
    rng = np.random.default_rng(seed)
    rows,stats = [],{}
    for d in DOMAINS:
        for i in range(families):
            key = f"{d}-{i}"
            counts = torch.tensor(rng.integers(0,9,384))
            stats[key] = dict(n=256,a=torch.tensor(rng.random(384))*counts,counts=counts,
                              energy=float(rng.uniform(50,150)*(20 if i==0 else 1)),
                              edges=torch.tensor([[1,2,3],[90,91,92]]),support=torch.tensor([200,200,1]),
                              b=torch.tensor(rng.normal(size=3)))
            rows.append(dict(id=key,family=key,domain=d,scored=256,split="ABC"[i%3]))
    return rows,stats


def test_base_selection_is_the_current_selection():
    rows,stats = corpus()
    for excluded in ((),(5,17)):
        old = choose(rows,stats,MIX,42,excluded=excluded)
        new = select(rows,stats,MIX,42,"base",excluded=excluded)
        assert {k:new[k] for k in old}==old


def test_fold_scores_match_the_selection_scores_for_every_method():
    rows,stats = corpus(1)
    fold = [r for r in rows if r["split"]=="A"]
    for m in METHODS:
        for part in (rows,fold):
            full = select(part,stats,MIX,7,m)
            scores,support = score(units(rows,stats),MIX,m,keep={r["family"] for r in part})
            assert np.allclose(scores,full["scores"],rtol=1e-12,atol=0) and support.tolist()==full["support"]


def test_methods_other_than_base_change_the_scores():
    rows,stats = corpus(2)
    base = score(units(rows,stats),MIX,"base")[0]
    for m in METHODS[1:]:
        assert not np.allclose(score(units(rows,stats),MIX,m)[0],base)


def test_cap_limits_a_family_to_twice_the_median_weight():
    cost = np.array([[1.,0],[1,0],[1,0],[100,0]])
    tokens = np.ones((4,2))
    energy = np.array([1.,1,1,10])
    rate,weight = estimate(cost,energy,tokens,"cap")
    assert weight.tolist()==[1,1,1,.2] and max(weight*energy)==2
    assert rate[0]==pytest.approx((3+20)/5)
    assert estimate(cost,energy,tokens,"base")[0][0]==pytest.approx(103/13)


def test_shrinkage_follows_support():
    cost = np.array([[9.,2,3,0],[0,2,3,4],[0,2,4,4],[0,2,2,4]])
    tokens = np.array([[1.,1,1,0],[0,1,1,1],[0,1,1,1],[0,1,1,1]])
    energy = np.ones(4)
    raw = estimate(cost,energy,tokens,"base")[0]
    rate = estimate(cost,energy,tokens,"shrink")[0]
    prior = tokens.sum(0)*cost.sum()/tokens.sum()/4
    assert rate[0]==pytest.approx(prior[0])
    assert rate[1]==pytest.approx(raw[1]) and rate[3]==pytest.approx(raw[3])
    assert min(raw[2],prior[2])<rate[2]<max(raw[2],prior[2])


def test_an_unrouted_expert_scores_zero():
    cost = np.array([[1.,0],[2,0]])
    tokens = np.array([[1.,0],[1,0]])
    for m in METHODS:
        assert estimate(cost,np.ones(2),tokens,m)[0][1]==0


def test_projection():
    assert needed(.98)==pytest.approx(1)
    assert needed(.5)==pytest.approx(49)
    assert needed(.99)<1
    assert needed(0) is None and needed(None) is None


def test_rank_agreement_uses_shared_support_only():
    x = np.arange(6.),np.array([1,1,1,1,0,1],bool)
    y = np.array([0.,1,2,3,-9,-9]),np.array([1,1,1,1,1,0],bool)
    assert rho(x,y)==pytest.approx(1)


def held(scale=1.):
    rows,stats = [],{}
    for d in DOMAINS:
        for i in range(5):
            key = f"{d}-{i}"
            stats[key] = dict(n=1,a=torch.arange(384,dtype=torch.float64)*scale,counts=torch.ones(384,dtype=torch.long),
                              energy=2.,edges=torch.tensor([[1],[2]]),support=torch.tensor([1]),b=torch.tensor([5.]))
            rows.append(dict(id=key,family=d,domain=d,scored=1))
    return rows,stats


def test_held_out_cost_adds_singles_and_measured_pairs_per_family():
    table = values(*held(),dict(joint=[1,2],apart=[1,3],none=[]))
    assert table[DOMAINS[0]]["energy"].tolist()==[10]
    assert damage(table,MIX,"joint")==pytest.approx(4)
    assert damage(table,MIX,"apart")==pytest.approx(2)
    assert damage(table,MIX,"none")==0


def table(**value):
    return {d:dict(energy=np.ones(6),value={k:np.asarray(v,float) for k,v in value.items()}) for d in DOMAINS}


def test_regret_is_relative_to_current_picks_with_an_upper_bound():
    one = np.ones(6)
    folds = [table(base=one,cap=one*1.05,shrink=one,both=one*.9)]*3
    result = regret([folds,folds],MIX,7,draws=200,alpha=.0125)
    assert result["cap"]["mean"]==pytest.approx(.05) and result["cap"]["upper"]==pytest.approx(.05)
    assert result["shrink"]["mean"]==0 and result["both"]["upper"]==pytest.approx(-.1)
    noisy = [table(base=one,cap=[0,0,0,0,0,7],shrink=one,both=one)]*3
    wide = regret([noisy],MIX,7,draws=500,alpha=.0125)["cap"]
    assert wide["upper"]>wide["mean"]>0


def test_regret_skips_layers_without_positive_current_cost():
    one = np.ones(6)
    good = [table(base=one,cap=one,shrink=one,both=one)]*3
    bad = [table(base=one*0,cap=one,shrink=one,both=one)]*3
    result = regret([good,bad],MIX,7,draws=50,alpha=.0125)
    assert result["cap"]["skipped"]==[1] and result["cap"]["mean"]==0


def test_replay_damage_and_prediction():
    records = [dict(domain=d,energy=2.,loss=dict(a=1.,b=4.)) for d in DOMAINS for _ in range(3)]
    assert measured(records,MIX)==dict(a=pytest.approx(.5),b=pytest.approx(2))
    rate = np.tile(np.arange(384.),(7,1))
    pair = np.zeros((7,384,384))
    pair[:,1,2] = 5
    pair[:,2,1] = 1
    fit = dict(rate=rate,pair=pair)
    assert predicted(fit,MIX,[1,2])==pytest.approx(9)
    assert predicted(fit,MIX,[1,3])==pytest.approx(4)


PLAN = dict(halving=.5,tolerance=.01)


def result(mean,upper):
    return dict(mean=mean,upper=upper,pooled=mean,skipped=[])


def test_a_method_passes_only_when_all_three_rules_hold():
    families = dict(base=[900,1000,1100],cap=[400,500,5000],shrink=[400,600,700],both=[100,None,None])
    costs = dict(cap=result(0,.009),shrink=result(-.1,-.05),both=result(0,.02))
    replay = dict(base=[.9,.8],cap=[.9,.8],shrink=[.9,.8],both=[1,1])
    out = verdict(PLAN,families,costs,replay)
    assert out["cap"]["passed"] and out["cap"]["stability"] and out["cap"]["cost"] and out["cap"]["replay"]
    assert not out["shrink"]["stability"] and not out["shrink"]["passed"]
    assert not out["both"]["stability"] and not out["both"]["cost"] and not out["both"]["passed"]
    worse = verdict(PLAN,families,costs,dict(replay,cap=[.9,.7]))
    assert not worse["cap"]["replay"] and not worse["cap"]["passed"]


def test_the_plan_cannot_change_after_it_is_frozen(tmp_path):
    freeze(tmp_path/"plan.json",dict(PLAN,seed=1))
    freeze(tmp_path/"plan.json",dict(PLAN,seed=1))
    with pytest.raises(Exception,match="plan changed"):
        freeze(tmp_path/"plan.json",dict(PLAN,seed=2))


def test_noise_report_attributes_variance_to_the_unstable_domain():
    rows,stats = corpus(3,families=18)
    rng = np.random.default_rng(0)
    for r in rows:
        if r["domain"]==DOMAINS[2]:
            stats[r["id"]]["a"] = stats[r["id"]]["a"]*float(rng.uniform(0,60))
    table = units(rows,stats)
    folds = {s:{r["family"] for r in rows if r["split"]==s} for s in "ABC"}
    out = noise(table,MIX,folds,5,draws=100)
    assert sum(out["domains"].values())==pytest.approx(1)
    assert max(out["domains"],key=out["domains"].get)==DOMAINS[2]
    assert sum(out["support"]["share"])==pytest.approx(1)
    assert 0<=out["ties"]<=1 and -1<=out["simulated"]<=1 and len(out["observed"])==3
    assert 0<=out["clear"]<=8 and out["influence"]["families"]==len(rows)
