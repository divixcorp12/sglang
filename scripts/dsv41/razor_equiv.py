"""Exploratory equivalence of independent fit-fold paths at fixed budgets."""
import itertools
import os
import sys
from pathlib import Path

import numpy as np

from razor_quality import (AUDIT, guard, replay, validate_sequence, inputs, arm_env,
                           require, revision, atomic, digest, read)
from razor_confidence import DOMAINS

MARGIN = .01


def decide(point,width,valid):
    if not valid:
        return "inconclusive"
    if abs(point)+width<MARGIN:
        return "equivalent"
    if abs(point)-width>MARGIN:
        return "different"
    return "inconclusive"


def contrast(x,y,noise,active,draws):
    mean = (x+y)/2
    denom = draws@mean
    if active<10 or mean.sum()<=noise.sum() or (denom<=draws@noise).any():
        return None,None,None
    point = float((x-y).sum()/mean.sum())
    err = (draws@(x-y))/denom-point
    se = float(err.std())
    return point,se,abs(err)/se if se else np.zeros(len(err))


def plan_masks(l,spec,key):
    paths = dict(pool=spec["masks"],**spec["folds"])
    masks = {name:guard(l,path[key]) for name,path in paths.items()}
    require(len(set(map(len,masks.values())))==1,"budget")
    if l==17:
        for name,path in paths.items():
            masks[name+"6"] = guard(l,[j for j in path["10"] if j!=98][:6])
            require(len(masks[name+"6"])==6,"six")
        require(set(masks["pool6"])==set(masks["pool"])-{98},"98")
    return masks


def bounds(root,plan):
    rng = np.random.default_rng(plan["seed"])
    maxima = np.zeros(plan["draws"])
    samples,tests = {},{}
    for l in AUDIT:
        data = read(root/f"direct-{l}.json")
        rows = data["records"]
        require(len(rows)==len({r["family"] for r in rows})==73,"independence")
        masks = data["masks"]
        pairs = list(itertools.combinations(("A","B","C","pool"),2))
        if l==17:
            pairs += [(i+"6",j+"6") for i,j in pairs]+[("pool6","pool")]
        for i,j in pairs:
            test = dict(same=set(masks[i])==set(masks[j]),domains={})
            tests[f"{l}-{i}-{j}"] = test
            for d in DOMAINS:
                b = [r for r in rows if r["domain"]==d]
                order = [r["family"] for r in b]
                n = len(order)
                if d not in samples:
                    samples[d] = order,rng.multinomial(n,np.full(n,1/n),size=len(maxima))
                ids,draws = samples[d]
                require(ids==order,"family order")
                x,y = [np.array([r["loss"][k] for r in b]) for k in (i,j)]
                active = sum(bool(r["affected"][i] or r["affected"][j]) for r in b)
                noise = np.array([r["noise"] for r in b])
                point,se,z = contrast(x,y,noise,active,draws)
                if z is not None:
                    maxima = np.maximum(maxima,z)
                energy = sum(r["energy"] for r in b)
                test["domains"][d] = dict(n=n,active=active,left=x.sum()/energy,right=y.sum()/energy,
                                           point=point,se=se)
    critical = float(np.quantile(maxima,.95))
    for t in tests.values():
        for v in t["domains"].values():
            width = critical*v["se"] if v["se"] is not None else None
            v.update(width=width,status=decide(v["point"],width,width is not None))
        states = {v["status"] for v in t["domains"].values()}
        t["status"] = ("identical" if t["same"] else "different" if "different" in states else
                       "equivalent" if states=={"equivalent"} else "inconclusive")
    atomic(root/"results.json",dict(tests=tests,critical=critical,resume=False,export=False))


def main(out,root):
    os.environ.update(arm_env.base_env())
    prior = out/"control1"
    _,dev = inputs(out,prior)
    validate_sequence(prior/"dev",dev,AUDIT)
    q = out/"quality1"
    source = read(q/"plan.json")["layers"]
    obs = read(q/"screened-frontier.json")["frontier"]["1.01"]["observed"]["layers"]
    plan = dict(seed=2414,draws=10000,margin=MARGIN,alpha=.05,metric="paired symmetric relative damage",
                revision=revision(),capture=digest(prior/"capture.json"),
                masks={l:plan_masks(int(l),source[l],r["key"]) for l,r in obs.items()})
    root.mkdir(exist_ok=True)
    if not (root/"plan.json").exists():
        atomic(root/"plan.json",plan)
    require(read(root/"plan.json")==plan,"plan drift")
    for l in (17,18,1,9,11,30,32,39):
        path = root/f"direct-{l}.json"
        masks = plan["masks"][str(l)]
        if not path.exists():
            atomic(path,replay(l,dev,prior/"dev",masks))
        trial = read(path)
        require(trial["masks"]==masks,"mask drift")
        for r,s in zip(trial["records"],read(q/f"direct-{l}.json")["records"],strict=True):
            require(r["family"]==s["family"] and r["loss"]["pool"]==s["loss"][obs[str(l)]["key"]]
                    and r["noise"]==0,"control")
            if l==17:
                require(r["loss"]["pool6"]==s["loss"]["6"],"six control")
        print("verified",l,flush=True)
    bounds(root,plan)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
