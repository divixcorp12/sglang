"""Fit-only protected paths, independent of development outcomes."""
import os
import sys
from pathlib import Path

import torch

from razor_budget import IDS, CORE, AUDIT, ROOTS
from razor_confidence import choose, stability
from razor_control import parent, validate_sequence
from razor_control_capture import inputs
from razor_damage import replay
from razor_stream import MODEL, arm_env, atomic, digest, read, require, revision

REFS = ("stage","prefix","position","parent","original")
LIMITS = (.25,.5,.75,1.,1.01)


def protected(layer):
    return IDS if layer==18 else ()


def guard(layer,mask):
    require(len(set(mask))==len(mask) and all(type(i)==int and 0<=i<384 for i in mask),"ID")
    require(not set(mask).intersection(protected(layer)),"protected expert")
    return mask


def candidates(layer,order):
    guard(layer,order)
    result = {str(i):order[:i] for i in range(len(order)+1)}
    if len(order)>=8:
        result["swap7"] = guard(layer,order[:6]+order[7:8])
    return result


def freeze(out,root):
    repair = out/"repaircontrol1"
    old,first,paths,mix = parent(out)
    rows = old+first+read(repair/"selection.json")["rows"]
    require(len({r["id"] for r in rows})==215,"fit overlap")
    inventory = read(out.parent/"inventory.json")
    for name,sha in inventory["hashes"].items():
        require(digest(MODEL/name)==sha,"teacher")
    layers = {}
    for l in AUDIT:
        side = ROOTS[0]/f"layer-{l:03}.rows.digests.json"
        require(digest(side)==inventory["sidecars"][l],"stride")
        stats = {}
        for p in paths:
            stats.update(torch.load(p/f"{l}.pt",weights_only=True,map_location="cpu"))
        path = repair/f"stats-{l}.pt"
        require(digest(path)==read(path.with_suffix(".json"))["sha"],"stats")
        stats.update(torch.load(path,weights_only=True,map_location="cpu")["stage"])
        folds = {}
        for f in "ABC":
            folds[f] = choose([r for r in rows if r["split"]==f],stats,mix,3200+l,excluded=protected(l))
        pool = choose(rows,stats,mix,4200+l,excluded=protected(l))
        masks = candidates(l,pool["order"])
        if l==18:
            require(set(masks["7"])==set(CORE),"seven")
        split = {f:candidates(l,v["order"]) for f,v in folds.items()}
        pairs = {}
        for key,mask in masks.items():
            if all(key in v for v in split.values()):
                fits = {f:dict(v,order=split[f][key]) for f,v in folds.items()}
                pairs[key] = stability(fits,len(mask))
        layers[l] = dict(stride=read(side)["layout"]["row_stride"],masks=masks,folds=split,
                         pairs=pairs,weak=pool["weak"],excluded=list(protected(l)),
                         reference=digest(out/"budget1"/f"direct-{l}.json"))
    atomic(root/"plan.json",dict(layers=layers,rev=revision(),refs=REFS,limits=LIMITS,
           dev=digest(out/"control1/capture.json"),method="paired family bootstrap max standardized excess",
           draws=10000,seed=1214,minimum=10,alpha=.05,rho=.98,jaccard=.95,export=False))


def main(out,root):
    os.environ.update(arm_env.base_env())
    root.mkdir(exist_ok=True)
    prior = out/"control1"
    _,dev = inputs(out,prior)
    cache = prior/"dev"
    validate_sequence(cache,dev,AUDIT)
    if not (root/"plan.json").exists():
        freeze(out,root)
    plan = read(root/"plan.json")
    require(plan["rev"]==revision() and plan["dev"]==digest(prior/"capture.json"),"pin")
    for l in (18,*[j for j in AUDIT if j!=18]):
        masks = plan["layers"][str(l)]["masks"]
        for ids in masks.values():
            guard(l,ids)
        path = root/f"direct-{l}.json"
        if not path.exists():
            result = replay(l,dev,cache,masks)
            result["pin"] = digest(root/"plan.json")
            atomic(path,result)
        result = read(path)
        require(result["pin"]==digest(root/"plan.json") and result["masks"]==masks,"drift")
        require(all(r["loss"]["0"]==r["noise"]==0 for r in result["records"]),"all keep")
        print("verified",l,flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
