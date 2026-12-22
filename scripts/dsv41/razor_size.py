"""CPU-only repeated three-way stratified disjoint family subsampling."""
import itertools
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from razor_quality import (AUDIT, candidates, choose, parent, protected, stability,
                           atomic, digest, read, require, revision)
from razor_confidence import DOMAINS


def partitions(rows,n,seed):
    rng = np.random.default_rng(seed)
    by = {}
    for r in rows:
        by.setdefault(r["family"],r["domain"])
    groups = [[f for f,d in by.items() if d==domain] for domain in DOMAINS]
    for g in groups:
        rng.shuffle(g)
    require(3*n<=len(by),"insufficient independent families")
    # Retain domain representation in each fold and randomize leftover assignment.
    base = [g[:3] for g in groups]
    rest = [x for g in groups for x in g[3:]]
    rng.shuffle(rest)
    chosen = []
    for g in groups:
        k = max(3,int(3*n*len(g)/len(by)))
        chosen.extend(g[:k])
    used = set(chosen)
    chosen += [f for f in rest if f not in used][:3*n-len(chosen)]
    require(len(chosen)==len(set(chosen))==3*n,"allocation")
    return [set(chosen[i::3]) for i in range(3)]


def load(out):
    old,first,paths,mix = parent(out)
    rows = old+first+read(out/"repaircontrol1/selection.json")["rows"]
    require(len({r["family"] for r in rows})==195,"drift")
    return rows,paths,mix


def data(out,paths,l):
    stats = {}
    for p in paths:
        stats.update(torch.load(p/f"{l}.pt",weights_only=True,map_location="cpu"))
    path = out/"repaircontrol1"/f"stats-{l}.pt"
    require(digest(path)==read(path.with_suffix(".json"))["sha"],"stats")
    stats.update(torch.load(path,weights_only=True,map_location="cpu")["stage"])
    return stats


def run(args):
    out,root,l,rows,paths,mix = args
    stats = data(out,paths,l)
    spec = read(out/"quality1/screened-frontier.json")["frontier"]["1.01"]["observed"]["layers"][str(l)]
    key = spec["key"]
    results = []
    for n in (45,55,65):
        for rep in range(16):
            groups = partitions(rows,n,42000+rep)
            folds = {}
            for i,g in enumerate(groups):
                sample = [r for r in rows if r["family"] in g]
                fit = choose(sample,stats,mix,3200+l,excluded=protected(l))
                fit["order"] = candidates(l,fit["order"]).get(key,[])
                folds[str(i)] = fit
            pairs = stability(folds,spec["rows"])
            results.append(dict(n=n,rep=rep,pairs=pairs,masks=[v["order"] for v in folds.values()],
                targets=[set(v["order"])==set(spec["ids"]) for v in folds.values()],
                supported=[v["supported"] for v in folds.values()]))
        print(l,n,flush=True)
    atomic(root/f"exact-{l}.json",results)


def main(out,root):
    root.mkdir()
    rows,paths,mix = load(out)
    atomic(root/"design.json",dict(revision=revision(),fit=len(rows),families=195,
        domains={d:len({r["family"] for r in rows if r["domain"]==d}) for d in DOMAINS},
        observed=digest(out/"quality1/screened-frontier.json"),seed=42000,replicates=16))
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(run,[(out,root,l,rows,paths,mix) for l in AUDIT]))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
