"""Frozen first-step diagnostic masks. No physical export or serving changes."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from razor_stream import atomic, read, require, digest, windows, completed

DOMAINS = ["repo","code","math","tools","long","research_qa","science"]


def dataset(folder, name):
    corpus, root = folder/name, folder/"fit"
    coverage = read(corpus/"coverage.json")
    pin = root/"run.json"
    cfg = read(pin)
    require(cfg["corpus"]==digest(corpus/"coverage.json") and
            coverage["manifest"]==digest(corpus/"manifest.jsonl"),"source drift")
    rows = list(map(json.loads,(corpus/"manifest.jsonl").read_text().splitlines()))
    paths = []
    for i,part in enumerate(windows(rows,cfg["window"])):
        window = root/f"window-{i:03}"
        require(completed(window,part,digest(pin)), "unfinished")
        paths.append(window/read(window/"complete.json")["attempt"])
    return rows,paths,cfg,coverage


def union(old,new):
    rows,paths,pin,coverage = old
    if not new:
        return rows,paths,coverage
    more,extra,cfg,meta = new
    require(meta["parent"]==coverage["manifest"],"parent mismatch")
    for key in ("inventory","codebook","mask","scale","target","fallback"):
        require(cfg[key]==pin[key],key)
    for key in ("family","task","content","token_sha","id"):
        require(not {r[key] for r in rows}.intersection(r[key] for r in more),key)
    return rows+more,paths+extra,coverage


def choose(rows, stats, mix, seed, *, excluded=()):
    # Bootstrap whole families within each stratum. Penalize upper-tail single costs,
    # ignore poorly observed pair corrections, and protect extreme conditional damage.
    rng = np.random.default_rng(seed)
    n = len(DOMAINS)
    a = np.zeros((n,384))
    upper = np.zeros_like(a)
    b = np.zeros((n,384,384))
    protected = np.zeros(384,bool)
    hits = np.zeros(384,int)
    families = np.zeros(384,int)
    weak = np.zeros(384,bool)
    for i,d in enumerate(DOMAINS):
        bucket = {}
        pair_counts = np.zeros((384,384))
        pair_families = np.zeros_like(pair_counts)
        tokens = np.zeros(384,int)
        for row in rows:
            if row["domain"]!=d:
                continue
            rec = stats[row["id"]]
            require(rec["n"]==row["scored"], "score drift")
            units = bucket.setdefault(row["family"],[np.zeros(384),0.,np.zeros(384,bool),set()])
            units[0] += rec["a"].numpy()
            units[1] += rec["energy"]
            units[2] |= rec["counts"].numpy()>0
            tokens += rec["counts"].numpy()
            x,y = rec["edges"].numpy()
            b[i,x,y] += rec["b"].numpy()
            pair_counts[x,y] += rec["support"].numpy()
            units[3].update((x*384+y).tolist())
        require(bucket, "empty domain "+d)
        costs,energy,seen,edges = zip(*bucket.values())
        for edge in edges:
            pair_families.ravel()[list(edge)] += 1
        b[i][(pair_counts<100)|(pair_families<30)] = 0
        b[i] /= sum(energy)
        a[i] = np.sum(costs,axis=0)/sum(energy)
        draws = rng.multinomial(len(costs), np.full(len(costs),1/len(costs)),size=1000)
        boot = (draws@np.array(costs))/(draws@np.array(energy))[:,None]
        upper[i] = np.maximum(a[i],np.quantile(boot,.95,axis=0))
        # A missing domain is uncertain, never a zero-cost observation.
        low = (tokens<100)|(np.sum(seen,axis=0)<30)
        upper[i,low] += np.quantile(a[i],.75)/np.sqrt(1+np.sum(seen,axis=0)[low])
        weak |= low
        hits += tokens
        families += np.sum(seen,axis=0)
        conditional = np.sum(costs,axis=0)/np.maximum(tokens,1)
        protected[np.argsort(-conditional,kind="stable")[:4]] = True
    protected[list(excluded)] = True
    eligible = (hits>=100)&(families>=30)&~protected
    weights = np.array([mix[d] for d in DOMAINS],float)
    weights /= weights.sum()
    chosen = []
    costs = upper.copy()
    base = np.zeros(n)
    for _ in range(min(10,int(eligible.sum()))):
        values = costs + base[:,None]
        score = weights@values + .25*values.max(axis=0)
        score[~eligible] = np.inf
        j = int(score.argmin())
        chosen.append(j)
        eligible[j] = False
        base += costs[:,j]
        costs += b[:,j,:]+b[:,:,j]
    supported = (hits>=100)&(families>=30)
    return dict(order=chosen, supported=int(supported.sum()),protected=int(protected.sum()),
                weak=[j for j in chosen if weak[j]], scores=(weights@a).tolist(),
                support=supported.tolist())


def stability(folds, step):
    report = {}
    for i,j in itertools.combinations(folds,2):
        x,y = folds[i],folds[j]
        left,right = [set(z["order"][:step]) for z in (x,y)]
        ok = np.array(x["support"])&np.array(y["support"])
        rho = spearmanr(np.array(x["scores"])[ok],np.array(y["scores"])[ok]).statistic if ok.sum()>2 else None
        report[i+j] = dict(jaccard=len(left&right)/max(1,len(left|right)), swaps=len(left-right),
                           rho=float(rho) if rho is not None and np.isfinite(rho) else None)
    return report


def analyze(parent,extension,out):
    old = dataset(parent,"corpus2")
    rows,paths,meta = union(old,dataset(extension,"data2") if extension else None)
    fit = [r for r in rows if r["split"] in ("A","B","C")]
    require(sum(r["scored"] for r in fit)==(3000000 if extension else 2000000),"fit count")
    target = {**dict.fromkeys(DOMAINS,0), **dict(repo=19.5,code=40.5,tools=33,long=7)}
    layers = []
    for layer in range(40):
        stats = {}
        for p in paths:
            chunk = torch.load(p/f"{layer}.pt",weights_only=True,map_location="cpu")
            require(not stats.keys()&chunk.keys(),"duplicate statistics")
            stats.update(chunk)
        folds = {s:choose([r for r in fit if r["split"]==s],stats,meta["mix"],3200+layer)
                 for s in "ABC"}
        pooled = choose(fit,stats,meta["mix"],4200+layer)
        targeted = choose(fit,stats,target,4200+layer)
        masks = {}
        for step in (2,8):
            ids = pooled["order"]
            require(len(ids)>=step+2,"insufficient support")
            masks[str(step)] = dict(base=ids[:step],swap1=ids[:step-1]+ids[step:step+1],
                                    swap2=ids[:step-2]+ids[step:step+2],target=targeted["order"][:step],
                                    **{s:v["order"][:step] for s,v in folds.items()})
        layers.append(dict(layer=layer,masks=masks,weak=pooled["weak"],protected=pooled["protected"],
                           folds={s:v["supported"] for s,v in folds.items()},
                           stability={str(k):stability(folds,k) for k in (2,8)}))
        print(layer,pooled["order"][:2],flush=True)
    atomic(out,dict(layers=layers,fit=len(fit),families=len({r["family"] for r in fit}),
                    mixture=meta["mix"],target=target,export=False))


if __name__=="__main__":
    analyze(Path(sys.argv[1]),Path(sys.argv[2]) if sys.argv[2]!="-" else None,Path(sys.argv[3]))
