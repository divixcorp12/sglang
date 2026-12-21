"""Report first-step fold stability. This never produces an exportable mask."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from razor_stream import atomic, completed, digest, read, require, windows
from sglang.srt.calibration.razor_hope.oracle import solve


def build(records, rows, mixture, seed, bootstrap=False):
    # Objective and uncertainty keep each source domain's fixed mixture weight.
    domains = sorted({r["domain"] for r in rows})
    n = len(domains)
    weights = torch.tensor([mixture[d] for d in domains], dtype=torch.float64)
    weights /= weights.sum()
    a = torch.zeros(n,384,dtype=torch.float64)
    pair = torch.zeros(n,384,384,dtype=torch.float64)
    tokens = torch.zeros(n,384,dtype=torch.long)
    histories = torch.zeros_like(tokens)
    pair_counts = torch.zeros(384,384,dtype=torch.long)
    pair_histories = torch.zeros_like(pair_counts)
    energy = torch.zeros(n,dtype=torch.float64)
    rng = np.random.default_rng(seed)
    boot = np.zeros((1000,384)) if bootstrap else None
    for i,d in enumerate(domains):
        subset = [records[r["id"]] for r in rows if r["domain"] == d]
        for v in subset:
            a[i] += v["a"]
            tokens[i] += v["counts"]
            histories[i] += v["counts"] > 0
            energy[i] += v["energy"]
            edges = tuple(v["edges"].long())
            pair[i][edges] += v["b"]
            pair_counts[edges] += v["support"]
            pair_histories[edges] += 1
        if bootstrap:
            sample = rng.multinomial(len(subset), np.full(len(subset),1/len(subset)),size=1000)
            raw = torch.stack([v["a"] for v in subset]).numpy()
            norm = sample @ np.array([v["energy"] for v in subset])
            boot += float(weights[i]) * (sample @ raw) / norm[:,None]
    pair = pair + pair.transpose(1,2)
    counts = tokens.sum(0)
    independent = histories.sum(0)
    supported = (counts>=100) & (independent>=30)
    scores = weights @ (a/energy[:,None])
    forbidden = counts == 0
    for i in range(n):
        conditional = a[i]/tokens[i].clamp_min(1)
        forbidden[conditional.masked_fill(tokens[i]==0,-torch.inf).argsort(descending=True)[:4]] = True
    steps = min(32,int((~forbidden).sum()))
    chosen, _ = solve(torch.zeros_like(energy),a,pair,energy,weights,forbidden,steps)
    singles, _ = solve(torch.zeros_like(energy),a,torch.zeros_like(pair),energy,weights,forbidden,steps)
    weak = [j for j in chosen if not supported[j]]
    weak_pairs = [(j,k) for j,k in itertools.combinations(sorted(chosen),2)
                  if pair_counts[j,k] < 100 or pair_histories[j,k] < 30]
    info = dict(histories=len(rows), scored=sum(r["scored"] for r in rows), covered=int((counts>0).sum()),
                supported=int(supported.sum()), excluded_ids=(~supported).nonzero().flatten().tolist(),
                diagnostic_ids=chosen, single_only_ids=singles, weak_ids=weak, weak_pairs=len(weak_pairs),
                boundary={str(j):[int(counts[j]),int(independent[j])] for j in chosen},
                domains={d:dict(tokens=int(tokens[i].sum())//6,energy=float(energy[i]),
                                supported=int(((tokens[i]>=100)&(histories[i]>=30)).sum()))
                         for i,d in enumerate(domains)})
    if bootstrap:
        boot[:,forbidden.numpy()] = np.inf
        selections = np.argsort(boot,axis=1,kind="stable")[:,:steps]
        info["single_rank_frequency"] = (np.bincount(selections.ravel(),minlength=384)/1000).tolist()
    return info,scores,supported


def compare(x,y):
    shared = x[2] & y[2]
    rho = float(spearmanr(x[1][shared],y[1][shared]).statistic) if shared.sum() >= 3 else np.nan
    first, second = (set(z[0]["diagnostic_ids"]) for z in (x,y))
    return dict(shared=int(shared.sum()),spearman=rho if np.isfinite(rho) else None,
                jaccard=len(first&second)/max(1,len(first|second)), changed_ids=sorted(first^second))


def evaluate(corpus, root, output):
    config = read(root/"run.json")
    require(not config["smoke"] and config["corpus"] == digest(corpus/"coverage.json"), "wrong corpus")
    coverage = read(corpus/"coverage.json")
    require(coverage["manifest"] == digest(corpus/"manifest.jsonl"), "manifest drift")
    rows = list(map(json.loads,(corpus/"manifest.jsonl").read_text().splitlines()))
    groups = list(windows(rows,config["window"]))
    committed = []
    for i,group in enumerate(groups):
        folder = root/f"window-{i:03}"
        if not completed(folder,group,digest(root/"run.json")):
            break
        committed.append(folder/read(folder/"complete.json")["attempt"])
    fit = sum(groups[:len(committed)],[])
    require(fit, "no complete window")
    result = dict(scored=sum(r["scored"] for r in fit), windows=len(committed), full=len(committed)==len(groups),
                  bootstrap="1000 stratified whole-history replicates for single ranks only",
                  verdict="inconclusive", export=False, layers=[])
    for layer in range(40):
        data = {}
        for path in committed:
            values = torch.load(path/f"{layer}.pt",map_location="cpu",weights_only=True)
            require(not data.keys() & values.keys(), "overlap")
            data.update(values)
        require(all(data[r["id"]]["n"] == r["scored"] for r in fit),"missing scores")
        folds = {s:build(data,[r for r in fit if r["split"]==s],coverage["mix"],layer)
                 for s in "ABC" if any(r["split"]==s for r in fit)}
        pooled = build(data,fit,coverage["mix"],layer,True)
        comparisons = {a+b:compare(folds[a],folds[b]) for a,b in itertools.combinations(folds,2)}
        earlier = {}
        for target in [500000,1000000]:
            if result["scored"] > target:
                prefix = []
                for r in fit:
                    prefix.append(r)
                    if sum(v["scored"] for v in prefix) >= target:
                        break
                prior = build(data,prefix,coverage["mix"],layer)
                earlier[str(prior[0]["scored"])] = compare(prior,pooled)
        result["layers"].append(dict(layer=layer,folds={s:v[0] for s,v in folds.items()},
                                      pooled=pooled[0], comparisons=comparisons, earlier=earlier))
        print(layer,pooled[0]["supported"],pooled[0]["weak_pairs"],
              [round(c["jaccard"],3) for c in comparisons.values()],flush=True)
    atomic(output,result)


if __name__ == "__main__":
    evaluate(*map(Path,sys.argv[1:]))
