"""Prospectively matched family trial on bank2 with a fixed hybrid sampling policy."""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from razor_multiwindow import DOMAINS, atomic, collect, digest, guard, measure, read, require, revision

ACTIVE = ("math","science","research_qa","tools")
SEED = 23122026


def windows(row):
    n = row["tokens"]
    require(n>=2048,"short")
    result = dict(held=np.arange(n-1024,n))
    if row["domain"] in ACTIVE:
        starts = np.linspace(0,n-1280,4,dtype=int)
        result["multi"] = np.concatenate([np.arange(i,i+256) for i in starts])
    return result


def match(rows,excluded):
    rng = random.Random(SEED)
    pools = defaultdict(list)
    for r in rows:
        if r["id"] not in excluded:
            pools[r["domain"],r["source"]].append(r)
    blocks = []
    for (domain,source),pool in sorted(pools.items()):
        size = 3 if domain in ACTIVE else 2
        pool.sort(key=lambda r:(r["tokens"],r["id"]))
        # Lexicographically maximize contiguous blocks, then minimize length mismatch.
        best = [(0,0.,[])]
        for j in range(1,len(pool)+1):
            state = best[j-1]
            if j>=size:
                segment = pool[j-size:j]
                ratio = segment[-1]["tokens"]/segment[0]["tokens"]
                if ratio<=1.25:
                    count,cost,prev = best[j-size]
                    candidate = count+1,cost-ratio+1,prev+[[r["id"] for r in segment]]
                    if candidate[:2]>state[:2]:
                        state = candidate
            best.append(state)
        for group in best[-1][2]:
            rng.shuffle(group)
            blocks.append(group)
    rng.shuffle(blocks)
    return blocks


def design(out,root):
    bank = out/"bank2"
    prior = read(out/"multi1/plan.json")
    require(prior["bank"]==digest(bank/"bank.json") and prior["prior"]==digest(out/"coverage1/design.json"),"prior")
    meta = read(bank/"bank.json")
    require(digest(bank/"manifest.jsonl")==meta["manifest"],"bank")
    rows = list(map(json.loads,(bank/"manifest.jsonl").read_text().splitlines()))
    for k in ("family","task","id","token_sha","record","content"):
        require(len({r[k] for r in rows})==len(rows)==585,"duplicate "+k)
    excluded = set(sum(meta["blocks"],[]))|set(prior["records"])
    require(len(excluded)==123 and excluded<={r["id"] for r in rows},"prior families")
    blocks = match(rows,excluded)
    keys = sum(blocks,[])
    require(not set(keys)&excluded and len(set(keys))==len(keys),"leak")
    records = {r["id"]:r for r in rows if r["id"] in keys}
    for weak in prior["target"].values():
        for l,v in weak.items():
            ids = {int(i) for k in v for i in k.split("-")}
            guard(int(l),list(ids))
            if l=="17":
                require(len(ids)==6 and 98 not in ids,"layer 17")
    plan = dict(rev=revision(),seed=SEED,active=ACTIVE,blocks=blocks,records=records,target=prior["target"],
                bank=prior["bank"],previous=digest(out/"multi1/plan.json"),excluded=sorted(excluded),
                unmatched=sorted({r["id"] for r in rows}-excluded-set(keys)),
                mix=meta["mix"],draws=20000,primary="mean hybrid minus random weak pair incidences per block",
                secondary="active blocks, domain means, fixed mix, unseen pairs and exact rotated expectation",
                assignment="first random, then best screen of two on active blocks or second random elsewhere",
                screen="four evenly spaced 256 token spans before final 1024; first candidate wins ties",
                evaluation="final 1024; paired block bootstrap within domain; 95% percentile interval",
                tokens=sum(r["tokens"] for r in records.values()),calibration=False,export=False)
    root.mkdir(exist_ok=True)
    if not (root/"plan.json").exists():
        atomic(root/"plan.json",plan)
    require(read(root/"plan.json")==json.loads(json.dumps(plan)),"design changed")
    print("frozen",digest(root/"plan.json"),len(keys),len(blocks),plan["tokens"],flush=True)
    return plan


def select(block,screen):
    return block[0],block[1] if len(block)==2 else max(block[1:],key=lambda k:screen[k]["score"])


def rotated(block,screen,values):
    if len(block)==2:
        return 0.
    gains = []
    for a,b in ((0,1),(0,2),(1,2)):
        x,y = block[a],block[b]
        delta = screen[x]["score"]-screen[y]["score"]
        gains.append(np.sign(delta)*(values[x]-values[y])/2)
    return float(np.mean(gains))


def estimate(values,groups,weights):
    w = np.asarray(weights,float)
    w /= w.sum()
    est = sum(w[i]*values[index].mean() for i,(index,draw) in enumerate(groups))
    samples = sum(w[i]*values[draw].mean(1) for i,(index,draw) in enumerate(groups))
    lo,hi = np.quantile(samples,[.025,.975])
    return dict(mean=est,low=lo,high=hi)


def analyze(root,plan):
    rows = plan["records"]
    blocks = plan["blocks"]
    screen = {k:measure(root,plan,k,"multi") for k,r in rows.items() if r["domain"] in ACTIVE}
    pairs = [list(select(b,screen)) for b in blocks]
    # Freeze both arms and all sensitivity-screen scores before any outcome is read.
    pin = root/"picks.json"
    if not pin.exists():
        atomic(pin,dict(screen=screen,pairs=pairs))
    require(read(pin)==dict(screen=screen,pairs=pairs),"selection drift")
    held = {k:measure(root,plan,k,"held") for k in rows}
    rng = np.random.default_rng(SEED)
    groups = []
    for d in DOMAINS:
        idx = np.array([i for i,b in enumerate(blocks) if rows[b[0]]["domain"]==d])
        require(len(idx)>=2,"insufficient blocks")
        groups.append((idx,rng.choice(idx,(plan["draws"],len(idx)))))
    counts = [len(i) for i,_ in groups]
    weights = dict(full=counts,active=[n*(d in ACTIVE) for d,n in zip(DOMAINS,counts)],
                   mix=[plan["mix"][d] for d in DOMAINS])
    results = {}
    for key in ("pair","unseen","single","score"):
        v = {k:x[key] for k,x in held.items()}
        arr = np.array([[v[a],v[b]] for a,b in pairs],float)
        delta = arr[:,1]-arr[:,0]
        sens = np.array([rotated(b,screen,v) for b in blocks])
        results[key] = dict(totals=arr.sum(0).tolist(),bounds={k:estimate(delta,groups,w) for k,w in weights.items()},
                rotated={k:estimate(sens,groups,w) for k,w in weights.items()},
                domains={d:dict(n=len(g[0]),totals=arr[g[0]].sum(0).tolist(),**estimate(delta,[g],[1]))
                         for d,g in zip(DOMAINS,groups)})
    seconds = {k:read(root/k/"receipt.json")["seconds"] for k in rows}
    costs = {}
    for name,keys in dict(random=[b[0] for b in blocks],hybrid=[k for b in blocks for k in b[1:]],trial=list(rows)).items():
        costs[name] = dict(histories=len(keys),seconds=sum(seconds[k] for k in keys),tokens=sum(rows[k]["tokens"] for k in keys))
    atomic(root/"results.json",dict(results=results,costs=costs,held=held,plan=digest(root/"plan.json"),resume=False))


if __name__=="__main__":
    out,root = map(Path,sys.argv[1:3])
    plan = design(out,root)
    if len(sys.argv)==3:
        collect(out,root,plan,window_fn=windows)
        analyze(root,plan)
