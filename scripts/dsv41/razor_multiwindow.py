"""Matched coverage pilot. Freeze assignment before capture and picks before outcome scoring."""
import json
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from razor_coverage_pilot import inspect, metric, choose_block
from razor_confidence import DOMAINS
from razor_quality import AUDIT, guard
from razor_stream import MODEL, atomic, capture, digest, read, require, revision, server

SEED = 261222
ARMS = ("random","single","multi")


def windows(n):
    require(n>=4096,"length")
    starts = np.linspace(0,n-2304,4,dtype=int)
    multi = np.concatenate([np.arange(i,i+256) for i in starts])
    return dict(single=np.arange(n-2048,n-1024),multi=multi,held=np.arange(n-1024,n))


def match(rows,excluded):
    rng = random.Random(SEED)
    families = {r["family"] for r in rows if r["id"] in excluded}
    pools = defaultdict(list)
    for r in rows:
        if r["family"] not in families and 4096<=r["tokens"]<=32760:
            pools[r["domain"],r["source"]].append(r)
    blocks = []
    for d in DOMAINS:
        groups = []
        for (domain,_),pool in pools.items():
            if domain!=d:
                continue
            pool.sort(key=lambda x:(x["tokens"],x["id"]))
            while len(pool)>=3:
                if pool[2]["tokens"]>1.25*pool[0]["tokens"]:
                    pool.pop(0)
                    continue
                groups.append(pool[:3])
                del pool[:3]
        require(len(groups)>=4,"short domain "+d)
        groups.sort(key=lambda g:g[1]["tokens"])
        for part in np.array_split(np.arange(len(groups)),4):
            triple = groups[rng.choice(part)]
            rng.shuffle(triple)
            blocks.append([r["id"] for r in triple])
    return blocks


def design(out,root):
    bank = out/"bank2"
    cfg = read(bank/"bank.json")
    prior = read(out/"coverage1/design.json")
    require(prior["bank"]==digest(bank/"bank.json") and cfg["manifest"]==digest(bank/"manifest.jsonl"),"bank")
    rows = list(map(json.loads,(bank/"manifest.jsonl").read_text().splitlines()))
    excluded = set(sum(prior["blocks"],[]))
    require(len(excluded)==39 and len({r["family"] for r in rows})==len(rows)==585,"family count")
    blocks = match(rows,excluded)
    keys = set(sum(blocks,[]))
    require(len(keys)==84 and not keys&excluded,"overlap")
    records = {r["id"]:r for r in rows if r["id"] in keys}
    target = prior["target"]
    for weak in target.values():
        for l,items in weak.items():
            ids = {int(i) for k in items for i in k.split("-")}
            guard(int(l),list(ids))
            if l=="17":
                weak[l] = {k:v for k,v in items.items() if "98" not in k.split("-")}
                require(len({i for k in weak[l] for i in k.split("-")})==6,"L17")
    n = sum(r["tokens"] for r in records.values())
    require(n<=1800000,"pilot cap")
    plan = dict(seed=SEED,bank=prior["bank"],prior=digest(out/"coverage1/design.json"),
                blocks=blocks,records=records,rev=revision(),tokens=n,target=target,
                primary="mean paired difference in weak layer-pair incidences, multi minus random",
                secondary="single vs random, multi vs single, marginal and unseen incidences",
                windows="single penultimate 1024, multi four 256 evenly spaced before single, held final 1024",
                uncertainty="20000 stratified paired block bootstrap draws, central 95 percent",
                resume=False,export=False)
    root.mkdir(exist_ok=True)
    pin = root/"plan.json"
    if not pin.exists():
        atomic(pin,plan)
    require(read(pin)==plan,"design drift")
    print("frozen",digest(pin),len(keys),n,flush=True)
    return plan


def collect(out,root,plan,*,window_fn=None):
    todo = [r for r in plan["records"].values() if not (root/r["id"]).exists()]
    if not todo:
        return
    for name,sha in read(out.parent/"inventory.json")["hashes"].items():
        require(digest(MODEL/name)==sha,"teacher")
    log = Path(tempfile.mkdtemp(dir=root,prefix="session-"))
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as work, server(log,Path(work)) as proc:
        for r in todo:
            require(shutil.disk_usage(root).free>r["tokens"]*1200000,"disk")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                path = Path(tmp)
                result = capture(proc,Path(work),out/"bank2",[dict(r,split="multi")],path)[r["id"]]
                cache = path/"cache"
                cache.mkdir()
                spans = windows(r["tokens"]) if window_fn is None else window_fn(r)
                files = {}
                for l in AUDIT:
                    parts = sorted((path/r["id"]).glob(f"layer-{l:02}-*.pt"))
                    batch = [int(p.stem.split("-")[-1]) for p in parts]
                    if l==AUDIT[0]:
                        expected = list(range(batch[0],batch[0]+(r["tokens"]+4095)//4096))
                    require(batch==expected,"batch alignment")
                    ids = np.concatenate([torch.load(p,map_location="cpu",weights_only=True)["ids"].numpy() for p in parts])
                    require(ids.shape==(r["tokens"],6) and not (np.diff(np.sort(ids,axis=1))==0).any(),"routes")
                    for name,index in spans.items():
                        file = cache/f"{l}-{name}.npy"
                        np.save(file,ids[index].astype(np.int16))
                        files[file.name] = digest(file)
                atomic(cache/"receipt.json",dict(files=files,seconds=result["result"]["seconds"],pin=digest(root/"plan.json")))
                cache.rename(root/r["id"])
    atomic(log/"timing.json",dict(seconds=time.monotonic()-start,histories=len(todo)))


def measure(root,plan,k,arm):
    folder = root/k
    receipt = read(folder/"receipt.json")
    require(receipt["pin"]==digest(root/"plan.json"),"receipt")
    weak = plan["target"][plan["records"][k]["domain"]]
    hits = {}
    for l in AUDIT:
        file = folder/f"{l}-{arm}.npy"
        require(digest(file)==receipt["files"][file.name],"cache")
        hits[str(l)] = inspect(np.load(file,allow_pickle=False),weak[str(l)])
    return metric(hits,weak)


def interval(values,indices):
    values = np.array(values,float)
    lo,hi = np.quantile(values[indices].mean(1),[.025,.975])
    return dict(mean=values.mean(),low=lo,high=hi,wins=int((values>0).sum()),ties=int((values==0).sum()))


def analyze(root,plan):
    screen = {a:{k:measure(root,plan,k,a) for b in plan["blocks"] for k in b[1:]} for a in ARMS[1:]}
    picks = [dict(random=b[0],**{a:choose_block(b,v)[1] for a,v in screen.items()}) for b in plan["blocks"]]
    pin = root/"picks.json"
    if not pin.exists():
        atomic(pin,dict(picks=picks,screen=screen))
    require(read(pin)==dict(picks=picks,screen=screen),"selection drift")
    held = {k:measure(root,plan,k,"held") for k in plan["records"]}
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.integers(i,i+4,(20000,4)) for i in range(0,28,4)],axis=1)
    results = {}
    for key in ("pair","unseen","single","score"):
        scores = {a:np.array([held[b[a]][key] for b in picks],float) for a in ARMS}
        results[key] = dict(totals={a:x.sum() for a,x in scores.items()},
            contrasts={a+"-"+b:interval(scores[a]-scores[b],idx) for a,b in
                       [("multi","random"),("single","random"),("multi","single")]})
    seconds = sum(read(root/k/"receipt.json")["seconds"] for k in held)
    atomic(root/"results.json",dict(results=results,held=held,seconds=seconds,
           tokens=plan["tokens"],tps=plan["tokens"]/seconds,calibration=False))


if __name__=="__main__":
    out,root = map(Path,sys.argv[1:3])
    plan = design(out,root)
    if len(sys.argv)==3:
        collect(out,root,plan)
        analyze(root,plan)
