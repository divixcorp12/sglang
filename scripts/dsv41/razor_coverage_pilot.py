"""Independent matched screening pilot. No fit updates, no task labels."""
import itertools
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from razor_size import AUDIT, load, data
from razor_stream import atomic, capture, digest, read, require, revision, server, MODEL


def weakness(out,domains):
    rows,paths,mix = load(out)
    obs = read(out/"quality1/screened-frontier.json")["frontier"]["1.01"]["observed"]["layers"]
    result = {d:{} for d in domains}
    for l in AUDIT:
        stats = data(out,paths,l)
        target = sorted(obs[str(l)]["ids"])
        for d in domains:
            families,tokens = Counter(),Counter()
            for f in {r["family"] for r in rows if r["domain"]==d}:
                hits = Counter()
                for r in rows:
                    if r["family"]!=f or r["domain"]!=d:
                        continue
                    x = stats[r["id"]]
                    for i in target:
                        hits[str(i)] += int(x["counts"][i])
                    u,v = x["edges"].numpy()
                    ok = np.isin(u,target)&np.isin(v,target)
                    for i,j,n in zip(u[ok],v[ok],x["support"].numpy()[ok]):
                        hits[f"{i}-{j}"] += int(n)
                tokens.update(hits)
                families.update(k for k,v in hits.items() if v)
            keys = list(map(str,target))+[f"{i}-{j}" for i,j in itertools.combinations(target,2)]
            result[d][str(l)] = {k:[families[k],tokens[k]] for k in keys if families[k]<30 or tokens[k]<100}
    return result


def inspect(ids,weak):
    require(ids.shape==(1024,6) and ids.min()>=0 and ids.max()<384,"routes")
    hits = {}
    for k in weak:
        active = np.ones(len(ids),bool)
        for i in k.split("-"):
            active &= (ids==int(i)).any(1)
        if active.any():
            hits[k] = int(active.sum())
    return hits


def metric(hits,weak):
    single = pair = rare = 0
    score = 0.
    for l,values in hits.items():
        for k in values:
            prior,_ = weak[l][k]
            if "-" in k:
                pair += 1
                rare += int(prior==0)
            else:
                single += 1
            score += (2 if "-" in k else 1)/np.sqrt(1+prior)
    return dict(single=single,pair=pair,unseen=rare,score=float(score))


def choose_block(block,screen):
    require(len(block)==len(set(block))==3,"block")
    return block[0],max(block[1:],key=lambda k:screen[k]["score"])


def main(out,root):
    bank = out/"bank2"
    meta = read(bank/"bank.json")
    require(meta["manifest"]==digest(bank/"manifest.jsonl"),"bank")
    records = {r["id"]:r for r in map(json.loads,(bank/"manifest.jsonl").read_text().splitlines())}
    blocks = meta["blocks"]
    rows = [dict(records[k],split="pilot") for b in blocks for k in b]
    require(len(rows)==len({r["family"] for r in rows}) and 0<len(rows)<=42,"sample")
    require(sum(r["tokens"] for r in rows)<=500000,"cap")
    for b in blocks:
        require(len({(records[k]["domain"],records[k]["source"]) for k in b})==1,"stratum")
    for name,sha in read(out.parent/"inventory.json")["hashes"].items():
        require(digest(MODEL/name)==sha,"teacher")
    root.mkdir(exist_ok=True)
    pin = root/"design.json"
    if not pin.exists():
        atomic(pin,dict(bank=digest(bank/"bank.json"),rev=revision(),blocks=blocks,
                windows=[[-2048,-1024],[-1024,None]],target=weakness(out,{r["domain"] for r in rows})))
    cfg = read(pin)
    require(cfg["rev"]==revision() and cfg["bank"]==digest(bank/"bank.json"),"drift")
    todo = [r for r in rows if not (root/(r["id"]+".json")).exists()]
    if todo:
        log = Path(tempfile.mkdtemp(dir=root))
        with tempfile.TemporaryDirectory(dir=root) as work, server(log,Path(work)) as proc:
            for r in todo:
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    capture(proc,Path(work),bank,[r],Path(tmp))
                    results = [{},{}]
                    weak = cfg["target"][r["domain"]]
                    for l in AUDIT:
                        files = sorted((Path(tmp)/r["id"]).glob(f"layer-{l:02}-*.pt"))
                        ids = np.concatenate([torch.load(p,weights_only=True,map_location="cpu")["ids"].numpy() for p in files])
                        require(len(ids)==r["tokens"],"length")
                        for h,segment in zip(results,[ids[-2048:-1024],ids[-1024:]]):
                            h[str(l)] = inspect(segment,weak[str(l)])
                    atomic(root/(r["id"]+".json"),results)
    screen = {r["id"]:metric(read(root/(r["id"]+".json"))[0],cfg["target"][r["domain"]]) for r in rows}
    picks = [choose_block(b,screen) for b in blocks]
    atomic(root/"picks.json",dict(screen=screen,picks=picks))
    held = {r["id"]:metric(read(root/(r["id"]+".json"))[1],cfg["target"][r["domain"]]) for r in rows}
    atomic(root/"coverage.json",dict(held=held,blocks=[dict(domain=records[x]["domain"],control=held[x],target=held[y])
           for x,y in picks],resume=False))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
