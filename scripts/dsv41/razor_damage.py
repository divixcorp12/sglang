"""Development-only direct weighted EXL3 replay. Never export or modify weights."""
import itertools
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from razor_confidence import dataset, union, DOMAINS
from razor_direct import MODEL, arm_env, load_layer, normalize, rank, routed
from razor_gram import batch, compare
from razor_stream import atomic, capture, digest, read, require, revision, server

LAYERS = (30, 32, 39, 9, 11, 18)


def paired(records, a, b):
    """One-sided family bootstrap of normalized excess over 101% of control."""
    result = {}
    for domain in DOMAINS:
        groups = {}
        for r in records:
            if r["domain"] == domain:
                groups.setdefault(r["family"], np.zeros(5))[:] += [
                    r["energy"], r["noise"], r["loss"][a], r["loss"][b], r["affected"][a]+r["affected"][b]]
        n = len(groups)
        if not n:
            result[domain] = dict(status="inconclusive", families=0)
            continue
        values = np.array(list(groups.values()))
        e, noise, x, y, hits = values.sum(0)
        require(e > 0 and np.isfinite(values).all(), "invalid replay")
        draws = np.random.default_rng(1214).multinomial(n, np.full(n, 1/n), size=1000)
        energy, floor, left, right, _ = (draws @ values).T
        lower, upper = np.quantile((left - 1.01*right)/energy, [.05, .95])
        active = int((values[:,4] > 0).sum())
        status = "inconclusive"
        if active >= 10 and (right > floor).all() and y > noise:
            status = "pass" if upper <= 0 else ("fail" if lower > 0 else "inconclusive")
        result[domain] = dict(status=status, families=n, active=active, noise=noise/e,
                              candidate=x/e, control=y/e, lower=lower, upper=upper)
    states = {v["status"] for v in result.values()}
    return dict(domains=result, status="fail" if "fail" in states else
                ("pass" if states == {"pass"} else "inconclusive"))


def caching(rows, root, layers=LAYERS):
    todo = [(r,c) for r,c in rows if not (root/r["id"]).exists()]
    if not todo:
        return
    log = Path(tempfile.mkdtemp(dir=root))
    with tempfile.TemporaryDirectory(dir=root) as scratch, server(log,Path(scratch)) as proc:
        for r,c in todo:
            require(shutil.disk_usage(root).free > 2*r["tokens"]*830000, "disk")
            with tempfile.TemporaryDirectory(dir=root) as temp:
                capture(proc,Path(scratch),c,[r],Path(temp))
                keep = Path(temp)/"keep"
                keep.mkdir()
                for l in layers:
                    for p in (Path(temp)/r["id"]).glob(f"layer-{l:02}-*.pt"):
                        p.rename(keep/p.name)
                atomic(keep/"sha.json",{p.name:digest(p) for p in keep.iterdir()})
                keep.rename(root/r["id"])


def evaluate(data, packed, masks, rec):
    w13,w2,gate = packed
    x,ids,w = data["x"],data["ids"],data["weights"]
    teacher = data["y"].float()
    y = routed(x,ids,w,w13,w2)
    repeat = routed(x,ids,w,w13,w2)
    require(torch.equal(y,teacher) and torch.equal(y,repeat), "all-keep drift")
    rec["noise"] += float((repeat-y).square().sum(dtype=torch.double))
    rec["energy"] += float(y.square().sum(dtype=torch.double))
    rec["tokens"] += len(x)
    logits = x.float() @ gate[0].T
    cache = {}
    for name,removed in masks.items():
        key = tuple(sorted(removed))
        if key not in cache:
            keep = torch.ones(384,dtype=torch.bool,device=x.device)
            keep[removed] = False
            changed = (~keep[ids.long()]).any(1)
            count = int(changed.sum())
            loss = 0.
            if count:
                alt,scores = rank(logits,gate[1],gate[2],torch.zeros_like(changed),keep,width=6)
                alt = torch.where(changed[:,None],alt,ids.long())
                weights = torch.where(changed[:,None],normalize(scores)/1.5,w)
                require(keep[alt].all(),"removed route")
                variant = routed(x,alt,weights,w13,w2)
                loss = float((variant-y).square().sum(dtype=torch.double))
            cache[key] = loss,count
        rec["loss"][name] += cache[key][0]
        rec["affected"][name] += cache[key][1]


@torch.inference_mode()
def replay(layer, rows, root, masks):
    index = read(MODEL/"model.safetensors.index.json")["weight_map"]
    packed = load_layer(MODEL,layer,index)
    records, parts = [], []
    for r,_ in rows:
        folder = root/r["id"]
        rec = dict(domain=r["domain"],family=r["family"],tokens=0,energy=0.,noise=0.,
                   loss=dict.fromkeys(masks,0.),affected=dict.fromkeys(masks,0))
        for name,sha in read(folder/"sha.json").items():
            if not name.startswith(f"layer-{layer:02}-"):
                continue
            require(digest(folder/name)==sha,"cache drift")
            data = torch.load(folder/name,map_location="cuda",weights_only=True)
            if len(parts)<4 and len(data["x"])==4096:
                parts.append(batch(data,packed,direct=True))
            evaluate(data,packed,masks,rec)
        require(rec["tokens"]==r["tokens"],"missing tokens")
        records.append(rec)
    require(len(parts)==4,"short Gram audit")
    return dict(records=records,gram=compare(parts),masks=masks)


def comparisons(masks, records):
    checks = {}
    for step in ("2","8"):
        for suffix in ("base","target"):
            checks[step+suffix] = paired(records,"new"+step+suffix,"old"+step+suffix)
        for epoch in ("old","new"):
            prefix = epoch+step
            for a,b in [("swap1","base"),("swap2","base"),*itertools.permutations("ABC",2)]:
                left,right = prefix+a,prefix+b
                checks[left+"-"+right] = (dict(status="identical") if set(masks[left])==set(masks[right])
                                             else paired(records,left,right))
    return checks


def main(parent, extension):
    old,new = dataset(parent,"corpus2"),dataset(extension,"data2")
    union(old,new)
    rows = [(r,c) for ds,c in [(old,parent/"corpus2"),(new,extension/"data2")]
            for r in ds[0] if r["split"]=="dev"]
    root = extension/"dev"
    root.mkdir(exist_ok=True)
    files = [extension/"base.json",extension/"merged.json"]
    cfg = dict(revision=revision(),masks=list(map(digest,files)),sources=[old[2],new[2]],layers=list(LAYERS))
    if not (root/"run.json").exists():
        atomic(root/"run.json",cfg)
    require(read(root/"run.json")==cfg,"stale replay")
    caching(rows,root)
    os.environ.update(arm_env.base_env())
    reports = {}
    for layer in LAYERS:
        masks = {epoch+k+s:v for epoch,f in zip(("old","new"),files)
                 for k,m in read(f)["layers"][layer]["masks"].items() for s,v in m.items()}
        path = root/f"direct-{layer}.json"
        if not path.exists():
            atomic(path,replay(layer,rows,root,masks))
        result = read(path)
        require(result["masks"]==masks,"mask drift")
        reports[layer] = comparisons(masks,result["records"])
        print(layer,result["gram"],reports[layer]["2base"]["status"],flush=True)
    atomic(root/"checks.json",dict(export=False,checks=reports))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
