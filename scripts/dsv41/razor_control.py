"""Run a paired span experiment without touching the incremental fit."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from razor_confidence import choose, dataset, stability
from razor_control_capture import AUDIT, inputs
from razor_damage import paired, replay
from razor_gram import batch, coefficients, load_layer
from razor_stages import ARMS, indices
from razor_stream import MODEL, arm_env, atomic, completed, digest, read, require, revision, windows


@torch.inference_mode()
def score(root, rows, layer):
    index = read(MODEL/"model.safetensors.index.json")["weight_map"]
    packed = load_layer(MODEL,layer,index)
    result = {arm:{} for arm in ARMS}
    for row in rows:
        folder = root/"fit"/row["id"]
        sums = {}
        used = dict.fromkeys(ARMS,0)
        energy = dict.fromkeys(ARMS,0.)
        offset = 0
        files = read(folder/"sha.json")
        for name in sorted(p for p in files if p.startswith(f"layer-{layer:02}-")):
            require(digest(folder/name)==files[name],"batch checksum")
            data = torch.load(folder/name,map_location="cuda",weights_only=True)
            n = len(data["x"])
            ids,loss = batch(data,packed,direct=layer==39,per_token=True)
            for arm in ARMS:
                mask = torch.as_tensor(indices(row["arms"][arm],offset,n),device=ids.device)
                count = int(mask.sum())
                if not count:
                    continue
                used[arm] += count
                energy[arm] += float(data["y"][mask].float().square().sum(dtype=torch.double))
                values = coefficients(ids[mask],loss[mask])
                if arm not in sums:
                    sums[arm] = list(values)
                else:
                    for dest,v in zip(sums[arm],values,strict=True):
                        dest.add_(v)
            offset += n
        require(offset==row["tokens"],"partial causal history")
        for arm in ARMS:
            k = used[arm]
            _,a,b,hits,pairs = sums[arm]
            require(k==row["scored"] and hits.sum()==6*k and pairs.sum()==42*k and energy[arm]>0,"count")
            edge = torch.triu(pairs,diagonal=1).nonzero().T
            result[arm][row["id"]] = dict(n=k,energy=energy[arm],a=a.cpu(),counts=hits.cpu(),
                    edges=edge.int().cpu(),b=b[tuple(edge)].cpu(),support=pairs[tuple(edge)].cpu())
    return result

def validate_sequence(folder, rows, layers):
    first = 0
    for row, _ in rows:
        files = read(folder/row["id"]/"sha.json")
        end = first + (row["tokens"] + 4095)//4096
        expected = {f"layer-{layer:02}-{i:06}.pt" for layer in layers for i in range(first,end)}
        require(set(files)==expected,"noncontiguous or mismatched batches")
        first = end
    return first



def parent(out):
    rows,paths,cfg,meta = dataset(out.parent/"fit2m","corpus2")
    pin = out/"fit/run.json"
    for key in ("inventory","codebook","mask","scale","target","fallback"):
        require(read(pin)[key]==cfg[key],key)
    new = list(map(json.loads,(out/"data2/manifest.jsonl").read_text().splitlines()))
    first = next(windows(new,read(pin)["window"]))
    folder = out/"fit/window-000"
    require(completed(folder,first,digest(pin)) and sum(r["scored"] for r in first)==122587,"first window")
    return [r for r in rows if r["split"] in "ABC"],first,paths+[folder/read(folder/"complete.json")["attempt"]],meta["mix"]


def fit(rows, stats, mix, layer):
    folds = {s:choose([r for r in rows if r["split"]==s],stats,mix,3200+layer) for s in "ABC"}
    pooled = choose(rows,stats,mix,4200+layer)
    sets = {}
    for k in (2,8):
        mask = pooled["order"][:k]
        counts = {}
        for expert in mask:
            totals = {}
            for row in rows:
                value = float(stats[row["id"]]["a"][expert])
                totals[row["family"]] = totals.get(row["family"],0.)+value
            counts[expert] = sum(totals.values())**2/max(1e-30,sum(v*v for v in totals.values()))
        sets[str(k)] = dict(mask=mask,abstain=k-len(mask),weak=sorted(set(mask)&set(pooled["weak"])),
                effective=counts,folds={s:f["order"][:k] for s,f in folds.items()},pairs=stability(folds,k))
    return dict(sets=sets,supported=pooled["supported"],protected=pooled["protected"])


def analyze(out,root,rows):
    old,first,paths,mix = parent(out)
    require(len({r["id"] for r in old+first+rows})==len(old+first+rows),"double count")
    base = read(out/"base.json")
    reports = []
    for layer in range(40):
        path = root/f"masks-{layer}.json"
        if not path.exists():
            stats = {}
            for p in paths:
                stats.update(torch.load(p/f"{layer}.pt",map_location="cpu",weights_only=True))
            arms = torch.load(root/f"stats-{layer}.pt",weights_only=True,map_location="cpu")
            result = dict(parent=fit(old+first,stats,mix,layer))
            for arm in ARMS:
                result[arm] = fit(old+first+rows,{**stats,**arms[arm]},mix,layer)
            result["original"] = dict(sets={k:dict(mask=v["base"]) for k,v in base["layers"][layer]["masks"].items()})
            atomic(path,result)
        reports.append(read(path))
        print("masks",layer,flush=True)
    return reports


def audit(root,reports,dev,cache=None):
    checks = {}
    for layer in AUDIT:
        masks = {name+k:v["mask"] for name,report in reports[layer].items() for k,v in report["sets"].items()}
        require(all(len(v)==int(k[-1]) for k,v in masks.items()),"abstention")
        path = root/f"direct-{layer}.json"
        if not path.exists():
            atomic(path,replay(layer,dev,cache or root/"dev",masks))
        result = read(path)
        require(result["masks"]==masks,"mask drift")
        comparisons = {}
        for k in ("2","8"):
            for ref in ("prefix","position","parent","original"):
                a,b = "stage"+k,ref+k
                test = paired(result["records"],a,b)
                test["identical"] = set(masks[a])==set(masks[b])
                test["swaps"] = len(set(masks[a])-set(masks[b]))
                comparisons[b] = test
        checks[layer] = comparisons
        print("direct",layer,result["gram"]["delta"],flush=True)
    atomic(root/"checks.json",dict(export=False,checks=checks))


def main(out,root):
    os.environ.update(arm_env.base_env())
    selected,dev = inputs(out,root)
    rows = [r for r,_ in selected]
    cap = read(root/"capture.json")
    require(cap["selection"]==digest(root/"selection.json") and cap["dev"]==[r["token_sha"] for r,_ in dev],"capture drift")
    cfg = dict(rev=revision(),capture=digest(root/"capture.json"),base=digest(out/"base.json"))
    validate_sequence(root/"fit",selected,range(40))
    validate_sequence(root/"dev",dev,AUDIT)
    pin = root/"analysis-v2.json"
    if not pin.exists():
        atomic(pin,cfg)
    require(read(pin)==cfg,"stale analysis")
    for layer in range(40):
        path = root/f"stats-{layer}.pt"
        marker = root/f"stats-{layer}.json"
        if not marker.exists():
            stats = score(root,rows,layer)
            tmp = path.with_suffix(".part")
            torch.save(stats,tmp)
            tmp.replace(path)
            atomic(marker,dict(sha=digest(path)))
        require(read(marker)["sha"]==digest(path),"statistics drift")
        print("scored",layer,flush=True)
    audit(root,analyze(out,root,rows),dev)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
