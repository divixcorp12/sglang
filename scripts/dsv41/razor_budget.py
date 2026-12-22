"""Exploratory fit-only allocations, followed by frozen EXL3 development replay."""
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from razor_confidence import choose, DOMAINS
from razor_control import parent, validate_sequence
from razor_control_capture import AUDIT, inputs
from razor_damage import paired, replay
from razor_direct import MODEL, arm_env, load_layer, rank
from razor_inventory import ROOTS
from razor_stream import atomic, digest, read, require, revision

IDS = (215,372,373)
CORE = [281,105,172,81,374,254,58]


def allocate(costs, fixed=False):
    """Minimum summed upper risk over prefix lengths 6..10 at exactly 64 rows."""
    states = {0:(0.,[])}
    for l,values in costs.items():
        new = {}
        for n,(v,seq) in states.items():
            for k in ([8] if fixed and l==18 else range(6,11)):
                item = v+values[k],seq+[k]
                if n+k not in new or item<new[n+k]:
                    new[n+k] = item
        states = new
    return dict(zip(costs,states[8*len(costs)][1]))


def risk(rows,stats,sets,mix,seed):
    # Stratified family draws shared by all alternatives. Single marginal proxy only.
    rng = np.random.default_rng(seed)
    samples = []
    for d in DOMAINS:
        groups = {}
        for r in rows:
            if r["domain"]!=d:
                continue
            x = stats[r["id"]]
            groups.setdefault(r["family"],np.zeros(1+len(sets)))[:] += [
                x["energy"],*[float(x["a"][ids].sum()) for ids in sets]]
        n = len(groups)
        draws = rng.multinomial(n,np.full(n,1/n),size=1000)@np.array(list(groups.values()))
        samples.append(draws[:,1:]/draws[:,:1])
    stack = np.stack(samples)
    return np.average(stack,axis=0,weights=[mix[d] for d in DOMAINS])+.25*stack.max(0)


def substitution(draws):
    # Keep the incumbent 372 unless paired upper excess is strictly negative.
    upper = np.quantile(draws-draws[:,1:2],.95,axis=0)
    return IDS[int(np.argmin(upper))] if min(upper)<0 else 372,upper.tolist()


def freeze(out,root):
    repair = out/"repaircontrol1"
    old,first,paths,mix = parent(out)
    rows = old+first+read(repair/"selection.json")["rows"]
    require(len({r["id"] for r in rows})==215,"fit overlap")
    costs,orders,subs = {},{},{}
    strides = {}
    inventory = read(out.parent/"inventory.json")
    for layer in AUDIT:
        side = ROOTS[0]/f"layer-{layer:03}.rows.digests.json"
        require(digest(side)==inventory["sidecars"][layer],"row metadata")
        strides[layer] = read(side)["layout"]["row_stride"]
        stats = {}
        for p in paths:
            stats.update(torch.load(p/f"{layer}.pt",weights_only=True,map_location="cpu"))
        path = repair/f"stats-{layer}.pt"
        require(digest(path)==read(path.with_suffix(".json"))["sha"],"repair stats")
        stats.update(torch.load(path,weights_only=True,map_location="cpu")["stage"])
        for fold in ("pool","A","B","C"):
            subset = rows if fold=="pool" else [r for r in rows if r["split"]==fold]
            order = choose(subset,stats,mix,(4200 if fold=="pool" else 3200)+layer)["order"]
            require(len(order)>=10,"abstain for support")
            orders.setdefault(fold,{})[layer] = order
            sets = [order[:k] for k in range(6,11)]
            draws = risk(subset,stats,sets,mix,800+layer)
            costs.setdefault(fold,{})[layer] = dict(zip(range(6,11),np.quantile(draws,.95,axis=0)))
            if layer==18:
                choices = risk(subset,stats,[[i] for i in IDS],mix,818)
                pick,upper = substitution(choices)
                subs[fold] = dict(pick=pick,upper=upper,risk=np.quantile(choices,.95,axis=0).tolist())
    masks = {}
    for l in AUDIT:
        frozen = read(repair/f"masks-{l}.json")
        m = {a:frozen[a]["sets"]["8"]["mask"] for a in ("stage","prefix","position","parent","original")}
        require(m["stage"]==orders["pool"][l][:8],"fit mismatch")
        m["sub"] = m["stage"]
        if l==18:
            require(set(m["stage"])==set(CORE+[372]),"unexpected boundary")
            m["seven"] = CORE
            m["sub"] = CORE+[subs["pool"]["pick"]]
            for i in IDS:
                m[str(i)] = [i]
                m["joint"+str(i)] = CORE+[i]
        masks[l] = m
    for fold in orders:
        for arm in ("count","bytes"):
            sizes = allocate(costs[fold],arm=="bytes")
            for l,k in sizes.items():
                masks[l][arm+fold] = orders[fold][l][:k]
    totals = {k:sum(strides[l]*len(masks[l][k]) for l in AUDIT) for k in masks[1]}
    require(totals["bytespool"]==totals["stage"],"byte budget")
    atomic(root/"freeze.json",dict(masks=masks,strides=strides,bytes=totals,subs=subs,revision=revision(),
           costs=costs,export=False,resume=False))


@torch.inference_mode()
def replacements(dev,cache):
    index = read(MODEL/"model.safetensors.index.json")["weight_map"]
    _,_,gate = load_layer(MODEL,18,index)
    records = []
    for r,_ in dev:
        folder = cache/r["id"]
        counts = {str(i):Counter() for i in IDS}
        for path in sorted(folder.glob("layer-18-*.pt")):
            data = torch.load(path,map_location="cuda",weights_only=True)
            x,ids = data["x"],data["ids"].long()
            logits = x.float()@gate[0].T
            for i in IDS:
                hit = (ids==i).any(1)
                keep = torch.ones(384,device=x.device,dtype=torch.bool)
                keep[i] = False
                alt,_ = rank(logits,gate[1],gate[2],torch.zeros_like(hit),keep,width=6)
                added = alt[hit][~(alt[hit,:,None]==ids[hit,None,:]).any(2)]
                counts[str(i)].update(added.tolist())
        records.append(dict(domain=r["domain"],family=r["family"],counts=counts))
    return records


def main(out,root):
    os.environ.update(arm_env.base_env())
    root.mkdir(exist_ok=True)
    prior = out/"control1"
    _,dev = inputs(out,prior)
    cache = prior/"dev"
    validate_sequence(cache,dev,AUDIT)
    if not (root/"freeze.json").exists():
        freeze(out,root)
    plan = read(root/"freeze.json")
    require(plan["revision"]==revision(),"revision")
    checks = {}
    for l in (18,*[j for j in AUDIT if j!=18]):
        mask = plan["masks"][str(l)]
        path = root/f"direct-{l}.json"
        if not path.exists():
            use = {k:v for k,v in mask.items() if not k.endswith(("A","B","C"))}
            result = replay(l,dev,cache,use)
            if l==18:
                result["replacements"] = replacements(dev,cache)
            atomic(path,result)
        records = read(path)["records"]
        old = read(out/"repaircontrol1"/f"direct-{l}.json")["records"]
        require(all(r["family"]==s["family"] and r["loss"]["stage"]==s["loss"]["stage8"]
                    for r,s in zip(records,old,strict=True)),"control drift")
        arms = ["countpool","bytespool","sub"]
        if l==18:
            arms += ["seven","joint215","joint372","joint373"]
        checks[l] = {a+"-"+b:paired(records,a,b) for a in arms for b in ("stage","parent","prefix","position")}
        print("verified",l,flush=True)
    atomic(root/"checks.json",checks)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
