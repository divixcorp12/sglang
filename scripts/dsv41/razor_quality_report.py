"""Simultaneous one-sided family-bootstrap bands for the finite protected grid."""
import sys
from pathlib import Path

import numpy as np

from razor_confidence import DOMAINS
from razor_quality import AUDIT, guard, REFS, LIMITS
from razor_stream import atomic, digest, read, require


def select(layer,spec,passed):
    # Separable per-layer constraints. No global row target or compensation.
    choices = [k for k in passed if passed[k]]
    key = max(["0"]+choices,key=lambda k:len(spec["masks"][k]))
    ids = guard(layer,spec["masks"][key])
    return dict(key=key,ids=ids,rows=len(ids),size=len(ids)*spec["stride"])

def screen(plan,details,limit,strict):
    selected = {}
    for l,table in details.items():
        passed = {}
        for key,row in table.items():
            bounds = [item["limits"][str(limit)] for domain in row["domains"].values()
                      for item in domain["controls"].values()]
            passed[key] = bool(bounds) and all(b["valid"] and b["upper" if strict else "point"]<=0 for b in bounds)
            if strict:
                passed[key] &= row["stable"] and not row["weak"]
        selected[l] = select(l,plan["layers"][str(l)],passed)
    return dict(layers=selected,size=sum(s["size"] for s in selected.values()))



def contrasts(loss,ref,energy,noise,draws,limit):
    denom = draws@energy
    require(energy.min()>0 and np.isfinite(loss).all(),"invalid energy or loss")
    valid = bool(np.all(ref>=0) and np.all(draws@(ref-noise)>0))
    diff = loss-limit*ref
    point = diff.sum()/energy.sum()
    errors = draws@diff/denom-point
    scale = float(errors.std())
    return valid,float(point),scale,errors/scale if scale else np.zeros(len(errors))


def main(out,root):
    plan = read(root/"plan.json")
    require(tuple(plan["refs"])==REFS and tuple(plan["limits"])==LIMITS,"design")
    rng = np.random.default_rng(plan["seed"])
    maxima = np.zeros(plan["draws"])
    samples,details = {},{}
    total = 0
    for l in AUDIT:
        spec = plan["layers"][str(l)]
        total += 384*spec["stride"]
        saved = out/"budget1"/f"direct-{l}.json"
        require(digest(saved)==spec["reference"],"reference")
        old = read(saved)["records"]
        trial = read(root/f"direct-{l}.json")
        require(trial["pin"]==digest(root/"plan.json") and trial["masks"]==spec["masks"],"replay")
        records = trial["records"]
        require(len(records)==len({r["family"] for r in records})==73,"families")
        require(all(all(x[k]==y[k] for k in ("domain","family","tokens","energy","noise"))
                    and x["noise"]==x["loss"]["0"]==0 for x,y in zip(records,old,strict=True)),"pairing")
        details[l] = {}
        for key,ids in spec["masks"].items():
            guard(l,ids)
            pairs = spec["pairs"].get(key,{})
            stable = len(pairs)==3 and all(p["rho"] is not None and p["rho"]>=plan["rho"] and
                      p["jaccard"]>=plan["jaccard"] for p in pairs.values())
            details[l][key] = dict(stable=stable,weak=sorted(set(spec["weak"])&set(ids)),domains={})
        for d in DOMAINS:
            idx = [i for i,r in enumerate(records) if r["domain"]==d]
            n = len(idx)
            families = tuple(records[i]["family"] for i in idx)
            if d not in samples:
                samples[d] = families,rng.multinomial(n,np.full(n,1/n),size=len(maxima))
            order,draws = samples[d]
            require(order==families,"family drift")
            energy = np.array([records[i]["energy"] for i in idx])
            noise = np.array([records[i]["noise"] for i in idx])
            for key in details[l]:
                loss = np.array([records[i]["loss"][key] for i in idx])
                domain = dict(absolute=float(loss.sum()/energy.sum()),controls={})
                details[l][key]["domains"][d] = domain
                for ref in REFS:
                    baseline = np.array([old[i]["loss"][ref] for i in idx])
                    active = sum(bool(old[i]["affected"][ref] or records[i]["affected"][key]) for i in idx)
                    item = dict(active=active,absolute=float(baseline.sum()/energy.sum()),limits={})
                    domain["controls"][ref] = item
                    for limit in LIMITS:
                        valid,point,se,z = contrasts(loss,baseline,energy,noise,draws,limit)
                        maxima = np.maximum(maxima,z)
                        item["limits"][str(limit)] = dict(valid=valid and active>=plan["minimum"],point=point,se=se)
    critical = float(np.quantile(maxima,1-plan["alpha"]))
    frontier = {}
    for limit in LIMITS:
        selected = {}
        for l,table in details.items():
            passed = {}
            for key,row in table.items():
                accepted = True
                for d,domain in row["domains"].items():
                    for ref,item in domain["controls"].items():
                        b = item["limits"][str(limit)]
                        b["upper"] = b["point"]+critical*b["se"]
                        accepted &= b["valid"] and b["upper"]<=0
                passed[key] = accepted
            selected[l] = select(l,plan["layers"][str(l)],passed)
        size = sum(x["size"] for x in selected.values())
        frontier[str(limit)] = dict(layers=selected,size=size,fraction=size/total,
            observed=screen(plan,details,limit,False),supported_stable=screen(plan,details,limit,True))
        print(limit,[x["key"] for x in selected.values()],size,size/total)
    # This control has no end-to-end quality receipt. Fail closed even if local gates clear.
    result = dict(frontier=frontier,details=details,critical=critical,denominator=total,
                  strict_bytes=0,export=False,resume=False,plan=digest(root/"plan.json"))
    atomic(root/"screened-frontier.json",result)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
