"""Summarize the paired control. Pooled diagnostics never override per-layer gates."""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from razor_control_capture import AUDIT
from razor_stream import atomic, digest, read, require


def summarize(records, candidate, control):
    groups = {}
    for r in records:
        groups.setdefault(r["family"],np.zeros(4))[:] += [
            r["energy"],r["noise"],r["loss"][candidate],r["loss"][control]]
    values = np.array(list(groups.values()))
    n = len(values)
    e,noise,x,y = values.sum(0)
    require(e>0 and noise==0 and y>0,"reference")
    samples = np.random.default_rng(1214).multinomial(n,np.full(n,1/n),size=1000) @ values
    left,right = samples[:,2:].T
    influence = {}
    for family,(ee,_,xx,yy) in groups.items():
        influence[family] = (x-y-xx+yy)/(e-ee) - (x-y)/e
    return dict(families=n,stage=x/e,baseline=y/e,absolute=(x-y)/e,relative=x/y-1,
                upper95=float(np.quantile(left/right-1,.95)) if min(right)>0 else None,
                leave_one_out_change=influence)


def main(root):
    checks = read(root/"checks.json")["checks"]
    layers = [read(root/f"masks-{l}.json") for l in range(40)]
    sample = read(root/"selection.json")["rows"]
    replay = [read(root/f"direct-{l}.json") for l in AUDIT]
    records = [r for layer in replay for r in layer["records"]]
    for l in range(40):
        require(digest(root/f"stats-{l}.pt")==read(root/f"stats-{l}.json")["sha"],"stats")
    require(all(len(r["records"])==73 for r in replay) and len({r["family"] for r in records})==73,"families")
    result = dict(fit=sum(r["scored"] for r in sample),dev=sum(r["tokens"] for r in replay[0]["records"]),
                  layers=AUDIT,gram=[r["gram"]["delta"] for r in replay],coverage={},stability={},damage={},
                  export=False,resume=False)
    for name in ("prefix","position","stage"):
        result["coverage"][name] = {k:sum(r["coverage"][name][k] for r in sample) for k in sample[0]["coverage"][name]}
    for k in ("2","8"):
        for arm in ("parent","prefix","position","stage"):
            sets = [l[arm]["sets"][k] for l in layers]
            pairs = [p for s in sets for p in s["pairs"].values()]
            result["stability"][arm+k] = dict(min_rho=min(p["rho"] for p in pairs),
                median_rho=median(p["rho"] for p in pairs),median_overlap=median(p["jaccard"] for p in pairs),
                swaps=sum(p["swaps"] for p in pairs),weak=sum(len(s["weak"]) for s in sets),
                effective=median(v for s in sets for v in s["effective"].values()),
                abstentions=sum(s["abstain"] for s in sets),
                stable=sum(all(p["rho"]>=.98 and p["jaccard"]>=.95 for p in s["pairs"].values()) for s in sets))
        for ref in ("prefix","position","parent","original"):
            key = ref+k
            verdicts = Counter("identical" if row[key]["identical"] else row[key]["status"] for row in checks.values())
            domains = {d:summarize([r for r in records if r["domain"]==d],"stage"+k,key)
                       for d in sorted({r["domain"] for r in records})}
            result["damage"][key] = dict(verdicts=verdicts,domains=domains)
            print(key,*(tuple(round(v[t],9) for t in ("stage","baseline","absolute","relative","upper95"))+
                  (max(map(abs,v["leave_one_out_change"].values())),) for v in [domains["code"],domains["repo"]]))
    atomic(root/"summary.json",result)


if __name__=="__main__":
    main(Path(sys.argv[1]))
