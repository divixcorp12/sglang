"""Report family influence and bootstrap comparisons without selecting on development."""
import itertools
import sys
from collections import Counter
from pathlib import Path

from razor_budget import AUDIT, IDS
from razor_control_report import summarize
from razor_stream import read, require, atomic, digest


def main(root):
    plan = read(root/"freeze.json")
    checks = read(root/"checks.json")
    layers = {l:read(root/f"direct-{l}.json") for l in AUDIT}
    records = [r for layer in layers.values() for r in layer["records"]]
    require(len(records)==73*len(AUDIT) and all(r["noise"]==0 for r in records),"replay")
    result = dict(freeze=digest(root/"freeze.json"),resume=False,export=False,domains={},stability={})
    for arm in ("count","bytes"):
        result["stability"][arm] = {}
        for l,masks in plan["masks"].items():
            pairs = {}
            for i,j in itertools.combinations("ABC",2):
                x,y = set(masks[arm+i]),set(masks[arm+j])
                pairs[i+j] = dict(jaccard=len(x&y)/len(x|y),changed=len(x^y))
            result["stability"][arm][l] = pairs
    for d in sorted({r["domain"] for r in records}):
        local = [r for r in layers[18]["records"] if r["domain"]==d]
        pooled = [r for r in records if r["domain"]==d]
        energy = sum(r["energy"] for r in local)
        def loss(k):
            return sum(r["loss"][k] for r in local)/energy
        info = dict(seven=loss("seven"),experts={},adaptive={})
        for i in map(str,IDS):
            c = Counter()
            for r in layers[18]["replacements"]:
                if r["domain"]==d:
                    c.update(r["counts"][i])
            hits = sum(r["affected"][i] for r in local)
            item = dict(single=loss(i),joint=loss("joint"+i),hits=hits,
                        replacements=c.most_common(10),added=sum(c.values()),
                        interaction=loss("joint"+i)-loss("seven")-loss(i),
                        contrast=summarize(local,"joint"+i,"stage"))
            info["experts"][i] = item
        for ref in ("stage","prefix","parent"):
            info["adaptive"][ref] = summarize(pooled,"countpool",ref)
        result["domains"][d] = info
        print(d,[(k,round(v["relative"]*100,2),round(v["upper95"]*100,2)) for k,v in info["adaptive"].items()])
    for l in AUDIT:
        row = checks[str(l)]
        print(l,row["countpool-stage"]["status"],row["countpool-stage"]["domains"]["code"]["status"],
              row["countpool-stage"]["domains"]["repo"]["status"])
    for i in IDS:
        print(i,{d:r["status"] for d,r in checks["18"][f"joint{i}-stage"]["domains"].items()})
    atomic(root/"report.json",result)


if __name__=="__main__":
    main(Path(sys.argv[1]))
