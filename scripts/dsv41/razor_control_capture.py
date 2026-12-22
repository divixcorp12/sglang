"""Capture each fit history once and cache the eight development layers separately."""
import json
import sys
from pathlib import Path

from razor_damage import caching
from razor_stream import MODEL, atomic, digest, read, require, revision

AUDIT = (1,9,11,17,18,30,32,39)


def inputs(out,root):
    plan = read(root/"selection.json")
    old,new = out.parent/"fit2m/corpus2",out/"data2"
    require(plan["source"]==digest(new/"manifest.jsonl") and
            plan["parent"]==digest(out/"fit/window-000/complete.json"),"pin")
    fit = [(r,new) for r in plan["rows"]]
    dev = []
    splits = {}
    for corpus in (old,new):
        require(read(corpus/"coverage.json")["manifest"]==digest(corpus/"manifest.jsonl"),"manifest")
        for row in map(json.loads,(corpus/"manifest.jsonl").read_text().splitlines()):
            require(splits.setdefault(row["family"],row["split"])==row["split"],"leak")
            if row["split"]=="dev":
                dev.append((row,corpus))
    require(all(splits[r["family"]] in "ABC" for r,_ in fit),"not fit")
    require(len(dev)==73 and len(fit)==18,"sample count")
    return fit,dev


def main(out,root):
    fit,dev = inputs(out,root)
    inventory = out.parent/"inventory.json"
    require(read(out/"fit/run.json")["inventory"]==digest(inventory),"inventory")
    for name,sha in read(inventory)["hashes"].items():
        require(digest(MODEL/name)==sha,"teacher")
    cfg = dict(rev=revision(),selection=digest(root/"selection.json"),layers=list(AUDIT),
               teacher=digest(inventory),dev=[r["token_sha"] for r,_ in dev])
    pin = root/"capture.json"
    if not pin.exists():
        atomic(pin,cfg)
    require(read(pin)==cfg,"stale capture")
    for name,rows,layers in [("fit",fit,range(40)),("dev",dev,AUDIT)]:
        folder = root/name
        folder.mkdir(exist_ok=True)
        caching(rows,folder,layers)
        for r,_ in rows:
            files = read(folder/r["id"]/"sha.json")
            require(all(any(p.startswith(f"layer-{i:02}-") for p in files) for i in layers),"incomplete")
        print("verified",name,len(rows),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
