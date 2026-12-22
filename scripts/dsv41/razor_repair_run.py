"""Bounded fit windows and paired replay against the frozen control development cache."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from razor_control import ARMS, analyze, audit, score, validate_sequence
from razor_control_capture import AUDIT, inputs
from razor_control_report import main as report
from razor_stream import (MODEL, arm_env, atomic, capture, digest, read, require,
                          revision, server, windows)


def accumulate(temp,part,rows):
    os.environ.update(arm_env.base_env())
    hashes = []
    for layer in range(40):
        result = score(temp,rows,layer)
        path = part/f"{layer}.pt"
        torch.save(result,path)
        hashes.append(digest(path))
        print("scored",part.parent.name,layer,flush=True)
    atomic(part/"hashes.json",hashes)


def verify(folder,rows,pin):
    marker = folder/"complete.json"
    if not marker.exists():
        return None
    state = read(marker)
    require(state["pin"]==pin and state["ids"]==[r["id"] for r in rows],"window mismatch")
    part = folder/state["part"]
    require(len(state["hashes"])==40 and all(digest(part/f"{l}.pt")==v for l,v in enumerate(state["hashes"])),"stats")
    return part


def collect(root,groups,pin):
    todo = [(folder,rows) for folder,rows in groups if not verify(folder,rows,pin)]
    if not todo:
        return
    log = Path(tempfile.mkdtemp(dir=root,prefix="session-"))
    first = 0
    with tempfile.TemporaryDirectory(dir=root) as work, server(log,Path(work)) as proc:
        for folder,rows in todo:
            require(shutil.disk_usage(root).free>sum(r["tokens"] for r in rows)*1100000,"disk")
            folder.mkdir(exist_ok=True)
            part = Path(tempfile.mkdtemp(dir=folder,prefix="stats-"))
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                temp = Path(tmp)
                (temp/"fit").mkdir()
                paths = capture(proc,Path(work),root,rows,temp/"fit")
                for r in rows:
                    where = temp/"fit"/r["id"]
                    end = first+(r["tokens"]+4095)//4096
                    expected = {f"layer-{l:02}-{i:06}.pt" for l in range(40) for i in range(first,end)}
                    require(set(paths[r["id"]]["files"])==expected,"sequence")
                    first = end
                    hashes = {p.name:digest(p) for p in where.iterdir()}
                    atomic(where/"sha.json",hashes)
                    paths[r["id"]]["sha"] = hashes
                atomic(part/"captures.json",paths)
                subprocess.run([sys.executable,__file__,"score",tmp,str(part),str(root),
                                json.dumps([r["id"] for r in rows])],check=True,
                               env=dict(os.environ,PYTORCH_ALLOC_CONF="expandable_segments:True"))
                atomic(folder/"complete.json",dict(pin=pin,ids=[r["id"] for r in rows],
                       hashes=read(part/"hashes.json"),part=part.name))
                require(verify(folder,rows,pin)==part,"verify")
                print("committed",folder.name,flush=True)


def execute(out,root):
    os.environ.update(arm_env.base_env())
    plan = read(root/"selection.json")
    rows = plan["rows"]
    prior = out/"control1"
    _,dev = inputs(out,prior)
    validate_sequence(prior/"dev",dev,AUDIT)
    require(plan["dev"]==digest(prior/"capture.json") and
            plan["parent"]==digest(out/"fit/window-000/complete.json"),"parent")
    require(not {r["family"] for r in rows}&{r["family"] for r,_ in dev},"dev leak")
    inventory = out.parent/"inventory.json"
    require(digest(inventory)==read(prior/"capture.json")["teacher"],"teacher")
    for name,sha in read(inventory)["hashes"].items():
        require(digest(MODEL/name)==sha,"teacher drift")
    cfg = dict(rev=revision(),selection=digest(root/"selection.json"),base=digest(out/"base.json"),
               window=95000,fallback=[39],export=False)
    marker = root/"run.json"
    if not marker.exists():
        atomic(marker,cfg)
    require(read(marker)==cfg,"pin")
    pin = digest(marker)
    groups = [(root/f"window-{i}",part) for i,part in enumerate(windows(rows,cfg["window"]))]
    require(sum(r["scored"] for _,part in groups for r in part)==135000,"budget")
    collect(root,groups,pin)
    parts = [verify(folder,subset,pin) for folder,subset in groups]
    for l in range(40):
        path = root/f"stats-{l}.pt"
        commit = root/f"stats-{l}.json"
        if not commit.exists():
            merged = {a:{} for a in ARMS}
            for part in parts:
                data = torch.load(part/f"{l}.pt",weights_only=True,map_location="cpu")
                for arm in ARMS:
                    require(not merged[arm].keys()&data[arm].keys(),"duplicate")
                    merged[arm].update(data[arm])
            require(all(len(x)==18 for x in merged.values()),"missing history")
            torch.save(merged,path)
            atomic(commit,dict(sha=digest(path)))
        require(digest(path)==read(commit)["sha"],"stats drift")
    audit(root,analyze(out,root,rows),dev,prior/"dev")
    report(root)


if __name__=="__main__":
    if sys.argv[1]=="score":
        _,_,tmp,part,root,ids = sys.argv
        selected = set(json.loads(ids))
        accumulate(Path(tmp),Path(part),[r for r in read(Path(root)/"selection.json")["rows"] if r["id"] in selected])
    else:
        execute(*map(Path,sys.argv[1:]))
