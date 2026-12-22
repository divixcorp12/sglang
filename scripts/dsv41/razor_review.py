"""Reviewed source offsets and event annotations for the repository control."""
import copy
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from razor_repairs import (BANK, SOURCE, FAILED, PASSED, MODEL, action, atomic, digest,
                           load_at, question, read, render, require, sha, signature)
from razor_stages import blocks, indices, parse, positional, select

# (failure command, repair, rerun) are zero-based source message numbers.
REVIEW = [
    (0,38,42,44,"nested collection lookup"),
    (38,60,68,70,"undefined template value rendering"),
    (33,68,72,76,"tensor conversion"),
    (353,58,76,80,"address display name encoding"),
    (83,34,38,40,"Numba environment variable default"),
    (64,38,42,44,".NET framework version detection"),
    (331,46,52,54,"property exclusion from automatic fields"),
    (97,30,34,36,"timestamp sentinel identity on copy"),
    (235,52,56,58,"configuration expression casting"),
    (270,30,42,52,"path-like notebook IO"),
    (58,48,54,58,"elliptic pairing return type"),
    (93,38,44,46,"integer in-place mutation"),
    (178,74,80,82,"list command arguments"),
    (114,44,68,72,"vault YAML validation"),
    (138,36,40,42,"partial callable signature"),
    (99,64,70,72,"initial level parameter selection"),
    (312,64,68,70,"missing resource list lookup"),
    (180,58,62,64,"spawn variable scope")]


def check(messages,f,e,p):
    require(f+2<e<p and messages[f+1]["role"] in ("tool","user") and
            messages[p+1]["role"] in ("tool","user"),"event order")
    cmd = action(messages[f])[1]["command"]
    require(action(messages[p])[1]["command"]==cmd,"changed test")
    fail,success = (messages[i+1]["content"] for i in (f,p))
    require((FAILED.search(fail) or "exit code 1" in fail) and
            (PASSED.search(success) or "exit code 0" in success) and not FAILED.search(success)
            and "exit code 1" not in success,"missing outcome")
    patch = action(messages[e])[1]
    require(patch["command"]=="str_replace" and patch["old_str"]!=patch["new_str"]
            and "The file" in messages[e+1]["content"],"repair")
    for i in range(f+2,p,2):
        path = action(messages[i])[1].get("path","")
        if path and path.split("/")[-1] in re.findall(r"[\w.-]+\.py\b",cmd):
            require(action(messages[i])[1]["command"]=="view","modified test")
    return cmd,patch["path"]


def issue(d):
    q = question(d)
    m = re.search(r"<(issue_description|pr_description)>(.*?)</\1>",q,re.S)
    return signature(m[2] if m else q)


def annotate(text,offsets,messages,f,e,p):
    tags,_,_ = parse(text,offsets)
    starts,ends = np.array(offsets).T
    prev = 0
    spans = {}
    for i,key in ((f,"failure"),(f+2,"debug"),(e,"repair"),(p,"rerun")):
        body = messages[i+1]["content"].strip()
        a = text.find(body,prev)
        require(a>=prev and body,"missing observation "+key)
        b = a+len(body)
        prev = b
        turn = text.rfind("<｜Assistant｜>",0,a)
        require(turn>=0,"missing action")
        mask = (starts<b)&(ends>turn)
        spans[key] = [int(np.flatnonzero(mask)[0]),int(np.flatnonzero(mask)[-1]+1)]
        tags["result"] |= (starts<b)&(ends>a)
        tags["call"] |= (starts<a)&(ends>turn)
        if key!="debug":
            tags[key] |= mask
        if key in ("failure","rerun"):
            tags["test"] |= mask
        elif key=="repair":
            tags["edit"] |= mask
    return tags,spans


def build(out,dest):
    old = out.parent/"fit2m/corpus2"
    candidates = out/"repairs1/candidates.json"
    bank = read(candidates)
    require(digest(BANK/SOURCE)==read(old/"coverage.json")["sources"][SOURCE],"source digest")
    tok = AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    seen,sketches,counts = set(),[],Counter()
    done = read(out/"fit/window-000/complete.json")["ids"]
    for corpus in (old,out/"data2"):
        for r in map(json.loads,(corpus/"manifest.jsonl").read_text().splitlines()):
            seen.update(r[k] for k in ("id","family","record","task","content","token_sha"))
            if r["split"]!="held":
                sketches.append(issue(load_at(r["source_file"],r["offset"])))
            if r["split"] in ("A","B","C") and (corpus==old or r["id"] in done):
                counts.update(h for _,h in blocks(read(corpus/(r["id"]+".json"))))
    prepared = []
    for num,(index,f,e,p,note) in enumerate(REVIEW):
        candidate = bank[index]
        d = load_at(SOURCE,candidate["offset"])
        m = d["messages"][:p+2]
        require(d["split"]=="train" and [f,e,p] in candidate["events"] and candidate["similarity"]<.75,"review")
        cmd,path = check(m,f,e,p)
        text,ids = render(tok,copy.deepcopy(m))
        require(7500<len(ids)<=32760 and len(ids)%4096!=1,"length")
        enc = tok(text,add_special_tokens=False,return_offsets_mapping=True)
        require(ids==enc.input_ids,"token drift")
        tags,spans = annotate(text,enc.offset_mapping,m,f,e,p)
        sig = issue(d)
        sim = max(len(sig&s)/max(len(sig),len(s)) for s in sketches)
        require(sim<.75,"issue overlap")
        sketches.append(sig)
        ident = dict(family=sha(d["split_group"].casefold()),task=sha(d["task_key"]),
                     record=d["source_record_sha256"],content=sha(text),token_sha=sha(json.dumps(ids)))
        require(not seen.intersection(ident.values()),"overlap")
        seen.update(ident.values())
        row = dict(**ident,id=ident["record"],repo=d["split_group"],domain="repo",split="ABC"[num%3],
                   source=d["source"],source_file=SOURCE,offset=candidate["offset"],revision=d["revision"],
                   license=d["source_license"],dataset=d["dataset"],source_split=d["source_split"],
                   tokens=len(ids),scored=7500,issue_similarity=sim,events=spans)
        print(num,row["repo"],len(ids),round(sim,3),flush=True)
        evidence = dict(command=cmd,repair=path,topic=note,indices=[f,f+2,e,p],
                        observations=[m[i+1]["content"] for i in (f,f+2,e,p)],
                        actions=[m[i] for i in (f,f+2,e,p)])
        counts.update(h for _,h in blocks(ids))
        prepared.append((row,ids,tags,evidence))
    dest.mkdir(mode=0o700)
    rows = []
    for row,ids,tags,evidence in prepared:
        repeated = np.zeros(len(ids),bool)
        for i,h in blocks(ids):
            if counts[h]>1:
                repeated[i:i+64] = True
        tags["debug"] = indices([row["events"]["debug"]],0,len(ids))
        stage = select(tags,7500,repeated)
        # Guarantee exposure to actual commands and tool outputs, including investigation.
        keep = indices(stage,0,len(ids))
        mandatory = np.zeros(len(ids),bool)
        for a,b in row["events"].values():
            mandatory[np.linspace(a,b-1,min(b-a,512),dtype=int)] = True
        keep |= mandatory
        extra = int(keep.sum())-7500
        keep[np.flatnonzero(keep&~mandatory)[:extra]] = False
        row["arms"] = dict(prefix=[[0,7500]],position=positional(len(ids),7500),
                           stage=np.flatnonzero(np.diff(np.r_[False,keep,False])).reshape(-1,2).tolist())
        row["coverage"] = {}
        for arm,spans in row["arms"].items():
            mask = indices(spans,0,len(ids))
            require(mask.sum()==7500==sum(b-a for a,b in spans),"count")
            row["coverage"][arm] = {key:int((v&mask).sum()) for key,v in dict(tags,repeated=repeated).items()}
        (dest/(row["id"]+".json")).write_text(json.dumps(ids))
        atomic(dest/(row["id"]+".evidence.json"),evidence)
        rows.append(row)
    atomic(dest/"selection.json",dict(rows=rows,candidates=digest(candidates),parent=digest(out/"fit/window-000/complete.json"),
             dev=digest(out/"control1/capture.json"),gates=read(out/"control1/selection.json")["gates"],export=False))


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
