"""Matched span selection on rendered 1214 histories without changing their inputs."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from razor_stream import MODEL, atomic, digest, read, require

ARMS = ("prefix","position","stage")
STAGES = ("task","call","result","edit","test","failure","repair","rerun","final","long")
ROLE = re.compile(r"<｜(Assistant|User|System)｜>")
CALL = re.compile(r"<function=([^>]+)>.*?</function>|<｜DSML｜ calls>.*?</｜DSML｜ calls>",re.S)
TEST = re.compile(r"pytest|unittest|npm test|go test|cargo test|python[^\n]{0,100}(?:test|repro)",re.I)
EDIT = re.compile(r"diff --git|str_replace_editor>\s*<parameter=command>\s*(?:str_replace|create|insert)|apply_patch|sed -i|git apply|write_text\(|open\([^\n]{0,100}['\"]w",re.I)
FAIL = re.compile(r"Traceback \(most recent|AssertionError|[1-9]\d* failed|^FAILED |^ERROR |exit code [1-9]",re.M)


def positional(n,k):
    a,b = k//6,k//4
    start = a+(n-k)//2
    return [[0,a],[start,start+b],[n-k+a+b,n]]


def indices(spans,start,n):
    positions = np.arange(start,start+n)
    mask = np.zeros(n,bool)
    for a,b in spans:
        mask |= (positions>=a)&(positions<b)
    return mask


def parse(text,offsets):
    starts,ends = np.asarray(offsets).T
    tags = {k:np.zeros(len(starts),bool) for k in STAGES}
    def mark(k,a,b):
        tags[k] |= (ends>a)&(starts<b)
    turns = list(ROLE.finditer(text))
    users = calls = results = 0
    failed = fixed = False
    for j,m in enumerate(turns):
        start = m.end()
        stop = turns[j+1].start() if j+1<len(turns) else len(text)
        body = text[start:stop]
        role = m[1]
        if role=="System":
            continue
        if role=="User":
            users += 1
            if users==1:
                pr = re.search(r"<pr_description>.*?</pr_description>",body,re.S)
                mark("task",start+pr.start() if pr else start,start+pr.end() if pr else stop)
                continue
        if role=="Assistant":
            for call in CALL.finditer(body):
                calls += call[0].count("<｜DSML｜ invoke ") or 1
                a,b = start+call.start(),start+call.end()
                mark("call",a,b)
                if EDIT.search(call[0]):
                    mark("edit",a,b)
                    if failed:
                        fixed = True
                        mark("repair",a,b)
                if TEST.search(call[0]):
                    mark("test",a,b)
                    if fixed:
                        mark("rerun",a,b)
            if j==len(turns)-1:
                answer = body.rsplit("</think>",1)[-1].split("<｜end▁of▁sentence｜>")[0]
                if answer.strip() and not CALL.fullmatch(answer.strip()):
                    a = start+body.rfind(answer)
                    mark("final",a,a+len(answer))
        if role=="User" or "<tool_result>" in body:
            results += max(1,body.count("<tool_result>"))
            mark("result",start,stop)
            for match in FAIL.finditer(body):
                failed = True
                mark("failure",max(start,start+match.start()-64),min(stop,start+match.end()+600))
            for match in re.finditer("diff --git",body):
                mark("edit",start+match.start(),min(stop,start+match.end()+1800))
    tags["long"][8192:] = True
    return tags,calls,results


def blocks(ids):
    data = np.asarray(ids,dtype="<i4").tobytes()
    for i in range(0,len(ids)-63,8):
        yield i,hashlib.blake2b(data[4*i:4*i+256],digest_size=12).digest()


def select(tags,k,repeated):
    n = len(repeated)
    weight = np.zeros(n)
    for name,value in zip(STAGES,(6,5,4,9,8,11,12,11,8,3)):
        weight += value*tags[name]
        locations = np.flatnonzero(tags[name])
        if len(locations):
            weight[locations[np.linspace(0,len(locations)-1,min(len(locations),k//20),dtype=int)]] += 25
    weight -= 15*repeated
    # Spread equal-priority selections across the whole sequence.
    keep = np.zeros(n,bool)
    keep[np.argsort(-(weight+np.random.default_rng(1214).random(n)),kind="stable")[:k]] = True
    return np.flatnonzero(np.diff(np.r_[False,keep,False])).reshape(-1,2).tolist()


def prepare(out,root):
    from transformers import AutoTokenizer
    corpus = out/"data2"
    manifest = corpus/"manifest.jsonl"
    require(digest(manifest)=="f0fd28d4c739d6d33f4df27110347d61e7dfc8f80fc0882b188427df270578e8","manifest")
    done = read(out/"fit/window-000/complete.json")["ids"]
    captured = {l.split()[2] for l in (out/"increment3m.log").read_text().splitlines() if l.startswith("captured ")}
    rows = list(map(json.loads,manifest.read_text().splitlines()))
    sample = []
    for fold in "ABC":
        for domain,num in (("code",2),("repo",2),("tools",1),("long",1)):
            pool = [r for r in rows if r["split"]==fold and r["domain"]==domain
                    and r["id"] not in done and r["id"][:10] not in captured and r["scored"]<r["tokens"]]
            pool.sort(key=lambda r:(domain=="long" and r["source"]!="search_tools",-r["scored"],r["id"]))
            require(len(pool)>=num,"insufficient "+fold+domain)
            sample.extend(pool[:num])
    require(len({r["family"] for r in sample})==18,"families")
    counts = Counter()
    for p,subset in [(out.parent/"fit2m/corpus2",None),(corpus,set(done)|{r["id"] for r in sample})]:
        for row in map(json.loads,(p/"manifest.jsonl").read_text().splitlines()):
            if row["split"] in ("A","B","C") and (subset is None or row["id"] in subset):
                counts.update(h for _,h in blocks(read(p/(row["id"]+".json"))))
    tok = AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    for r in sample:
        path = corpus/(r["id"]+".json")
        require(digest(path)==r["token_sha"],"token drift")
        ids = read(path)
        text = tok.decode(ids,clean_up_tokenization_spaces=False)
        enc = tok(text,add_special_tokens=False,return_offsets_mapping=True)
        require(enc.input_ids==ids,"token alignment")
        tags,calls,results = parse(text,enc.offset_mapping)
        if r["source"] in ("api_tools","search_tools"):
            require(calls==r["tool_calls"] and results==r["roles"]["tool"],f"parser {calls} {results} {r['roles']} {r['tool_calls']}")
        if r["source"]=="swe_smith":
            require(calls and results,"missing text actions")
        n,k = len(ids),r["scored"]
        repeated = np.zeros(n,bool)
        for i,h in blocks(ids):
            if counts[h]>1:
                repeated[i:i+64] = True
        r["arms"] = dict(prefix=r["spans"],position=positional(n,k),stage=select(tags,k,repeated))
        r["missing"] = [key for key,v in tags.items() if not v.any()]
        r["parser"] = [calls,results]
        r["coverage"] = {}
        for arm,spans in r["arms"].items():
            mask = indices(spans,0,n)
            require(mask.sum()==k==sum(b-a for a,b in spans),"budget")
            r["coverage"][arm] = {key:int((v&mask).sum()) for key,v in dict(tags,repeated=repeated).items()}
        print(r["source"],r["split"],n,k,calls,results,r["missing"],flush=True)
    root.mkdir(mode=0o700)
    atomic(root/"selection.json",dict(rows=sample,source=digest(manifest),parent=digest(out/"fit/window-000/complete.json"),
           gates=dict(rho=.98,jaccard=.95,upper=.01,min_active=10,improve_support=True),export=False))


if __name__=="__main__":
    prepare(*map(Path,sys.argv[1:]))
