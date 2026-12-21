"""Blind overlap screening against original fold metadata and source question sketches."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

from jinja2.exceptions import TemplateError
from transformers import AutoTokenizer

from razor_corpus import BANK, FILES, MODEL, candidates, digest, render, require, sha, signature
from sglang.srt.calibration.razor_hope.capture import checksum


def question(d):
    return next((m.get("content") for m in d["messages"] if m["role"]=="user"), "")


def build(parent, dest):
    dest.mkdir(mode=0o700)
    meta = json.loads((parent/"coverage.json").read_text())
    require(digest(parent/"manifest.jsonl")==meta["manifest"], "parent changed")
    handles = {f:(BANK/f).open("rb") for f in FILES}
    for f in FILES:
        require(checksum(BANK/f)==meta["sources"][f], f)
    def get(f, offset):
        handles[f].seek(offset)
        return json.loads(handles[f].readline())
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    seen, sketches, families = set(), [], set()
    def block(d):
        families.add(sha(d["split_group"].casefold()))
        seen.add(sha(d["task_key"]))
        q = question(d)
        if isinstance(q,str) and q.strip():
            sketches.append(signature(q))
    # No token files, scores or labels from the sealed partition are opened.
    for r in map(json.loads,(parent/"manifest.jsonl").read_text().splitlines()):
        block(get(r["source_file"],r["offset"]))
        seen.update((r["content"],r["token_sha"]))
    with (BANK/"audited-trajectory-bank-v1/heldout.jsonl").open() as src:
        for line in src:
            block(json.loads(line))
    # Domain totals, scored tokens only. Each independent family appears once.
    quotas = dict(code=405000,repo=195000,tools=330000,long=70000)
    remaining = {(f,k):v//3 for f in "ABC" for k,v in quotas.items()}
    remaining["A","long"] += 1
    dev = Counter()
    rows = []
    rejects = Counter()
    pool = list(candidates())
    pool.sort(key=lambda x:(abs(x[-1]-5350),x[0]))
    for key,f,offset,domain,size in pool:
        d = get(f,offset)
        source = d["source"]
        if size>=15700 and source in ("swe_smith","swe_hero","search_tools"):
            domain = "long"
        if domain not in meta["mix"] or not d.get("split_group"):
            continue
        if domain == "tools" and source not in ("api_tools","search_tools","notebook"):
            continue
        options = [(n,fold) for (fold,k),n in remaining.items() if domain==k and n>0]
        if not options and dev[domain]>=9:
            continue
        family = sha(d["split_group"].casefold())
        q = question(d)
        if family in families or sha(d["task_key"]) in seen or not isinstance(q,str) or not q.strip():
            continue
        sig = signature(q)
        if any(len(sig & prev)>=.75*max(len(sig),len(prev)) for prev in sketches):
            rejects["near"] += 1
            continue
        try:
            text, ids = render(tokenizer,d["messages"])
        except (KeyError,TypeError,ValueError,TemplateError):
            rejects["invalid"] += 1
            continue
        n = len(ids)
        if n>32760 or n%4096==1 or n<1200 or (domain=="long" and n<16384):
            continue
        content, encoded = sha(text),sha(json.dumps(ids))
        if content in seen or encoded in seen:
            continue
        if options:
            budget,fold = max(options)
            scored = min(n,budget,7500)
            remaining[fold,domain] -= scored
        else:
            fold, scored = "dev",n
            dev[domain] += 1
        seen.update((content,encoded,sha(d["task_key"])))
        families.add(family)
        sketches.append(sig)
        row = dict(id=key, split=fold, domain=domain, family=family, source=source,
                   task=sha(d["task_key"]),content=content,token_sha=encoded,source_file=f,
                   offset=offset,record=d["source_record_sha256"],revision=d["revision"],
                   dataset=d["dataset"],source_license=d["source_license"],source_split=d.get("source_split"),
                   template="1214 thinking",modality="text",tokens=n,scored=scored,spans=[[0,scored]],
                   roles=dict(Counter(m["role"] for m in d["messages"])),tool_calls=d.get("tool_call_count"))
        (dest/(key+".json")).write_text(json.dumps(ids))
        rows.append(row)
        if len(rows)%50==0:
            print(len(rows),sum(remaining.values()),dev,flush=True)
        if not any(remaining.values()) and all(dev[k]>=9 for k in meta["mix"]):
            break
    rows.sort(key=lambda r:r["id"])
    manifest = dest/"manifest.jsonl"
    manifest.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    fit = [r for r in rows if r["split"]!="dev"]
    coverage = dict(parent=meta["manifest"],manifest=digest(manifest),template=meta["template"],
                    tokenizer=meta["tokenizer"],sources=meta["sources"],mix=meta["mix"],target=quotas,
                    scored=sum(r["scored"] for r in fit), families=len(fit),dev=dev,rejects=rejects,
                    raw=sum(r["tokens"] for r in fit), counts=Counter(r["domain"] for r in fit))
    print(coverage,remaining,flush=True)
    (dest/"coverage.json").write_text(json.dumps(coverage,indent=2))
    require(coverage["scored"]==1000000 and 150<=len(fit)<=250, "insufficient workflows")
    (dest/"ready").write_text(digest(dest/"coverage.json"))


if __name__=="__main__":
    os.umask(0o077)
    build(*map(Path,sys.argv[1:]))
