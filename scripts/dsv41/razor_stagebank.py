"""Stage a private, deduplicated training bank and preassign matched pilot blocks."""
import json
import random
import sys
from collections import Counter,defaultdict
from pathlib import Path

from jinja2 import TemplateError
from transformers import AutoTokenizer

from razor_corpus import candidates
from razor_review import BANK, MODEL, issue, load_at, sha, render
from razor_stream import atomic, digest, read, require

QUOTAS = dict(repo=146,code=94,math=94,tools=93,long=58,research_qa=59,science=41)


def near(sig,others):
    return any(len(sig&x)>=.75*max(len(sig),len(x)) for x in others)

def expanded():
    from razor_repairs import SOURCE
    yield from candidates()
    with (BANK/SOURCE).open("rb") as f:
        while True:
            pos = f.tell()
            raw = f.readline()
            if not raw:
                break
            d = json.loads(raw)
            if (d["source"]=="swe_hero" and d["split"]=="train" and d["source_split"]=="train"
                    and d["valid_tokens"]>40000 and not d.get("truncated") and not d.get("synthetic_repetition")
                    and d.get("source_license") and d.get("revision")):
                yield sha("extended"+d["sample_id"]),SOURCE,pos,"repo",d["valid_tokens"]


def training_turns(d):
    if d["source"]!="swe_hero":
        return d["messages"]
    messages = d["messages"]
    end = None
    for i,m in enumerate(messages):
        if i>32:
            break
        if i>=13 and m["role"]=="tool" and m.get("content") and "command" in str(messages[i-1].get("tool_calls")):
            end = i+1
            if i>=21:
                break
    if end is None:
        raise ValueError("missing result")
    return messages[:end]



def match(rows):
    rng = random.Random(2414)
    blocks = []
    for domain in QUOTAS:
        groups = defaultdict(list)
        for r in rows:
            if r["domain"]==domain:
                groups[r["source"]].append(r)
        if not groups:
            continue
        pool = max(groups.values(),key=len)
        ordered = sorted(pool,key=lambda r:abs(r["tokens"]-(17000 if domain=="long" else 4608)))
        for i in range(0,6,3):
            triple = ordered[i:i+3]
            if len(triple)<3 or max(x["tokens"] for x in triple)>1.5*min(x["tokens"] for x in triple):
                continue
            rng.shuffle(triple)
            blocks.append([x["id"] for x in triple])
    return blocks


def main(out,root):
    old = out.parent/"fit2m/corpus2"
    meta = read(old/"coverage.json")
    for name,pin in meta["sources"].items():
        require(digest(BANK/name)==pin,"bank drift")
    seen,sketch = set(),[]
    for corpus in (old,out/"data2",out/"repaircontrol1"):
        if (corpus/"manifest.jsonl").exists():
            require(digest(corpus/"manifest.jsonl")==read(corpus/"coverage.json")["manifest"],"manifest")
            rows = list(map(json.loads,(corpus/"manifest.jsonl").read_text().splitlines()))
        else:
            rows = read(corpus/"selection.json")["rows"]
        for r in rows:
            seen.update(r[k] for k in ("id","family","record","task","content","token_sha"))
            if r["split"]!="held":
                d = load_at(r["source_file"],r["offset"])
                seen.add(sha(d["split_group"].casefold()))
                sketch.append(issue(d))
    for d in map(json.loads,(BANK/"audited-trajectory-bank-v1/heldout.jsonl").read_text().splitlines()):
        seen.update([sha(d["split_group"].casefold()),sha(d["task_key"])])
    tok = AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    require(digest(MODEL/"tokenizer.json")==meta["tokenizer"] and digest(MODEL/"chat_template.jinja")==meta["template"],"renderer")
    root.mkdir(mode=0o700)
    remaining = QUOTAS.copy()
    rejected = Counter()
    accepted = []
    pool = sorted(expanded())
    for pass_id in (0,1):
        for key,file,offset,domain,size in pool:
            if len(accepted)>=585:
                break
            if domain not in QUOTAS or key in seen:
                continue
            if not pass_id and not remaining[domain] and not (size>14000 and remaining["long"]):
                continue
            if pass_id and domain not in ("code","math","science","tools","repo","research_qa"):
                continue
            d = load_at(file,offset)
            if not d.get("split_group") or not d.get("task_key") or not d.get("source_record_sha256"):
                continue
            if d["source"] in ("finance_agent","cpp_swe"):
                continue
            ident = dict(family=sha(d["split_group"].casefold()),task=sha(d["task_key"]),record=d["source_record_sha256"])
            if seen.intersection(ident.values()):
                rejected["identity"]+=1
                continue
            sig = issue(d)
            if near(sig,sketch):
                rejected["near"]+=1
                continue
            try:
                turns = training_turns(d)
                text,ids = render(tok,turns)
            except (ValueError,KeyError,TemplateError,TypeError):
                rejected["render"]+=1
                continue
            n = len(ids)
            if not 2048<=n<=32760 or n%4096==1:
                rejected["length"]+=1
                continue
            if n>=16384 and d["source"]=="search_tools":
                domain = "long"
            if not pass_id and not remaining[domain]:
                continue
            ident.update(content=sha(text),token_sha=sha(json.dumps(ids)))
            prefix = sha(json.dumps(ids[:2048])) if domain!="repo" else sha(json.dumps(ids[-2048:]))
            if seen.intersection(ident.values()) or prefix in seen:
                rejected["exact"]+=1
                continue
            seen.update(ident.values())
            seen.update((key,prefix))
            sketch.append(sig)
            remaining[domain]=max(0,remaining[domain]-1)
            accepted.append(dict(**ident,id=key,domain=domain,tokens=n,source_file=file,offset=offset,
                dataset=d["dataset"],source=d["source"],license=d["source_license"],revision=d["revision"],
                source_split=d.get("source_split"),roles=Counter(x["role"] for x in turns),partial=len(turns)<len(d["messages"]),fill=pass_id))
            (root/(key+".json")).write_text(json.dumps(ids))
            if len(accepted)%100==0:
                print(len(accepted),remaining,flush=True)
    blocks = match(accepted)
    manifest = root/"manifest.jsonl"
    manifest.write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in accepted))
    report = dict(families=len(accepted),domains=Counter(r["domain"] for r in accepted),
                  sources=Counter(r["source"] for r in accepted),tokens=sum(r["tokens"] for r in accepted),
                  mix=meta["mix"],unfilled=remaining,rejected_attempts=rejected,manifest=digest(manifest),
                  renderer=meta["template"],source_pins=meta["sources"],blocks=blocks,seed=2414,
                  purpose="staging only",calibration=False)
    atomic(root/"bank.json",report)
    print(report["domains"],report["sources"],len(blocks))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
