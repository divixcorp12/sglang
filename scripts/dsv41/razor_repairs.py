"""Mine evidence from sanitized train conversations without importing source tokens."""
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

from razor_corpus import MODEL, render, signature
from razor_increment import question
from razor_stream import atomic, digest, read, require

BANK = Path("/mnt/nvme4/mimo-reap/data")
SOURCE = "audited-trajectory-bank-v1/train.jsonl"
FAILED = re.compile(r"\b[1-9]\d* failed\b|^FAILED\s+\S|AssertionError|^FAIL: |FAILED \(failures=",re.M)
PASSED = re.compile(r"\b[1-9]\d* passed\b|^OK\b|^ALL TESTS PASSED",re.M)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def action(m):
    if m.get("tool_calls"):
        f = m["tool_calls"][0]["function"]
        a = f["arguments"]
        return f["name"],json.loads(a) if isinstance(a,str) else a
    body = m.get("content") or ""
    key = re.search("<function=([^>]+)>",body)
    return (key[1] if key else ""),dict(re.findall(r"<parameter=([^>]+)>(.*?)</parameter>",body,re.S))


def events(messages):
    tests = []
    for i,m in enumerate(messages[:-1]):
        if m["role"]!="assistant" or messages[i+1]["role"] not in ("user","tool"):
            continue
        name,args = action(m)
        cmd = args.get("command") or ""
        output = messages[i+1]["content"] or ""
        if name not in ("bash","execute_bash") or not re.search(r"pytest|unittest|test\w*\.py|repro\w*\.py",cmd):
            continue
        if len(cmd)>500 or "<<" in cmd:
            continue
        bad = FAILED.search(output) or re.search(r"exit code [1-9]",output)
        good = PASSED.search(output) or re.search("exit code 0",output)
        if not bad and not good:
            continue
        tests.append((i,cmd,not bool(bad)))
    for j,(end,run,ok) in enumerate(tests):
        if not ok:
            continue
        for start,fail,passed in reversed(tests[:j]):
            if passed or end-start<4:
                continue
            def targets(cmd):
                return set(re.findall(r"[\w/.-]+\.py(?:::[\w.]+)*",cmd))
            if fail!=run and not targets(fail)&targets(run) and not ("pytest" in fail and "pytest" in run):
                continue
            for edit in range(start+2,end,2):
                name,args = action(messages[edit])
                cmd = args.get("command","")
                if cmd not in ("str_replace","insert","create") and not re.search(r"sed -i|apply_patch|write_text|open\(.*['\"]w",cmd):
                    continue
                if re.search(r"/tests?/|/test_|/repro",args.get("path","")):
                    continue
                if re.search(r"did not appear|No replacement|No changes|not found in|Invalid|exit code [1-9]",messages[edit+1]["content"] or ""):
                    continue
                yield start,edit,end


def load_at(file,offset):
    with (BANK/file).open("rb") as f:
        f.seek(offset)
        return json.loads(f.readline())


def scan(out,root):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    old = out.parent/"fit2m/corpus2"
    meta = read(old/"coverage.json")
    require(digest(BANK/SOURCE)==meta["sources"][SOURCE],"source")
    seen,sketches = set(),[]
    for corpus in (old,out/"data2"):
        for row in map(json.loads,(corpus/"manifest.jsonl").read_text().splitlines()):
            seen.update([row[k] for k in ("family","task","content","token_sha","record")])
            if row["split"]!="held":
                sketches.append(signature(question(load_at(row["source_file"],row["offset"]))))
    for d in map(json.loads,(BANK/"audited-trajectory-bank-v1/heldout.jsonl").read_text().splitlines()):
        seen.add(sha(d["split_group"].casefold()))
        seen.add(sha(d["task_key"]))
    candidates = []
    with (BANK/SOURCE).open("rb") as src:
        while True:
            pos = src.tell()
            line = src.readline()
            if not line:
                break
            d = json.loads(line)
            if d["source"] not in ("swe_hero","swe_smith") or d["split"]!="train":
                continue
            if {sha(d["split_group"].casefold()),sha(d["task_key"]),d["source_record_sha256"]}&seen:
                continue
            messages = d["messages"]
            triples = list(events(messages))
            if not triples:
                continue
            q = signature(question(d))
            similarity = max(len(q&p)/max(1,len(q),len(p)) for p in sketches)
            try:
                text,ids = render(tok,copy.deepcopy(messages[:triples[0][-1]+2]))
            except (ValueError,KeyError,TypeError):
                continue
            if sha(text) in seen or sha(json.dumps(ids)) in seen:
                continue
            candidates.append(dict(offset=pos,repo=d["split_group"],source=d["source"],similarity=similarity,
                                   tokens=len(ids),events=triples))
    root.mkdir(mode=0o700)
    atomic(root/"candidates.json",candidates)
    print(len(candidates),len({r["repo"] for r in candidates if r["tokens"]<32760 and r["similarity"]<.75}))


if __name__=="__main__":
    scan(*map(Path,sys.argv[1:]))
