"""Build a deterministic text-only fit from the local public training records."""
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from razor_inventory import MODEL, digest, require

BANK = Path("/mnt/nvme4/mimo-reap/data")
FILES = ("audited-trajectory-bank-v1/train.jsonl", "calibration-supplement-v3/normalized.jsonl")
MIX = dict(repo=25, code=16, math=16, tools=16, long=10, research_qa=10, science=7)
SEED = 121402
SECRET = re.compile(r"(?i)(?:AKIA[A-Z0-9]{16}|gh[pousr]_[a-z0-9]{24,}|sk-[a-z0-9_-]{26,}|"
                    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|bearer [a-z0-9._-]{24,}|"
                    r"[?&](?:access_token|signature|token)=[^&\s]{10,})")


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def category(d):
    source = d["source"]
    if source in {"swe_smith", "swe_hero", "cpp_swe"}:
        return "repo"
    if source == "openthoughts3":
        return "code" if d["domain"] == "coding" else d["domain"]
    if source == "notebook":
        return "tools"
    if source in {"api_tools", "search_tools", "finance_agent"}:
        return "tools"
    if source == "scholar":
        return "research_qa"
    raise ValueError(source)


def signature(s):
    words = re.findall(r"\w+", s.casefold())
    # Bottom hashes over word shingles. Compare against accepted prompts across all partitions.
    grams = {" ".join(words[i:i+5]) for i in range(max(1, len(words)-4))}
    return set(sorted(hashlib.blake2s(g.encode(), digest_size=8).digest() for g in grams)[:128])


def render(tokenizer, messages):
    tools = messages[0].pop("tools", None)
    for m in messages:
        for call in m.get("tool_calls") or []:
            func = call["function"]
            if isinstance(func["arguments"], str):
                func["arguments"] = json.loads(func["arguments"])
            if not isinstance(func["arguments"], dict):
                raise ValueError("bad tool arguments")
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                             tools=tools, thinking=True)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if not ids or ids[0] != 0 or SECRET.search(rendered):
        raise ValueError("unsafe or invalid history")
    return rendered, ids


def candidates():
    # Index offsets only. Never load a source's foreign tokenizer IDs into the model.
    for filename in FILES:
        with (BANK / filename).open("rb") as stream:
            while True:
                offset = stream.tell()
                raw = stream.readline()
                if not raw:
                    break
                d = json.loads(raw)
                if (d["split"] != "train" or d.get("truncated") or d.get("synthetic_repetition")
                        or not d.get("source_license") or not d.get("revision")
                        or not 400 <= d["valid_tokens"] <= 40000):
                    continue
                yield sha(str(SEED) + d["sample_id"]), filename, offset, category(d), d["valid_tokens"]


def build(out):
    from transformers import AutoTokenizer
    from jinja2.exceptions import TemplateError

    out.mkdir(mode=0o700)
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    pools = sorted(candidates())
    print("candidate count", len(pools), flush=True)
    handles = {f: (BANK / f).open("rb") for f in FILES}
    family = {}
    seen = set()
    sketches = []
    excluded = set()
    with (BANK / "audited-trajectory-bank-v1/heldout.jsonl").open() as heldout:
        for line in heldout:
            record = json.loads(line)
            excluded.add(record["split_group"])
            seen.add(record["task_key"])
            q = next((m["content"] for m in record["messages"] if m["role"] == "user"), "")
            if isinstance(q, str) and q.strip():
                sketches.append(signature(q))
    rows = []
    total = Counter()
    rejects = Counter()
    targets = {(fold, domain): (size * percent // 100)
               for fold, size in (("A", 666667), ("B", 666667), ("C", 666666),
                                  ("dev", 100000), ("held", 100000))
               for domain, percent in MIX.items()}
    for fold, size in (("A", 666667), ("B", 666667), ("C", 666666)):
        targets[fold, "tools"] += size - sum(v for (f, _), v in targets.items() if f == fold)
    for key, filename, offset, domain, length in pools:
        if not any(total[f, k] < n for (f, k), n in targets.items()
                   if k == domain or (k == "long" and length >= 12000)):
            continue
        stream = handles[filename]
        stream.seek(offset)
        d = json.loads(stream.readline())
        group = d["split_group"]
        if not group or group in excluded or not d["messages"]:
            continue
        messages = d["messages"]
        question = next((m.get("content") for m in messages if m["role"] == "user"), "")
        if not isinstance(question, str) or not question.strip():
            continue
        try:
            rendered, ids = render(tok, messages)
        except (KeyError, TypeError, ValueError, TemplateError):
            rejects["render_or_safety"] += 1
            continue
        if len(ids) > 32760 or len(ids) < 384 or len(ids) % 4096 == 1:
            rejects["length"] += 1
            continue
        if len(ids) >= 16384 and any(total[f, "long"] < targets[f, "long"] for f in "ABC"):
            domain = "long"
        options = [(n-total[f,k], f) for (f,k), n in targets.items()
                   if domain == k and total[f,k] < n and family.get(group, f) == f]
        if not options:
            continue
        remaining, fold = max(options)
        sig = signature(question)
        content = sha(rendered)
        if (content in seen or d["task_key"] in seen or any(
                len(sig & old) >= .8 * max(len(sig), len(old)) for old in sketches)):
            rejects["duplicate"] += 1
            continue
        # Keep complete causal histories. Only the last history in a bucket can be partially scored.
        scored = min(remaining, len(ids)) if fold in "ABC" else len(ids)
        row = dict(id=key, source_file=filename, offset=offset, dataset=d["dataset"],
                   source_license=d["source_license"], revision=d["revision"], source=d["source"],
                   source_split=d.get("source_split"), record=d["source_record_sha256"],
                   task=sha(d["task_key"]), family=sha(group), modality="text", domain=domain,
                   template="1214 thinking", seed=SEED, content=content, split=fold,
                   tokens=len(ids), scored=scored, spans=[[0,scored]], roles=dict(Counter(m["role"] for m in messages)),
                   tool_calls=d.get("tool_call_count"), token_sha=sha(json.dumps(ids)))
        rows.append(row)
        (out / (key+".json")).write_text(json.dumps(ids))
        sketches.append(sig)
        seen.update([content, d["task_key"]])
        family[group] = fold
        total[fold,domain] += scored
        if len(rows) % 50 == 0:
            print(len(rows), sum(total.values()), flush=True)
    summary = dict(seed=SEED, mix=MIX, rejects=rejects, counts={f+"-"+k:total[f,k] for f,k in targets},
                   deficits={f+"-"+k:n-total[f,k] for (f,k),n in targets.items() if total[f,k] < n},
                   template=digest(MODEL/"chat_template.jinja"), tokenizer=digest(MODEL/"tokenizer.json"),
                   sources={f:hashlib.file_digest((BANK/f).open("rb"),"sha256").hexdigest() for f in FILES})
    for f in ("A","B","C","dev","held"):
        part = [r for r in rows if r["split"] == f]
        print(f,len(part),sum(r["scored"] for r in part),sum(r["tokens"] for r in part),flush=True)
    (out/"manifest.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    summary["manifest"] = digest(out/"manifest.jsonl")
    (out/"coverage.json").write_text(json.dumps(summary,indent=2))
    print(summary["deficits"],flush=True)
    require(not summary["deficits"], "insufficient corpus")
    (out/"ready").write_text(digest(out/"coverage.json"))


if __name__ == "__main__":
    os.umask(0o077)
    build(Path(sys.argv[1]))
