"""Qualify deterministic greedy continuation via cache-flushed full-prefix requests."""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import requests

from razor_stream import URL, atomic, read, request, require, revision, server


def generate(proc, root, ids, steps):
    outputs = []
    for i in range(steps):
        require(proc.poll() is None, "server stopped")
        for retry in range(61):
            response = requests.post(URL+"/flush_cache", timeout=60)
            if response.status_code != 400 or retry == 60:
                response.raise_for_status()
                break
            time.sleep(.25)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            if root is not None:
                (root/"armed").touch(exist_ok=False)
            try:
                result = request(ids, 1)
            finally:
                if root is not None:
                    (root/"armed").unlink(missing_ok=True)
            if root is not None:
                files = list(root.glob("layer-*.pt"))
                require(len(files) == 40 and len({f.name[:8] for f in files}) == 40, "missing hook")
                for path in files:
                    path.rename(Path(tmp) / path.name)
        ids = ids + result["output"]
        outputs.append(result["logprobs"][0][:2])
    return outputs


def qualify(out, corpus, capture):
    out.mkdir()
    scratch = out / "hooks" if capture else None
    if capture:
        scratch.mkdir()
    rows = read(corpus)
    record = dict(revision=revision(), capture=capture, outputs=[])
    with server(out, scratch) as proc:
        for _ in range(2 if not capture else 1):
            part = []
            for row in rows[:4]:
                part.append(generate(proc, scratch, row["ids"], 4))
                print(len(part), part[-1], flush=True)
            record["outputs"].append(part)
    atomic(out/"prefix.json", record)


if __name__ == "__main__":
    os.umask(0o077)
    path = Path(sys.argv[1])
    qualify(path, Path(sys.argv[2]), sys.argv[3] == "capture")
    if sys.argv[3] == "capture":
        baseline = read(path.parent/"base"/"prefix.json")
        current = read(path/"prefix.json")
        a,b = baseline["outputs"]
        c, = current["outputs"]
        require(a == b == c and baseline["revision"] == current["revision"], "prefix drift")
        print("PASS 16/16 greedy IDs and log probabilities across repeat and capture")
