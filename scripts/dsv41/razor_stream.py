"""Windowed independent 1214 teacher-forced capture and bounded statistics."""
import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import requests
import torch

from razor_hope import PORT, URL, arm_env, request, revision, specs
from razor_inventory import MODEL, digest, require
from razor_resources import monitor
from sglang.srt.calibration.razor_hope.capture import checksum


def read(path):
    return json.loads(path.read_text())


def atomic(path, value):
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        json.dump(value, tmp, sort_keys=True, allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def windows(manifest, limit):
    used = set()
    families = {}
    current = []
    count = 0
    for row in manifest:
        require(row["id"] not in used, "duplicate record")
        used.add(row["id"])
        split = row["split"]
        require(families.setdefault(row["family"], split) == split, "cross-fold family")
        require(0 < row["scored"] <= row["tokens"] <= limit, "invalid length")
        if split not in ("A", "B", "C"):
            continue
        if count + row["tokens"] > limit:
            yield current
            current, count = [], 0
        current.append(row)
        count += row["tokens"]
    if current:
        yield current


def completed(root, rows, pin):
    marker = root / "complete.json"
    if not marker.exists():
        return False
    state = read(marker)
    require(state["pin"] == pin and state["ids"] == [r["id"] for r in rows], "window identity")
    require(state["scored"] == sum(r["scored"] for r in rows), "score count")
    require(len(state["layers"]) == 40, "missing layer")
    for i, expected in enumerate(state["layers"]):
        require(checksum(root / state["attempt"] / f"{i}.pt") == expected, "corrupt statistics")
    return True


@contextlib.contextmanager
def server(root, scratch):
    env = dict(os.environ)
    env.update(arm_env.base_env())
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", SGLANG_LAYER_MAJOR_PREFILL_MIN_TOKENS="0",
               SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS="0", SGLANG_EXPERT_STREAM_HOT_GPU_MB="7168")
    args = arm_env.ServerArgs(port=PORT, host="127.0.0.1", mem_fraction_static="0.62",
                              context_length=32768, max_total_tokens=49152).argv()
    args[args.index("--enable-decoder-swa-bounded-replay"):args.index("--language-model-only")] = [
        "--no-enable-decoder-swa-bounded-replay"]
    if scratch is not None:
        args.extend(["--forward-hooks", json.dumps(specs(scratch))])
    import socket
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", PORT))
    with (root / "server.log").open("x") as log:
        proc = subprocess.Popen(["taskset", "-c", "0-5,56-61", *args], env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            with monitor(root, proc):
                for _ in range(900):
                    require(proc.poll() is None, "server exited")
                    try:
                        if requests.get(URL+"/health", timeout=2).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(2)
                else:
                    raise TimeoutError("startup")
                yield proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def capture(proc, scratch, corpus, rows, temp):
    paths = {}
    for r in rows:
        require(proc.poll() is None, "server stopped")
        source = corpus / (r["id"] + ".json")
        require(digest(source) == r["token_sha"], "changed tokens")
        for attempt in range(61):
            response = requests.post(URL+"/flush_cache", timeout=60)
            if response.status_code != 400 or attempt == 60:
                response.raise_for_status()
                break
            time.sleep(.25)
        (scratch / "armed").touch(exist_ok=False)
        try:
            result = request(read(source), 1)
        finally:
            (scratch / "armed").unlink(missing_ok=True)
        chunks = sorted(scratch.glob("layer-*.pt"))
        require(chunks and len(chunks) % 40 == 0, "incomplete forward")
        folder = temp / r["id"]
        folder.mkdir()
        for p in chunks:
            p.rename(folder / p.name)
        paths[r["id"]] = dict(files={p.name: p.stat().st_size for p in folder.iterdir()}, result=result)
        print("captured", r["split"], r["id"][:10], r["tokens"], result["seconds"], flush=True)
    return paths


@torch.inference_mode()
def score(temp, attempt, rows, fallback):
    from razor_gram import batch, load_layer

    os.environ.update(arm_env.base_env())
    index = read(MODEL/"model.safetensors.index.json")["weight_map"]
    layers = []
    for layer in range(40):
        start = time.monotonic()
        packed = load_layer(MODEL, layer, index)
        records = {}
        for r in rows:
            total, used, energy = 0, 0, 0.
            sums = None
            files = sorted((temp/r["id"]).glob(f"layer-{layer:02}-*.pt"))
            for path in files:
                data = torch.load(path, map_location="cuda", weights_only=True)
                n = len(data["x"])
                ids = data["ids"]
                require(ids.shape == (n,6) and ids.min() >= 0 and ids.max() < 384 and
                        not (ids.sort().values.diff() == 0).any(), "illegal routes")
                require(all(torch.isfinite(t).all() for t in data.values()), "nonfinite")
                total += n
                take = min(n, r["scored"]-used)
                if take <= 0:
                    continue
                used += take
                energy += float(data["y"][:take].float().square().sum(dtype=torch.double))
                result = batch(data, packed, direct=layer in fallback, take=take)
                values = result[0] if layer in fallback else result
                if sums is None:
                    sums = list(values)
                else:
                    for dest, value in zip(sums, values, strict=True):
                        dest.add_(value)
            require(total == r["tokens"] and used == r["scored"] and energy > 0, "missing tokens")
            _, single, pair, support, pair_support = sums
            require(support.sum() == 6*used and pair_support.sum() == 42*used, "count mismatch")
            edge = torch.triu(pair_support, diagonal=1).nonzero().T
            records[r["id"]] = dict(n=used, energy=energy, a=single, counts=support,
                                    edges=edge.int(), b=pair[tuple(edge)], support=pair_support[tuple(edge)])
        del packed
        torch.cuda.empty_cache()
        path = attempt / f"{layer}.pt"
        torch.save(records, path)
        layers.append(checksum(path))
        print("scored", layer, round(time.monotonic()-start,2), flush=True)
    return layers


def execute(corpus, output, fallback, limit, smoke):
    manifest = [json.loads(line) for line in (corpus/"manifest.jsonl").read_text().splitlines()]
    require((corpus/"ready").read_text() == digest(corpus/"coverage.json"), "coverage changed")
    coverage = read(corpus/"coverage.json")
    require(coverage["manifest"] == digest(corpus/"manifest.jsonl"), "manifest changed")
    require(coverage["template"] == digest(MODEL/"chat_template.jinja") and
            coverage["tokenizer"] == digest(MODEL/"tokenizer.json"), "renderer changed")
    inventory = output.parent.parent / "inventory.json"
    for name, expected in read(inventory)["hashes"].items():
        require(digest(MODEL / name) == expected, name)
    groups = list(windows(manifest, limit))
    budget = 1000000 if "parent" in coverage else 2000000
    require(sum(r["scored"] for rows in groups for r in rows) == budget, "fit count")
    if smoke:
        fit = [r for rows in groups for r in rows]
        groups = [[min(fit,key=lambda r:r["tokens"]),max(fit,key=lambda r:r["tokens"])]]
    output.mkdir(exist_ok=True)
    config = dict(rev=revision(), corpus=digest(corpus/"coverage.json"), inventory=digest(inventory),
                  fallback=fallback, window=limit, smoke=smoke, target=digest(Path(arm_env.MODEL_PATH)/"config.json"),
                  scale=1.5, mask="all-keep", codebook="mul1")
    pin = output/"run.json"
    if not pin.exists():
        atomic(pin,config)
    require(read(pin) == config, "stale calibration")
    todo = []
    for i, rows in enumerate(groups):
        root = output/f"window-{i:03}"
        root.mkdir(exist_ok=True)
        if not completed(root,rows,digest(pin)):
            todo.append((root,rows))
    if not todo:
        print("all windows verified", flush=True)
        return
    log = Path(tempfile.mkdtemp(dir=output,prefix="session-"))
    with tempfile.TemporaryDirectory(dir=output) as workspace:
        scratch = Path(workspace)
        with server(log, scratch) as proc:
            for root, rows in todo:
                attempt = Path(tempfile.mkdtemp(dir=root, prefix="stats-"))
                require(shutil.disk_usage(output).free > 1.3*sum(r["tokens"] for r in rows)*830000,
                        "insufficient scratch")
                print("begin",root.name,len(rows),flush=True)
                with tempfile.TemporaryDirectory(dir=scratch) as work:
                    paths = capture(proc, scratch, corpus, rows, Path(work))
                    atomic(attempt/"capture.json",paths)
                    subprocess.run([sys.executable,__file__,"score",work,str(attempt),str(corpus),
                                    json.dumps([r["id"] for r in rows]), json.dumps(fallback)],check=True,
                                   env=dict(os.environ, PYTORCH_ALLOC_CONF="expandable_segments:True"))
                    hashes = read(attempt/"layers.json")
                    atomic(root/"complete.json",dict(pin=digest(pin),ids=[r["id"] for r in rows],
                           scored=sum(r["scored"] for r in rows),attempt=attempt.name,layers=hashes))
                    require(completed(root,rows,digest(pin)), "missing commit")
                    print("committed",root.name,flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "score":
        _, _, temp, folder, corpus, ids, fallback = sys.argv
        records = {r["id"]:r for r in map(json.loads,(Path(corpus)/"manifest.jsonl").read_text().splitlines())}
        result = score(Path(temp),Path(folder),[records[i] for i in json.loads(ids)],json.loads(fallback))
        atomic(Path(folder)/"layers.json",result)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("corpus",type=Path)
        parser.add_argument("output",type=Path)
        parser.add_argument("--fallback",type=int,nargs="*",default=[])
        parser.add_argument("--window",type=int,default=200000)
        parser.add_argument("--smoke",action="store_true")
        args = parser.parse_args()
        execute(args.corpus,args.output,args.fallback,args.window,args.smoke)
