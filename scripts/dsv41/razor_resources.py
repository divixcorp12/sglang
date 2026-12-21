"""Monitor an isolated pilot process group and the whole GPU."""
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager

import psutil


@contextmanager
def monitor(root, process):
    done = threading.Event()
    samples = []

    def observe():
        with (root / "resources.jsonl").open("x") as stream:
            while not done.is_set():
                used, free = map(int, subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"]
                ).decode().split(","))
                rss = reads = writes = locked = 0
                for child in psutil.process_iter():
                    try:
                        if os.getpgid(child.pid) != process.pid:
                            continue
                        rss += child.memory_info().rss
                        counters = child.io_counters()
                        reads += counters.read_bytes
                        writes += counters.write_bytes
                        with open(f"/proc/{child.pid}/status") as status:
                            locked += sum(int(line.split()[1])*1024 for line in status if line.startswith("VmLck:"))
                    except (psutil.Error, OSError):
                        continue
                sample = dict(time=time.time(), used_mib=used, free_mib=free, rss=rss,
                              read_bytes=reads, write_bytes=writes, locked=locked)
                print(json.dumps(sample), file=stream, flush=True)
                samples.append(sample)
                done.wait(.5)

    worker = threading.Thread(target=observe, daemon=True)
    worker.start()
    try:
        yield
        if not worker.is_alive() or not samples:
            raise RuntimeError("resource sampling failed")
    finally:
        done.set()
        worker.join()
        if samples:
            summary = {k: max(s[k] for s in samples) for k in samples[0] if k not in ("time", "free_mib")}
            summary.update(min_free_mib=min(s["free_mib"] for s in samples), samples=len(samples))
            (root / "resources.json").write_text(json.dumps(summary, indent=2))
