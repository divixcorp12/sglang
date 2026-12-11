"""Builds the LD_PRELOAD counting shim and runs the threaded production-configuration scenario under it in a child
process (plan 2026-09-29-hotpath-zero-overhead Tasks 3 and 12). ``run_child`` returns per-thread counts over
``requests`` steps posted after ``warmup`` steps (the window is armed only around the measured steps), and how many
threads the shim recognized per role (``threads``), so that a count of zero can be told apart from a shim that never
saw the thread.

Each step posts one request on row 0 whose first lane is the previous step's miss, now resident (a hit the copy engine
takes: a kHitCopy lane and a copy job) and whose second lane is a new miss (read into a staging slot, kMissGpu). The
copy job's mark is released by that step, one mark at a time, after the request was served; the step then waits until
the copy thread retired it and CopyDone is published. The window therefore covers hits, misses with their victims and
map deltas, copy jobs and the copy thread's completions; the child reports how many of each it saw (``copy_jobs`` =
marks the copy thread recorded, ``copies_done`` = requests whose CopyDone the service published, ``posts``), and
``drive_clock_reads``: the clock reads the readers' drive load (host/drive_load.h) took over the window, the service
thread's only clock reads in the production build.

``service_spin_us`` and ``copy_spin_us`` are the two threads' idle spin budgets (``start_thread`` and
``enable_copy_engine``'s ``spin_us``). At -1, the default, neither thread ever sleeps, so their ``sleep`` and ``futex``
counts are 0 even across the Python-paced gaps between steps. With a small budget the gaps exceed it: the service
sleeps between polls and the copy thread sleeps on its doorbell, which the service's submit rings. What a zero cannot
rule out at all is listed in ``hotpath_shim.c``'s header comment."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

KINDS = ("malloc", "free", "mutex", "cond", "clock", "sleep", "futex")
THREADS = ("service", "copy")
SOURCE = Path(__file__).with_name("hotpath_shim.c")


def build(tmp_dir) -> Path:
    out = Path(tmp_dir) / "hotpath_shim.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-o", str(out), str(SOURCE), "-ldl", "-lpthread"], check=True)
    return out


CHILD = textwrap.dedent(
    """
    import ctypes, json, sys, time
    from pathlib import Path

    # Resolved from the global scope, not dlopen'd by path: a path load would succeed without LD_PRELOAD and count
    # nothing, because a library loaded after the host module does not interpose its calls.
    shim = ctypes.CDLL(None)
    if not hasattr(shim, "hotpath_shim_arm"):
        sys.exit("hotpath shim is not preloaded (LD_PRELOAD did not reach the child)")
    shim.hotpath_shim_count.restype = ctypes.c_long
    shim.hotpath_shim_threads.restype = ctypes.c_long

    from sglang.srt.layers.moe.ram_slot_map import LaneKind
    from sglang.test import hotpath_script as hp

    variant, requests, warmup, tmp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    service_spin_us, copy_spin_us = int(sys.argv[5]), int(sys.argv[6])
    s, page, host, sim, dst = hp.build_host(Path(tmp), variant=None if variant == "default" else variant,
                                            copy_spin_us=copy_spin_us)
    host.start_thread(fatal_wait_s=60.0, spin_us=service_spin_us)
    seen = {"posts": 0, "copies_done": 0}
    last = [None]

    def cold():
        mapping = host.mapping(0)
        return [e for e in range(hp.EXPERTS) if mapping[e] < 0]

    def post(lanes, **kw):
        seen["posts"] += 1
        return sim.post(0, lanes, **kw)

    def serve(req):
        assert sim.wait_served(req, 10.0), "request not served"
        return any(kind == LaneKind.HIT_COPY for kind in req.kinds)

    def step(i):
        free = cold()
        miss = min(free, key=lambda e: (e - (last[0] or 0)) %% hp.EXPERTS)
        lanes = [miss] if last[0] is None else [last[0], miss]
        req = post(lanes, dst=[0, 1][: len(lanes)], captured=True)
        copying = serve(req)
        if copying:
            host.copy_engine_release(1)  # this step's mark, and only it
            assert host.copy_engine_idle(5.0), "the copy thread did not retire the job"
            assert sim.copy_wait(req, 5.0), "CopyDone was not published"
            seen["copies_done"] += sim.copy_done(req) == req.gen
        assert sim.wait_handled(req, 10.0)
        last[0] = miss

    for i in range(warmup):
        step(i)
    for key in seen:
        seen[key] = 0
    marked = host.copy_engine_marked()
    drive_clock = host.drive_load()["clock_reads"]
    shim.hotpath_shim_reset()
    shim.hotpath_shim_arm(1)
    for i in range(warmup, warmup + requests):
        step(i)
    shim.hotpath_shim_arm(0)
    seen["copy_jobs"] = host.copy_engine_marked() - marked
    seen["drive_clock_reads"] = host.drive_load()["clock_reads"] - drive_clock
    counts = {name: {kind: shim.hotpath_shim_count(th, k) for k, kind in enumerate(%r)}
              for th, name in enumerate(%r)}
    threads = {name: shim.hotpath_shim_threads(th) for th, name in enumerate(%r)}
    host.stop()
    print("HOTPATH-COUNTS " + json.dumps({**counts, "threads": threads, "requests": requests, **seen}))
    """
    % (KINDS, THREADS, THREADS)
)


def run_child(shim: Path, *, variant: str = "default", requests: int = 200, warmup: int = 50, tmp,
              service_spin_us: int = -1, copy_spin_us: int = -1) -> dict:
    from sglang.test.expert_stream_ram_miss_fixtures import spawn_child

    # spawn_child warms the modules in this process, which has no preload: only the child gets the shim.
    proc = spawn_child(CHILD, variant, requests, warmup, tmp, service_spin_us, copy_spin_us, timeout_s=600,
                       variant=None if variant == "default" else variant, env=dict(os.environ, LD_PRELOAD=str(shim)))
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("HOTPATH-COUNTS ")), None)
    assert proc.returncode == 0 and line, proc.stdout[-4000:] + proc.stderr[-4000:]
    return json.loads(line.split(" ", 1)[1])


# ---- Call-site capture (HOTPATH_SHIM_STACKS; the record format is hotpath_shim.c's dump_stacks) ----


def read_stacks(path) -> tuple[list[dict], list[tuple[int, int, int, str]]]:
    """The records ({"thread", "kind", "seq", "frames"}) and the maps ((start, end, file offset, path) of each
    file-backed mapping) of one HOTPATH_SHIM_STACKS dump."""
    records, maps = [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("S "):
            f = line.split()
            depth = int(f[4])
            records.append({"thread": THREADS[int(f[1])], "kind": KINDS[int(f[2])], "seq": int(f[3]),
                            "frames": [int(a, 16) for a in f[5:5 + depth]]})
        elif line.startswith("M "):
            f = line[2:].split(maxsplit=5)
            if len(f) == 6 and f[5].startswith("/"):
                lo, hi = (int(x, 16) for x in f[0].split("-"))
                maps.append((lo, hi, int(f[2], 16), f[5]))
    return records, maps


class Symbolizer:
    """Address -> "module!symbol+0xoff" from a dump's maps, the modules' PT_LOAD segments (readelf) and their symbol
    tables (nm, then nm -D for a stripped module such as libcuda); "module+0xoff" when no symbol precedes it."""

    def __init__(self, maps):
        self.maps = sorted(maps)
        self._loads, self._syms = {}, {}

    def _segments(self, path):
        if path not in self._loads:
            out = subprocess.run(["readelf", "-lW", path], capture_output=True, text=True).stdout
            segs = []
            for line in out.splitlines():
                f = line.split()
                if f and f[0] == "LOAD":
                    segs.append((int(f[1], 16), int(f[2], 16), int(f[4], 16)))  # offset, vaddr, filesz
            self._loads[path] = segs
        return self._loads[path]

    def _symbols(self, path):
        if path not in self._syms:
            syms = {}
            for extra in ([], ["-D"]):
                out = subprocess.run(["nm", "-n", "-C", "--defined-only", *extra, path], capture_output=True,
                                     text=True).stdout
                for line in out.splitlines():
                    f = line.split(maxsplit=2)
                    if len(f) == 3 and f[1] in "tTwWiu":
                        syms.setdefault(int(f[0], 16), f[2])
            self._syms[path] = sorted(syms.items())
        return self._syms[path]

    def __call__(self, addr: int) -> str:
        for lo, hi, off, path in self.maps:
            if lo <= addr < hi:
                break
        else:
            return hex(addr)
        file_off = addr - lo + off
        vaddr = file_off
        for seg_off, seg_vaddr, filesz in self._segments(path):
            if seg_off <= file_off < seg_off + filesz:
                vaddr = file_off - seg_off + seg_vaddr
                break
        name = os.path.basename(path)
        syms = self._symbols(path)
        # A return address points past its call: look up the byte before it.
        lo_i, hi_i = 0, len(syms)
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if syms[mid][0] <= vaddr - 1:
                lo_i = mid + 1
            else:
                hi_i = mid
        if lo_i == 0:
            return f"{name}+{vaddr:#x}"
        base, sym = syms[lo_i - 1]
        return f"{name}!{sym}+{vaddr - base:#x}"
