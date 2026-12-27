"""The experimental DFLY arm, derived from the production recipe without changing it (arm_env.py is read only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import msgspec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arm_env  # noqa: E402
import run_locks  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
DISK_LOCK = "/data/models/slang/nvfp4-work/rowimg-disk.lock"
HOT_CACHE_ENV = "SGLANG_EXPERT_STREAM_HOT_GPU_MB"
DRAFT_CPU_ENV = "SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS"
DRAFT_RESIDENT_ENV = "SGLANG_EXPERT_STREAM_DRAFT_RESIDENT_PATH"
DSPARK_DRAFT_ENV = (DRAFT_CPU_ENV, DRAFT_RESIDENT_ENV)
CONFIDENCE_CUT_ENV = "SGLANG_DSPARK_CONFIDENCE_CUT"  # the switch, and the prefix of its settings
SPECULATIVE_FLAGS = ("--speculative-algorithm", "--speculative-draft-model-path")
PORT = 30061
DRAFT = "/mnt/nvme0/dsv41-1214/dfly2-b6"
# The starting size only, not yet measured: the startup calibration (on in prod_env) grows or trims from it once the
# drafter is loaded, and a launch that misses the KV pin is a failed launch.
HOT_GPU_MB = "6144"
# The hot cache refuses a layer holding fewer than twice its victim lanes. The drafter's 8.24 GiB of GPU experts
# (DSpark's draft holds 2.25) leaves about 550 slots, under the 640 that production's 8 lanes need over 40 layers.
VICTIM_LANES_ENV = "SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES"
DRAFT_ROUTES_ENV = "SGLANG_DEBUG_DFLY_DRAFT_ROUTES_PATH"
DRAFT_INPUTS_ENV = "SGLANG_DEBUG_DFLY_DRAFT_INPUTS_DIR"
CAPTURE_DIR_ENV = "SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_DIR"
PROBE_VERIFIES_ENV = "SGLANG_DEBUG_DSPARK_TRAINING_CAPTURE_PROBE_VERIFIES"


class Recipe(msgspec.Struct, frozen=True, kw_only=True):
    algorithm: str
    env: dict[str, str]
    argv: tuple[str, ...]


class LaunchRecord(msgspec.Struct, frozen=True, kw_only=True):
    algorithm: str
    commit: str
    command: tuple[str, ...]
    env: dict[str, str]
    model_path: str
    model_config_sha256: str
    draft_path: str
    draft_config_sha256: str
    hot_gpu_mb: str


class TensorHeader(msgspec.Struct, frozen=True, kw_only=True):
    dtype: str
    shape: tuple[int, ...]



def dfly_recipe(
    *,
    port: int = PORT,
    hot_gpu_mb: str | None = None,
    victim_lanes: str | None = None,
    draft_routes_path: str | None = None,
    draft_inputs_dir: str | None = None,
    expert_path: str | None = None,
    draft_resident_path: str | None = None,
) -> Recipe:
    """Production's recipe with the drafter swapped for DFly2 and the DSpark draft settings removed.

    ``draft_resident_path`` restores production's draft CPU experts, with this resident set in place of DSpark's; the
    drafter is then about as small on the GPU as DSpark's, so the hot cache starts at production's size.
    """
    if draft_resident_path is not None and expert_path is None:
        raise ValueError("draft_resident_path needs expert_path: only EXL3 draft experts run on the CPU")
    argv = _without_speculative(_private_argv(port=port))
    production = arm_env.prod_env()
    env = {
        key: value
        for key, value in production.items()
        if not key.startswith("SGLANG_DSPARK_") and key not in DSPARK_DRAFT_ENV
    }
    if hot_gpu_mb is not None:
        env[HOT_CACHE_ENV] = hot_gpu_mb
    elif draft_resident_path is None:
        env[HOT_CACHE_ENV] = HOT_GPU_MB
    if victim_lanes is not None:
        env[VICTIM_LANES_ENV] = victim_lanes
    if draft_routes_path is not None:
        env[DRAFT_ROUTES_ENV] = draft_routes_path
    if draft_inputs_dir is not None:
        env[DRAFT_INPUTS_ENV] = draft_inputs_dir
    if draft_resident_path is not None:
        env |= {DRAFT_CPU_ENV: production[DRAFT_CPU_ENV], DRAFT_RESIDENT_ENV: draft_resident_path}
    draft_flags = ["--speculative-algorithm", "DFLY", "--speculative-draft-model-path", DRAFT]
    if expert_path is not None:
        draft_flags += ["--speculative-dfly-expert-path", expert_path]
    return Recipe(algorithm="DFLY", env=env, argv=(*argv, *draft_flags))


def dspark_recipe(
    *,
    port: int = PORT,
    block_size: int | None = None,
    gpu_draft_path: str | None = None,
    hot_gpu_mb: str | None = None,
    victim_lanes: str | None = None,
    confidence_cut: bool = True,
    capture_dir: str | None = None,
    capture_probe_verifies: int | None = None,
    draft_path: str | None = None,
) -> Recipe:
    """Production's recipe on a private port.

    ``gpu_draft_path`` serves another draft with all its experts on the GPU: only EXL3 draft experts run on the CPU,
    and the drafter then leaves the hot cache about as little room as DFly's released one does. ``draft_path`` serves
    a draft stored like production's, with every other setting unchanged.
    """
    if capture_probe_verifies is not None and capture_dir is None:
        raise ValueError("capture_probe_verifies needs capture_dir")
    if draft_path is not None and gpu_draft_path is not None:
        raise ValueError("draft_path and gpu_draft_path both name the draft; give one")
    argv = _private_argv(port=port)
    env = dict(arm_env.prod_env())
    if block_size is not None:
        argv[argv.index("--speculative-dspark-block-size") + 1] = str(block_size)
    if draft_path is not None:
        argv[argv.index("--speculative-draft-model-path") + 1] = draft_path
    if gpu_draft_path is not None:
        argv[argv.index("--speculative-draft-model-path") + 1] = gpu_draft_path
        env = {key: value for key, value in env.items() if key not in DSPARK_DRAFT_ENV} | {HOT_CACHE_ENV: HOT_GPU_MB}
    if hot_gpu_mb is not None:
        env[HOT_CACHE_ENV] = hot_gpu_mb
    if victim_lanes is not None:
        env[VICTIM_LANES_ENV] = victim_lanes
    if not confidence_cut:
        # Every verify then checks the whole block, so the acceptance counters measure the drafter alone.
        env = {key: value for key, value in env.items() if not key.startswith(CONFIDENCE_CUT_ENV)}
    if capture_dir is not None:
        env[CAPTURE_DIR_ENV] = capture_dir
    if capture_probe_verifies is not None:
        env[PROBE_VERIFIES_ENV] = str(capture_probe_verifies)
    return Recipe(algorithm="DSPARK", env=env, argv=tuple(argv))


def _private_argv(*, port: int) -> list[str]:
    if port == arm_env.PROD_PORT:
        raise ValueError(f"port {port} is production's; an experimental arm takes a private one")
    return msgspec.structs.replace(arm_env.ServerArgs.prod(), port=port, host="127.0.0.1").argv()


def _without_speculative(argv: list[str]) -> list[str]:
    kept: list[str] = []
    words = iter(argv)
    for word in words:
        if word in SPECULATIVE_FLAGS or word.startswith("--speculative-dspark-"):
            next(words)
        else:
            kept.append(word)
    return kept


def _tensor_headers(draft_dir: str) -> dict[str, TensorHeader]:
    """Name, dtype and shape of every tensor in the directory's safetensors files, whichever shard holds it."""
    shards = sorted(Path(draft_dir).glob("*.safetensors"))
    if not shards:
        raise ValueError(f"no safetensors files in {draft_dir}")
    headers = {}
    for shard in shards:
        with open(shard, "rb") as file:
            (length,) = struct.unpack("<Q", file.read(8))
            entries = json.loads(file.read(length))
        entries.pop("__metadata__", None)
        for name, entry in entries.items():
            headers[name] = TensorHeader(dtype=entry["dtype"], shape=tuple(entry["shape"]))
    return headers


def _header_differences(*, draft_dir: str, reference_dir: str) -> list[str]:
    draft, reference = _tensor_headers(draft_dir), _tensor_headers(reference_dir)
    differences = [f"missing {name}" for name in sorted(reference.keys() - draft.keys())]
    differences += [f"unexpected {name}" for name in sorted(draft.keys() - reference.keys())]
    for name in sorted(reference.keys() & draft.keys()):
        got, wanted = draft[name], reference[name]
        if got != wanted:
            differences.append(f"{name} is {got.dtype} {list(got.shape)}, not {wanted.dtype} {list(wanted.shape)}")
    return differences



def _config_sha256(model_dir: str) -> str:
    return hashlib.sha256((Path(model_dir) / "config.json").read_bytes()).hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout.strip()


def launch_record(*, recipe: Recipe) -> LaunchRecord:
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise SystemExit(f"REFUSE: tracked changes in {REPO}:\n{dirty}")
    draft = recipe.argv[recipe.argv.index("--speculative-draft-model-path") + 1]
    return LaunchRecord(
        algorithm=recipe.algorithm,
        commit=_git("rev-parse", "HEAD"),
        command=("taskset", "-c", arm_env.SERVER_CORES, *recipe.argv),
        env=recipe.env,
        model_path=arm_env.MODEL_PATH,
        model_config_sha256=_config_sha256(arm_env.MODEL_PATH),
        draft_path=draft,
        draft_config_sha256=_config_sha256(draft),
        hot_gpu_mb=recipe.env[HOT_CACHE_ENV],
    )


def serve(*, recipe: Recipe, run_dir: Path) -> int:
    """Run the arm's server in the foreground, holding both run locks for as long as it lives."""
    disk_lock = run_locks.take(DISK_LOCK)
    gpu_lock = run_locks.take(arm_env.GPU_LOCK)
    busy = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if busy:
        raise SystemExit(f"REFUSE: the GPU has compute processes: {busy}")
    record = launch_record(recipe=recipe)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "launch.json").write_bytes(msgspec.json.encode(record))
    env = {key: value for key, value in os.environ.items() if not key.startswith("SGLANG_")}
    env.update(recipe.env, PYTHONPATH=str(REPO / "python"))
    with disk_lock, gpu_lock, open(run_dir / "server.log", "wb") as log:
        return subprocess.call(record.command, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve one isolated arm (owner-started).")
    parser.add_argument("algorithm", choices=("DFLY", "DSPARK"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--dspark-block-size", type=int, help="DSPARK only; draft tokens a block, default production's")
    parser.add_argument(
        "--dspark-draft-path",
        help="DSPARK only; serve this draft directory, its tensors like production's, with production's settings",
    )
    parser.add_argument(
        "--dspark-gpu-draft-path",
        help="DSPARK only; serve this draft directory with all its experts on the GPU (no draft CPU experts)",
    )
    parser.add_argument(
        "--no-confidence-cut", action="store_true", help="DSPARK only; verify every draft token of every block"
    )
    parser.add_argument("--capture-dir", help="DSPARK only; record drafter training data into this directory")
    parser.add_argument(
        "--capture-probe-verifies",
        type=int,
        help="with --capture-dir; also record full step logits for this many verifies of each session",
    )
    parser.add_argument(
        "--hot-gpu-mb",
        help=f"default {HOT_GPU_MB} for a draft held wholly on the GPU (DFLY without --draft-resident-path, "
        "--dspark-gpu-draft-path), production's otherwise",
    )
    parser.add_argument("--victim-lanes", help="fewer than production's lowers the hot cache's floor")
    parser.add_argument("--draft-routes-path", help="DFLY only; append the draft's routed expert ids to this file")
    parser.add_argument(
        "--draft-inputs-dir", help="DFLY only; append the draft layers' input rows and expert ids to files here"
    )
    parser.add_argument("--expert-path", help="DFLY only; directory of the draft experts converted to EXL3")
    parser.add_argument(
        "--draft-resident-path",
        help="DFLY only, with --expert-path; keep this file's draft experts on the GPU and run the others on the CPU",
    )
    args = parser.parse_args()
    if args.algorithm == "DFLY" and args.capture_dir is not None:
        parser.error("--capture-dir is DSPARK only")
    if args.capture_probe_verifies is not None:
        if args.capture_dir is None:
            parser.error("--capture-probe-verifies needs --capture-dir (DSPARK only)")
        if args.capture_probe_verifies < 1:
            parser.error("--capture-probe-verifies must be a positive integer")
    draft_path = args.dspark_draft_path
    if draft_path is not None:
        if args.algorithm == "DFLY":
            parser.error("--dspark-draft-path is DSPARK only")
        if args.dspark_gpu_draft_path is not None:
            parser.error("--dspark-draft-path and --dspark-gpu-draft-path both name the draft; give one")
        # The server starts in REPO, so a relative path would be compared here and served from somewhere else.
        draft_path = os.path.abspath(draft_path)
        try:
            differences = _header_differences(draft_dir=draft_path, reference_dir=arm_env.DSPARK_DRAFT)
        except (OSError, ValueError, KeyError, struct.error) as error:
            parser.error(f"--dspark-draft-path: cannot read the safetensors headers: {error}")
        if differences:
            parser.error(f"--dspark-draft-path: not a draft like {arm_env.DSPARK_DRAFT}: {'; '.join(differences)}")
    if args.algorithm == "DFLY":
        recipe = dfly_recipe(
            port=args.port,
            hot_gpu_mb=args.hot_gpu_mb,
            victim_lanes=args.victim_lanes,
            draft_routes_path=args.draft_routes_path,
            draft_inputs_dir=args.draft_inputs_dir,
            expert_path=args.expert_path,
            draft_resident_path=args.draft_resident_path,
        )
    else:
        recipe = dspark_recipe(
            port=args.port,
            block_size=args.dspark_block_size,
            gpu_draft_path=args.dspark_gpu_draft_path,
            hot_gpu_mb=args.hot_gpu_mb,
            victim_lanes=args.victim_lanes,
            confidence_cut=not args.no_confidence_cut,
            capture_dir=args.capture_dir,
            capture_probe_verifies=args.capture_probe_verifies,
            draft_path=draft_path,
        )
    return serve(recipe=recipe, run_dir=args.run_dir)


if __name__ == "__main__":
    raise SystemExit(main())


