"""load_dfly_draft on the released DFly2 checkpoint, on divix01.

The ledger is checked against source names and bytes read here straight from the
shard headers, never from the loader. The JSON evidence is printed and written to
a fresh directory whose path is printed as ``F220_ARTIFACT``.
"""

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

import sglang
from sglang.srt.speculative.dfly_components.dfly_config import (
    DFlySpec,
    check_against_target,
)
from sglang.srt.speculative.dfly_components.dfly_loader import load_dfly_draft
from sglang.test.test_utils import CustomTestCase

CHECKPOINT = Path("/mnt/nvme0/dsv41-1214/dfly2-b6")
SHARD_CHECKSUMS = Path("/mnt/nvme0/dsv41-1214/dfly2-b6.sha256")
TARGET = Path("/data/models/slang/nvfp4-work/cc-expert-prediction/dsv41-1214-target")
CONFIG_DIGEST_PREFIX = "0d533242"

NUM_SOURCE_TENSORS = 2392
SKIPPED = {f"model.layers.{layer}.ffn.gate.bias_vl" for layer in range(3)}
# Allocator peak above the level before the load.
DRAFT_LOAD_LIMIT_BYTES = 9_000_000_000

DENSE_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
PACKED_DTYPES = ("I8", "U8", "F8_E8M0")


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _shard_entries(shard: Path):
    """(name, stored dtype, shape, file offset, byte count) from the raw header."""
    with open(shard, "rb") as f:
        (header_size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_size))
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        offset = 8 + header_size + start
        yield name, entry["dtype"], tuple(entry["shape"]), offset, end - start


def _source_bytes(shard: Path, offset: int, size: int) -> torch.Tensor:
    with open(shard, "rb") as f:
        f.seek(offset)
        return torch.frombuffer(bytearray(f.read(size)), dtype=torch.uint8)


def _bytes_of(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _run_identity() -> dict:
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return {
        "commit": commit,
        "worktree": str(repo),
        "argv": sys.argv,
        "interpreter": sys.executable,
        "sglang_path": sglang.__file__,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "affinity": sorted(os.sched_getaffinity(0)),
    }


def _emit(name: str, record: dict) -> None:
    path = Path(tempfile.mkdtemp(prefix="f220-dfly-")) / name
    path.write_text(json.dumps({**_run_identity(), **record}, indent=1))
    print(path.read_text())
    print(f"F220_ARTIFACT {path}")


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestDFlyRealCheckpointLoad(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        assert CHECKPOINT.is_dir(), f"{CHECKPOINT} is not available"
        config_path = CHECKPOINT / "config.json"
        cls.config_digest = _sha256(config_path)
        cls.spec = DFlySpec.from_config(json.loads(config_path.read_text()))

        device = torch.device("cuda")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        free_before, total = torch.cuda.mem_get_info()
        cls.model = load_dfly_draft(str(CHECKPOINT), cls.spec, device)
        torch.cuda.synchronize()
        free_after, _ = torch.cuda.mem_get_info()
        cls.allocation = {
            "limit_bytes": DRAFT_LOAD_LIMIT_BYTES,
            "allocated_before_bytes": before,
            "peak_bytes": torch.cuda.max_memory_allocated() - before,
            "retained_bytes": torch.cuda.memory_allocated() - before,
            "device_free_delta_bytes": free_before - free_after,
            "device_total_bytes": total,
        }

    @classmethod
    def tearDownClass(cls):
        del cls.model
        torch.cuda.empty_cache()

    def test_load_stays_within_the_draft_envelope(self):
        _emit("draft_allocation.json", {"draft_allocation": self.allocation})

        self.assertLessEqual(self.allocation["peak_bytes"], DRAFT_LOAD_LIMIT_BYTES)

    def test_checkpoint_is_the_released_one(self):
        expected = {}
        for line in SHARD_CHECKSUMS.read_text().splitlines():
            if line.strip():
                digest, name = line.split(maxsplit=1)
                expected[os.path.basename(name.lstrip("*"))] = digest
        shards = sorted(CHECKPOINT.glob("*.safetensors"))
        actual = {shard.name: _sha256(shard) for shard in shards}
        _emit(
            "checkpoint_identity.json",
            {
                "checkpoint": str(CHECKPOINT),
                "config_sha256": self.config_digest,
                "shard_sha256": actual,
            },
        )

        self.assertTrue(
            self.config_digest.startswith(CONFIG_DIGEST_PREFIX), self.config_digest
        )
        self.assertTrue(shards)
        self.assertEqual(
            actual,
            {n: d for n, d in expected.items() if n.endswith(".safetensors")},
        )

    def test_drafter_fits_the_real_target(self):
        from sglang.srt.utils.hf_transformers.common import get_hf_text_config
        from sglang.srt.utils.hf_transformers.config import get_config

        config = get_config(str(TARGET), trust_remote_code=True)

        check_against_target(self.spec, get_hf_text_config(config))

    def test_ledger_names_every_source_tensor_and_places_its_bytes(self):
        sources = [
            (shard, *entry)
            for shard in sorted(CHECKPOINT.glob("*.safetensors"))
            for entry in _shard_entries(shard)
        ]
        ledger = self.model.load_ledger
        by_source = {entry.source: entry for entry in ledger}
        state = self.model.state_dict()
        loaded = [entry for entry in ledger if entry.disposition == "load"]
        skipped = sorted(e.source for e in ledger if e.disposition == "skip")

        self.assertEqual(len(sources), NUM_SOURCE_TENSORS)
        self.assertEqual(
            Counter(entry.source for entry in ledger),
            Counter(source[1] for source in sources),
        )
        self.assertEqual(skipped, sorted(SKIPPED))
        # Nothing in the model is left unfilled or filled twice.
        self.assertEqual({entry.destination for entry in loaded}, set(state))
        self.assertEqual(
            len({(entry.destination, entry.index) for entry in loaded}), len(loaded)
        )
        filled = Counter()
        mismatched = []
        for shard, name, dtype, shape, offset, size in sources:
            entry = by_source[name]
            if entry.disposition == "skip":
                continue
            placed = state[entry.destination]
            if entry.index is not None:
                placed = placed[entry.index]
            filled[entry.destination] += placed.numel()
            data = _source_bytes(shard, offset, size)
            if dtype in PACKED_DTYPES:
                same_type = placed.element_size() == 1
            else:
                stored = DENSE_DTYPES[dtype]
                target = torch.float32 if dtype == "F32" else torch.bfloat16
                same_type = placed.dtype == target
                if stored != target:
                    data = _bytes_of(data.view(stored).to(target))
            if not (
                same_type
                and placed.is_cuda
                and placed.numel() == math.prod(shape)
                and torch.equal(_bytes_of(placed), data)
            ):
                mismatched.append(name)
        _emit(
            "tensor_ledger.json",
            {
                "num_source_tensors": len(sources),
                "num_loaded": len(loaded),
                "skipped": skipped,
                "mismatched": mismatched,
                "ledger": [
                    [e.source, e.destination, e.index, e.disposition] for e in ledger
                ],
            },
        )

        self.assertEqual(mismatched, [])
        self.assertEqual(filled, {key: value.numel() for key, value in state.items()})


if __name__ == "__main__":
    unittest.main()
