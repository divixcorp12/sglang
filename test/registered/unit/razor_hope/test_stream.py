import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/dsv41"))
from razor_stream import atomic, completed, windows


def record(i):
    return dict(id=str(i), tokens=100, scored=90, family=str(i), split="ABC"[i%3])


def test_no_overlap():
    rows = [record(i) for i in range(5)]
    assert list(map(len, windows(rows, 210))) == [2, 2, 1]
    with pytest.raises(ValueError, match="duplicate"):
        list(windows(rows + rows, 210))
    rows[1]["family"] = "0"
    with pytest.raises(ValueError, match="cross-fold"):
        list(windows(rows, 210))


def test_resume_verifies_every_shard(tmp_path):
    rows = [record(0)]
    layer = tmp_path / "attempt"
    layer.mkdir()
    for i in range(40):
        (layer / f"{i}.pt").write_bytes(b"fixture")
    assert not completed(tmp_path, rows, "pin")
    marker = tmp_path / "complete.json"
    atomic(marker, dict(pin="pin", ids=["0"], scored=90, attempt="attempt",
                        layers=[hashlib.sha256(b"fixture").hexdigest()]*40))
    assert completed(tmp_path, rows, "pin")
    with pytest.raises(FileExistsError):
        atomic(marker, {})
    with pytest.raises(ValueError, match="identity"):
        completed(tmp_path, rows, "wrong")
    (layer / "39.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="corrupt"):
        completed(tmp_path, rows, "pin")
