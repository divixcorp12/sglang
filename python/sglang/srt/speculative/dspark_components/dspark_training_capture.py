"""DSPARK training capture: the thread that writes, publishes and drops captured sessions."""

import hashlib
import json
import queue
import shutil
import threading
from pathlib import Path

import numpy as np

SESSION_ARRAY_DTYPES: dict[str, np.dtype] = {
    name: np.dtype(dtype)
    for name, dtype in (
        ("features.bf16", "<u2"),
        ("positions.i32", "<i4"),
        ("tokens.i32", "<i4"),
        ("generated_tokens.i32", "<i4"),
        ("target_topk_ids.i32", "<i4"),
        ("target_topk_logits.f32", "<f4"),
        ("target_logsumexp.f32", "<f4"),
        ("verify_anchor_positions.i32", "<i4"),
        ("verify_widths.i32", "<i4"),
        ("verify_num_correct_drafts.i32", "<i4"),
        ("verify_bonus_tokens.i32", "<i4"),
        ("verify_draft_probs_present.u8", "|u1"),
        ("verify_proposed_tokens.i32", "<i4"),
        ("draft_topk_ids.i32", "<i4"),
        ("draft_topk_probs.f32", "<f4"),
    )
}


class _ArrayFile:
    def __init__(self):
        self.size = 0
        self.sha256 = hashlib.sha256()


class SessionWriter:
    """One daemon thread behind a bounded queue: a full queue blocks, nothing is dropped.

    Its first error stops all writing and is raised by every later call.
    """

    def __init__(self, *, capture_dir: str, queue_size: int):
        self._root = Path(capture_dir)
        for folder in ("partial", "sessions"):
            (self._root / folder).mkdir(parents=True, exist_ok=True)
        # Ids queued or written and not dropped: the disk lags behind the queue.
        self._session_ids: set[str] = set()
        # Owned by the writer thread.
        self._open_files: dict[str, dict[str, _ArrayFile]] = {}
        self._error: BaseException | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._thread = threading.Thread(
            target=self._run, name="dspark-capture-writer", daemon=True
        )
        self._thread.start()

    def open_session(self, *, session_id: str):
        self._put(self._open, session_id=session_id)
        self._session_ids.add(session_id)

    def append(self, *, session_id: str, arrays: dict[str, np.ndarray]):
        self.raise_if_failed()
        # Bytes are taken here, so the caller may reuse its buffers on return.
        chunks = {}
        for name, array in arrays.items():
            dtype = SESSION_ARRAY_DTYPES[name]
            if array.dtype.newbyteorder("<") != dtype:
                raise ValueError(f"{name} holds {dtype.str}, got {array.dtype.str}")
            chunks[name] = array.astype(dtype, copy=False).tobytes()
        self._put(self._append, session_id=session_id, chunks=chunks)

    def publish(self, *, session_id: str, meta: dict):
        self._put(self._publish, session_id=session_id, meta=dict(meta))

    def drop(self, *, session_id: str, reason: str):
        self._put(self._drop, session_id=session_id, reason=reason)
        self._session_ids.discard(session_id)

    def session_exists(self, *, session_id: str) -> bool:
        self.raise_if_failed()
        return session_id in self._session_ids or any(
            (self._root / folder / session_id).exists()
            for folder in ("partial", "sessions", "rejected")
        )

    def raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError(
                f"DSPARK training capture writer failed: {self._error}"
            ) from self._error

    def close(self):
        """Write what is queued and stop; open sessions stay under partial/."""
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()
        self.raise_if_failed()

    def _put(self, operation, **kwargs):
        self.raise_if_failed()
        if not self._thread.is_alive():
            raise RuntimeError("DSPARK training capture writer is closed")
        self._queue.put((operation, kwargs))

    def _run(self):
        while (item := self._queue.get()) is not None:
            # After an error, keep draining so that a blocked put wakes.
            if self._error is not None:
                continue
            operation, kwargs = item
            try:
                operation(**kwargs)
            except BaseException as error:
                self._error = error

    def _open(self, *, session_id: str):
        directory = self._root / "partial" / session_id
        directory.mkdir()
        for name in SESSION_ARRAY_DTYPES:
            (directory / name).touch()
        self._open_files[session_id] = {
            name: _ArrayFile() for name in SESSION_ARRAY_DTYPES
        }

    def _append(self, *, session_id: str, chunks: dict[str, bytes]):
        files = self._open_files[session_id]
        for name, chunk in chunks.items():
            with open(self._root / "partial" / session_id / name, "ab") as out:
                out.write(chunk)
            files[name].sha256.update(chunk)
            files[name].size += len(chunk)

    def _publish(self, *, session_id: str, meta: dict):
        directory = self._root / "partial" / session_id
        meta["files"] = {
            name: {"size": file.size, "sha256": file.sha256.hexdigest()}
            for name, file in self._open_files.pop(session_id).items()
        }
        (directory / "meta.json").write_text(json.dumps(meta))
        directory.rename(self._root / "sessions" / session_id)

    def _drop(self, *, session_id: str, reason: str):
        # Only a directory opened here: a leftover or unsafe id is not ours to delete.
        if self._open_files.pop(session_id, None) is not None:
            shutil.rmtree(self._root / "partial" / session_id)
        line = json.dumps({"session_id": session_id, "reason": reason})
        with open(self._root / "unrecorded.jsonl", "a") as log:
            log.write(line + "\n")
            log.flush()
