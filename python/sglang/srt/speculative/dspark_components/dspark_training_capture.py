"""DSPARK training capture: device reductions, host staging and the session writer thread."""

import hashlib
import json
import queue
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch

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


def reduce_target_logits(
    *, logits: torch.Tensor, top_k: int
) -> dict[str, torch.Tensor]:
    """Each row's top-K ids and logits and its full-vocabulary log-sum-exp, in new tensors."""
    logits = logits.float()
    top_logits, top_ids = torch.topk(logits, k=top_k, dim=-1)
    return {
        "target_topk_ids": top_ids.to(torch.int32),
        "target_topk_logits": top_logits,
        "target_logsumexp": torch.logsumexp(logits, dim=-1),
    }


def reduce_draft_probs(
    *, corrected_logits: torch.Tensor, top_k: int
) -> dict[str, torch.Tensor]:
    """Each draft position's top-K probabilities at temperature 1, in new tensors."""
    probs = torch.softmax(corrected_logits.float(), dim=-1)
    top_probs, top_ids = torch.topk(probs, k=top_k, dim=-1)
    return {
        "draft_topk_ids": top_ids.to(torch.int32),
        "draft_topk_probs": top_probs,
    }


class StagedTensors:
    """One entry's host copies, readable once its event has passed."""

    def __init__(
        self,
        *,
        views: dict[str, torch.Tensor],
        leases: list[tuple[list[torch.Tensor], torch.Tensor]],
        event: Optional[Any],
    ):
        self._views: Optional[dict[str, torch.Tensor]] = views
        self._leases = leases
        self._event = event

    def take(self) -> dict[str, np.ndarray]:
        """Wait for the copies, return arrays of the caller's own and free the buffers."""
        if self._views is None:
            raise RuntimeError("StagedTensors.take() was called twice")
        if self._event is not None:
            self._event.synchronize()
        arrays = {name: view.numpy().copy() for name, view in self._views.items()}
        for free, buffer in self._leases:
            free.append(buffer)
        self._views = None
        return arrays


class StagingPool:
    """Reusable host byte buffers, filled by non-blocking copies on the current stream.

    BF16 is staged as its uint16 bit patterns; the entry named "features" must be BF16.
    """

    def __init__(self, *, new_event: Optional[Callable[[], Any]] = None):
        self._new_event = new_event
        # Free buffers, keyed by whether they are pinned.
        self._free: dict[bool, list[torch.Tensor]] = {False: [], True: []}

    def stage(self, tensors: dict[str, torch.Tensor]) -> StagedTensors:
        features = tensors.get("features")
        if features is not None and features.dtype != torch.bfloat16:
            raise ValueError(f"feature rows must be BF16, got {features.dtype}")
        views = {}
        leases = []
        from_cuda = False
        for name, source in tensors.items():
            source = source.detach()
            if source.dtype == torch.bfloat16:
                source = source.view(torch.uint16)
            pinned = source.is_cuda
            from_cuda |= pinned
            free = self._free[pinned]
            num_bytes = source.numel() * source.element_size()
            buffer = self._lease(num_bytes=num_bytes, pinned=pinned)
            view = buffer[:num_bytes].view(source.dtype).view(source.shape)
            view.copy_(source, non_blocking=True)
            views[name] = view
            leases.append((free, buffer))
        # A CPU copy has finished on return, so only a CUDA source needs the default event.
        new_event = self._new_event or (torch.cuda.Event if from_cuda else None)
        event = None
        if new_event is not None:
            event = new_event()
            event.record()
        return StagedTensors(views=views, leases=leases, event=event)

    def _lease(self, *, num_bytes: int, pinned: bool) -> torch.Tensor:
        """The smallest free buffer that holds num_bytes, or a new one."""
        free = self._free[pinned]
        fits = [i for i, buffer in enumerate(free) if buffer.numel() >= num_bytes]
        if fits:
            return free.pop(min(fits, key=lambda i: free[i].numel()))
        return torch.empty(num_bytes, dtype=torch.uint8, pin_memory=pinned)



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
