"""DSPARK training capture: device reductions, host staging and the session writer thread."""

import hashlib
import json
import queue
import shutil
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import msgspec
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

SESSION_SCHEMA_VERSION = 1


class CaptureConfig(msgspec.Struct, frozen=True, kw_only=True):
    """What the recorder needs to know about the launch; window is in rows, block_size in drafts."""

    window: int
    block_size: int
    target_top_k: int
    draft_top_k: int
    target_layer_ids: tuple[int, ...]
    values_per_layer: int
    target_path: str
    target_config_sha256: str
    draft_path: str
    draft_config_sha256: str
    server_commit: str


class _OpenSession(msgspec.Struct, kw_only=True):
    req: Any
    prompt_len: int
    # Staged prefill reads not yet handed to the writer.
    prefill: list[StagedTensors] = []
    num_prompt_rows: int = 0
    num_rows: int = 0
    num_generated_tokens: int = 0
    num_verifies: int = 0
    verifies_without_draft_probs: int = 0
    # Set by the finish notice; the session closes once no verify of it is launched.
    finish_reason: Optional[dict] = None
    response_len: int = 0


class TrainingCaptureRecorder:
    """Turns the DSPARK worker's per-step calls into one published session per request.

    A captured step holds exactly one request. The take_* calls only queue device work;
    settle_verify and finish_request do host work only.
    """

    def __init__(
        self, *, config: CaptureConfig, writer: SessionWriter, staging: StagingPool
    ):
        self._config = config
        self._writer = writer
        self._staging = staging
        self._values_per_row = len(config.target_layer_ids) * config.values_per_layer
        self._columns = config.block_size + 1
        self._sessions: dict[str, _OpenSession] = {}
        # The session and chunk end of the prefill step being run.
        self._prefill: Optional[tuple[_OpenSession, int]] = None
        # Reductions of the decode step being run, until take_verify stages them.
        self._step: dict[str, torch.Tensor] = {}
        # One entry per launched verify, oldest first; None for an unrecorded step.
        self._launched: deque[Optional[tuple[_OpenSession, StagedTensors]]] = deque()

    def begin_prefill(
        self, *, reqs, sampling_info, has_grammar, prefix_lens, extend_lens
    ):
        req = self._only_request(reqs)
        session = self._session_at_prefill(
            req=req, sampling_info=sampling_info, has_grammar=has_grammar
        )
        self._prefill = (session, prefix_lens[0] + extend_lens[0])

    def wrap_target_sample(self, sample: Callable) -> Callable:
        """sample, but reading the first token's raw logits before it overwrites them."""

        def captured_sample(logits_output, forward_batch):
            prefill = self._prefill
            if prefill is None or prefill[1] < prefill[0].prompt_len:
                return sample(logits_output, forward_batch)
            reductions = reduce_target_logits(
                logits=logits_output.next_token_logits[-1:],
                top_k=self._config.target_top_k,
            )
            token_ids = sample(logits_output, forward_batch)
            prefill[0].prefill.append(
                self._staging.stage({**reductions, "generated_tokens": token_ids[-1:]})
            )
            return token_ids

        return captured_sample

    def take_prefill_rows(
        self, *, hidden_states, positions, target_hidden_is_projected
    ):
        if self._prefill is None:
            return
        session, chunk_end = self._prefill
        self._prefill = None
        if target_hidden_is_projected:
            raise ValueError("training capture cannot store projected target features")
        self._check_row_width(hidden_states)
        window_start = session.prompt_len - self._config.window
        if chunk_end <= window_start:
            return
        # The injector drops the padded rows past the positions too.
        num_rows = positions.shape[0]
        first = max(num_rows - self._config.window, 0)
        session.prefill.append(
            self._staging.stage(
                {
                    "features": hidden_states[first:num_rows],
                    "positions": positions[first:],
                }
            )
        )

    def take_draft_probs(self, *, reqs, sampling_info, has_grammar, corrected_logits):
        if self._only_request(reqs).rid not in self._sessions:
            return
        self._step.update(
            reduce_draft_probs(
                corrected_logits=corrected_logits, top_k=self._config.draft_top_k
            )
        )

    def take_target_logits(
        self, *, reqs, sampling_info, has_grammar, next_token_logits
    ):
        if self._only_request(reqs).rid not in self._sessions:
            return
        self._step.update(
            reduce_target_logits(
                logits=next_token_logits[: self._columns],
                top_k=self._config.target_top_k,
            )
        )

    def take_verify(
        self,
        *,
        reqs,
        hidden_states,
        verify_ids,
        prefix_lens,
        verify_lens,
        commit_lens,
        out_tokens,
        bonus_tokens,
    ):
        session = self._sessions.get(self._only_request(reqs).rid)
        step, self._step = self._step, {}
        if session is None:
            self._launched.append(None)
            return
        self._check_row_width(hidden_states)
        columns = self._columns
        tensors = {
            "features": hidden_states[:columns],
            "verify_ids": verify_ids.reshape(-1)[:columns],
            "anchor": prefix_lens[:1],
            "commit_len": commit_lens[:1],
            "out_tokens": out_tokens.reshape(-1)[:columns],
            "bonus": bonus_tokens[:1],
            **step,
        }
        if verify_lens is not None:
            tensors["width"] = verify_lens[:1]
        self._launched.append((session, self._staging.stage(tensors)))

    def settle_verify(self, *, num_correct_drafts_per_req):
        """Hand the oldest launched verify to the writer, keeping its committed rows only."""
        self._writer.raise_if_failed()
        entry = self._launched.popleft()
        if entry is None:
            return
        session, staged = entry
        arrays = staged.take()
        num_committed = int(arrays["commit_len"][0])
        num_correct = int(num_correct_drafts_per_req[0])
        if num_correct != num_committed - 1:
            raise RuntimeError(
                f"training capture: {num_correct} accepted drafts reported for "
                f"{session.req.rid}, but the verify committed {num_committed} tokens"
            )
        self._drain_prefill(session)
        self._append_verify(
            session=session, arrays=arrays, num_committed=num_committed
        )
        if session.finish_reason is not None and not self._has_launched(session):
            self._close(session)

    def finish_request(self, *, rid: str):
        """Publish the request's session, after any verify of it still launched."""
        self._writer.raise_if_failed()
        session = self._sessions.get(rid)
        if session is None or session.finish_reason is not None:
            return
        req = session.req
        session.finish_reason = req.finished_reason.to_json()
        session.response_len = (
            len(req.output_ids) if req.finished_len is None else req.finished_len
        )
        if not self._has_launched(session):
            self._close(session)

    def _only_request(self, reqs):
        self._writer.raise_if_failed()
        if len(reqs) != 1:
            raise RuntimeError(
                f"training capture needs one request per engine step, got {len(reqs)}"
            )
        return reqs[0]

    def _session_at_prefill(
        self, *, req, sampling_info, has_grammar
    ) -> _OpenSession:
        """The request's open session, opened at its first prefill chunk."""
        session = self._sessions.get(req.rid)
        if session is None:
            self._writer.open_session(session_id=req.rid)
            session = _OpenSession(req=req, prompt_len=len(req.origin_input_ids))
            self._sessions[req.rid] = session
        return session

    def _check_row_width(self, hidden_states: torch.Tensor):
        if hidden_states.shape[-1] != self._values_per_row:
            raise ValueError(
                f"feature rows must hold {self._values_per_row} values, "
                f"got {hidden_states.shape[-1]}"
            )

    def _has_launched(self, session: _OpenSession) -> bool:
        return any(
            entry is not None and entry[0] is session for entry in self._launched
        )

    def _drain_prefill(self, session: _OpenSession):
        for staged in session.prefill:
            arrays = staged.take()
            if "positions" in arrays:
                self._append_prompt_rows(session=session, arrays=arrays)
            else:
                self._append_first_token(session=session, arrays=arrays)
        session.prefill = []

    def _append_prompt_rows(self, *, session: _OpenSession, arrays):
        positions = arrays["positions"].astype(np.int32)
        kept = positions >= session.prompt_len - self._config.window
        prompt_ids = session.req.origin_input_ids
        self._writer.append(
            session_id=session.req.rid,
            arrays={
                "features.bf16": arrays["features"][kept],
                "positions.i32": positions[kept],
                "tokens.i32": np.array(
                    [prompt_ids[position] for position in positions[kept]],
                    dtype=np.int32,
                ),
            },
        )
        num_kept = int(kept.sum())
        session.num_prompt_rows += num_kept
        session.num_rows += num_kept

    def _append_first_token(self, *, session: _OpenSession, arrays):
        self._writer.append(
            session_id=session.req.rid,
            arrays={
                "generated_tokens.i32": arrays["generated_tokens"].astype(np.int32),
                "target_topk_ids.i32": arrays["target_topk_ids"],
                "target_topk_logits.f32": arrays["target_topk_logits"],
                "target_logsumexp.f32": arrays["target_logsumexp"],
            },
        )
        session.num_generated_tokens += 1

    def _append_verify(self, *, session: _OpenSession, arrays, num_committed: int):
        block, draft_k = self._config.block_size, self._config.draft_top_k
        anchor = int(arrays["anchor"][0])
        verify_ids = arrays["verify_ids"].astype(np.int32)
        has_probs = "draft_topk_ids" in arrays
        if has_probs:
            draft_ids = arrays["draft_topk_ids"]
            draft_probs = arrays["draft_topk_probs"]
        else:
            draft_ids = np.full((1, block, draft_k), -1, dtype=np.int32)
            draft_probs = np.zeros((1, block, draft_k), dtype=np.float32)
        width = arrays["width"] if "width" in arrays else np.array([self._columns])
        rows = slice(num_committed)
        self._writer.append(
            session_id=session.req.rid,
            arrays={
                "features.bf16": arrays["features"][rows],
                "positions.i32": np.arange(
                    anchor, anchor + num_committed, dtype=np.int32
                ),
                "tokens.i32": verify_ids[rows],
                "generated_tokens.i32": arrays["out_tokens"][rows].astype(np.int32),
                "target_topk_ids.i32": arrays["target_topk_ids"][rows],
                "target_topk_logits.f32": arrays["target_topk_logits"][rows],
                "target_logsumexp.f32": arrays["target_logsumexp"][rows],
                "verify_anchor_positions.i32": np.array([anchor], dtype=np.int32),
                "verify_widths.i32": width.astype(np.int32),
                "verify_num_correct_drafts.i32": np.array(
                    [num_committed - 1], dtype=np.int32
                ),
                "verify_bonus_tokens.i32": arrays["bonus"].astype(np.int32),
                "verify_draft_probs_present.u8": np.array([has_probs], dtype=np.uint8),
                "verify_proposed_tokens.i32": verify_ids[1:],
                "draft_topk_ids.i32": draft_ids,
                "draft_topk_probs.f32": draft_probs,
            },
        )
        session.num_rows += num_committed
        session.num_generated_tokens += num_committed
        session.num_verifies += 1
        session.verifies_without_draft_probs += not has_probs

    def _close(self, session: _OpenSession):
        """Publish a finished session: the one place a finished request is judged."""
        self._drain_prefill(session)
        del self._sessions[session.req.rid]
        self._writer.publish(session_id=session.req.rid, meta=self._meta(session))

    def _meta(self, session: _OpenSession) -> dict:
        config = self._config
        window_rows = min(config.window, session.prompt_len)
        return msgspec.to_builtins(
            {
                "schema_version": SESSION_SCHEMA_VERSION,
                "session_id": session.req.rid,
                "num_rows": session.num_rows,
                "num_generated_tokens": session.num_generated_tokens,
                "num_verifies": session.num_verifies,
                "prompt_len": session.prompt_len,
                "response_len": session.response_len,
                "window": config.window,
                "window_rows_absent": window_rows - session.num_prompt_rows,
                "verifies_without_draft_probs": session.verifies_without_draft_probs,
                "block_size": config.block_size,
                "target_top_k": config.target_top_k,
                "draft_top_k": config.draft_top_k,
                "target_layer_ids": config.target_layer_ids,
                "values_per_layer": config.values_per_layer,
                "sampling": msgspec.structs.asdict(session.req.sampling_params),
                "finish_reason": session.finish_reason,
                "target_path": config.target_path,
                "target_config_sha256": config.target_config_sha256,
                "draft_path": config.draft_path,
                "draft_config_sha256": config.draft_config_sha256,
                "server_commit": config.server_commit,
            }
        )

