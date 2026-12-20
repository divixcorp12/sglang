"""Layer-major prefill: every chunk through a layer before the next layer."""

from __future__ import annotations

from typing import Any, Callable

from sglang.srt.layer_major.heartbeat import current_heartbeat
from sglang.srt.layer_major.protocols import ExpertResidency, LayerMajorModelAdapter
from sglang.srt.layer_major.state_store import StateStore


class LayerMajorPass:
    """One request's pass, which can stop between two chunks of a layer and go on later.

    ``advance`` runs chunks until the early layers are done or the caller wants to stop. Borrowed expert slots stay
    borrowed between two calls; ``pause`` gives them back and must run before any other forward does. ``finish`` runs
    the late layers. A call that raises has already released the pass."""

    def __init__(
        self,
        adapter: LayerMajorModelAdapter,
        residency: ExpertResidency,
        forward_batch: Any,
        schedule_batch: Any,
        store: StateStore,
    ):
        self.adapter = adapter
        self.residency = residency
        self.schedule_batch = schedule_batch
        self.store = store
        self._layer = 0
        self._chunk = 0
        self._borrowing = False
        self._residency_open = False
        self._layers_done = False
        self._released = False
        self.handle = adapter.begin_pass(forward_batch, schedule_batch, store)

    def advance(self, should_pause: Callable[[], bool] | None = None) -> bool:
        """Run at least one chunk; True once every early layer has run."""
        heartbeat = current_heartbeat()
        try:
            layers = self.adapter.layer_ids(self.handle)
            chunks = self.adapter.num_chunks(self.handle)
            resuming = not self._residency_open
            if resuming:
                self._borrowing = self._residency_open = True
                self.residency.begin(layers)
            while self._layer < len(layers):
                if self._chunk == 0 or resuming:
                    self.residency.make_resident(layers[self._layer])
                    resuming = False
                self.adapter.run_layer(self.handle, layers[self._layer], self._chunk, self.store)
                heartbeat.tick()
                self._chunk += 1
                if self._chunk == chunks:
                    self._layer, self._chunk = self._layer + 1, 0
                if self._layer < len(layers) and should_pause is not None and should_pause():
                    return False
            self._layers_done = True
            return True
        except BaseException as exc:
            self._release(failed=True, cause=exc)
            raise

    def pause(self) -> None:
        """Give the borrowed expert slots back so other forwards can run."""
        if not self._residency_open:
            return
        try:
            self._restore()
            self._residency_open = False
            self.residency.end()
        except BaseException as exc:
            self._release(failed=True, cause=exc)
            raise

    def finish(self) -> Any:
        assert self._layers_done, "finish() before every early layer has run"
        try:
            self._restore()
            output = self.adapter.finish_pass(self.handle, self.store)
        except BaseException as exc:
            self._release(failed=True, cause=exc)
            raise
        self._release(failed=False)
        return output

    def abandon(self) -> None:
        self._release(failed=True)

    def _restore(self) -> None:
        if self._borrowing:
            # Mark before calling: a failing restore() must not be retried by _release.
            self._borrowing = False
            self.residency.restore()

    def _release(self, *, failed: bool, cause: BaseException | None = None) -> None:
        """Run every cleanup step even if an earlier one raises. ``cause`` wins over an exception raised here."""
        if self._released:
            return
        self._released = True
        steps: list[Callable[[], None]] = []
        if self._borrowing:
            # Borrowed expert bytes must be back before anything else reads them, even on failure.
            steps.append(self.residency.restore)
        if self._residency_open:
            steps.append(self.residency.end)
        steps.append(lambda: self.adapter.release_pass(self.handle, self.store, failed=failed))
        self._borrowing = self._residency_open = False
        cleanup_exc: BaseException | None = None
        for step in steps:
            try:
                step()
            except BaseException as exc:
                cleanup_exc = cleanup_exc or exc
        if cause is None and cleanup_exc is not None:
            raise cleanup_exc


def run_pass(
    adapter: LayerMajorModelAdapter,
    residency: ExpertResidency,
    forward_batch: Any,
    schedule_batch: Any,
    store: StateStore,
) -> Any:
    layer_major_pass = LayerMajorPass(adapter, residency, forward_batch, schedule_batch, store)
    layer_major_pass.advance()
    return layer_major_pass.finish()
