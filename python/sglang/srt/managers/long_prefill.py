"""A layer-major prefill that shares the GPU with the other requests of a server that takes turns
(SGLANG_ENABLE_REQUEST_TURNS).

The scheduler admits the long prompt as usual, then keeps its batch here and runs the pass in slices. With other
requests to serve, the pass and the others get ``turn_seconds`` each in turn; alone, the pass runs on. Once only the
pass's final forward is left, the batch is launched like any other prefill."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Callable, Iterable, Optional, Set

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch


class LongPrefill:
    def __init__(
        self,
        batch: ScheduleBatch,
        turn_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        assert len(batch.reqs) == 1
        self.batch = batch
        self.req: Req = batch.reqs[0]
        self.turn_seconds = turn_seconds
        self._clock = clock
        # When the others' turn ends; None while the pass holds the GPU.
        self._others_until: Optional[float] = None
        # Queued requests that cannot start before this pass is over.
        self.held: Set[str] = set()
        self.num_pauses = 0

    def has_startable(self, waiting_queue: Iterable[Req]) -> bool:
        return any(req.rid not in self.held for req in waiting_queue)

    def is_others_turn(self, *, owes_steps: bool) -> bool:
        """``owes_steps``: some answering request has not had its step since the last prefill chunk."""
        if self._others_until is None:
            return False
        if owes_steps or self._clock() < self._others_until:
            return True
        self._others_until = None
        return False

    def start_others_turn(self) -> None:
        self._others_until = self._clock() + self.turn_seconds
        self.num_pauses += 1

    def end_others_turn(self) -> None:
        self._others_until = None

    def turn_deadline(self) -> float:
        """When a turn of the pass that starts now ends."""
        return self._clock() + self.turn_seconds

    def is_past(self, deadline: float) -> bool:
        return self._clock() >= deadline
