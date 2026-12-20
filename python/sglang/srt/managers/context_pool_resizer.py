"""Moves GPU memory between the expert hot cache and the context pool while serving
(SGLANG_DSV41_CONTEXT_POOL_MAX_TOKENS).

The pool rests at its startup size. It grows in steps when the active requests, and the queued ones that could start,
need more tokens; it returns once the smaller size has been enough for ``idle_seconds``. The scheduler asks
``next_size`` between steps and calls ``resize`` when no forward and no result is outstanding."""

from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from typing import TYPE_CHECKING, Callable, Collection, ContextManager, Iterable, Optional

import torch

from sglang.srt.layers.moe.hot_cache_loan import HotCacheLoan
from sglang.srt.layers.moe.hot_cache_vmm import HotCacheMapOutOfMemory
from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS
from sglang.srt.mem_cache.base_prefix_cache import EvictParams

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)


def context_pool_resizing_refusal(*, manager, draft_pools: Iterable, tp_size: int) -> Optional[str]:
    """Why this launch cannot resize its context pool, or None."""
    if manager is None or not manager.caches:
        reason = "there is no expert hot cache to take memory from"
    elif any(cache.vmm_backing is None for cache in manager.caches.values()):
        reason = "the expert hot cache is not resizable (SGLANG_EXPERT_STREAM_ENABLE_HOT_CALIBRATION)"
    elif any(any(getattr(pool, "compression_ratios", (1,))) for pool in draft_pools):
        reason = "the draft model keeps its own copy of the full context"
    elif tp_size > 1:
        reason = "ranks would resize at different steps under tensor parallelism"
    else:
        return None
    return f"SGLANG_DSV41_CONTEXT_POOL_MAX_TOKENS: {reason}"


class ContextPoolResizer:
    def __init__(
        self,
        *,
        allocator,
        tree_cache,
        loan: HotCacheLoan,
        step_tokens: int,
        idle_seconds: float,
        expert_stream: Callable[[], ContextManager] = nullcontext,
        clock: Callable[[], float] = time.monotonic,
    ):
        if step_tokens < allocator.page_size:
            raise ValueError(f"context pool step {step_tokens} is below one page ({allocator.page_size} tokens)")
        self._allocator = allocator
        self._pool = allocator.get_kvcache()
        self._tree_cache = tree_cache
        self._loan = loan
        self._step = step_tokens
        self._idle_seconds = idle_seconds
        self._expert_stream = expert_stream
        self._clock = clock
        self.rest_size = allocator.size_full
        self.max_size = self._pool.reserve_full_size
        # The last time the pool's size was needed.
        self._unneeded_since = clock()
        self._retry_at = 0.0

    @property
    def size(self) -> int:
        return self._allocator.size_full

    def tokens_needed(
        self, active: Iterable[Req], waiting: Iterable[Req], *, free_slots: int, held: Collection[str] = ()
    ) -> int:
        """Tokens the active requests may come to hold, and the queued ones that could join them, in queue order."""
        needed = sum(self._tokens_of(req) for req in active)
        for req in waiting:
            if req.rid in held:
                continue
            tokens = self._tokens_of(req)
            if free_slots <= 0 or needed + tokens > self.max_size:
                break
            needed += tokens
            free_slots -= 1
        return needed

    def _tokens_of(self, req: Req) -> int:
        # As PrefillAdder budgets a request, plus the partly filled page it ends on.
        left = max((req.sampling_params.max_new_tokens or 0) - len(req.output_ids), 0)
        return (
            len(req.origin_input_ids)
            + len(req.output_ids)
            + min(left, CLIP_MAX_NEW_TOKENS)
            + 2 * self._allocator.page_size
        )

    def next_size(self, needed: int) -> Optional[int]:
        """The size to move to now, or None to stay."""
        steps = -(-max(0, needed - self.rest_size) // self._step)
        target = min(self.rest_size + steps * self._step, self.max_size)
        target -= target % self._allocator.page_size
        now = self._clock()
        if target >= self.size:
            self._unneeded_since = now
        if now < self._retry_at:
            return None
        if target > self.size:
            return target
        if target < self.size:
            return target if now - self._unneeded_since >= self._idle_seconds else None
        # At rest, with slots an earlier regrow could not add.
        return target if target == self.rest_size and not self._loan.is_repaid else None

    def resize(self, target: int) -> bool:
        """Move to ``target``; True when the pool's size changed. On failure both sizes are as before, and the next
        try waits ``idle_seconds``."""
        start, size, slots = time.perf_counter(), self.size, self._loan.slots
        if target > size:
            moved = self._grow(target)
        elif target < size:
            moved = self._shrink(target)
        else:
            moved = False
            self._reclaim()
        if not moved:
            self._retry_at = self._clock() + self._idle_seconds
        logger.info(
            "Context pool: %d -> %d tokens (wanted %d), expert cache %d -> %d slots, %.0f ms",
            size,
            self.size,
            target,
            slots,
            self._loan.slots,
            (time.perf_counter() - start) * 1e3,
        )
        return moved

    def _reclaim(self) -> None:
        with self._expert_stream():
            self._loan.reclaim()

    def _grow(self, target: int) -> bool:
        with self._expert_stream():
            if not self._loan.lend(self._pool.bytes_to_back_full(target)):
                return False
        try:
            added = self._allocator.resize_full(target)
        except HotCacheMapOutOfMemory as error:
            logger.warning("Context pool: no memory for %d tokens (%s)", target, error)
            self._reclaim()
            return False
        self._loan.spend(added)
        return True

    def _shrink(self, target: int) -> bool:
        """Evict cached context until the tail is free. A tail page an active request holds stops the shrink."""
        while True:
            # Writes of a step that has ended may still be on their way to a page it freed.
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            added = self._allocator.resize_full(target)
            if added is not None:
                break
            shortfall = self.size - target - self._allocator.full_available_size()
            evicted = self._tree_cache.evict_for_alloc(EvictParams(num_tokens=max(shortfall, self._step)))
            if not evicted.num_tokens_evicted:
                return False
        self._loan.spend(added)
        self._reclaim()
        return True
