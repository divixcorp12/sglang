"""GPU memory the expert hot cache gives up while serving and takes back later.

``lend`` retires slots until the memory asked for is free, ``reclaim`` adds slots back, never beyond the count at
construction (the count the decode graph was captured with). ``spare`` is the memory freed and not yet used by the
borrower, so the device's free memory outside the loan stays what it was. The caller is between forwards and on the
stream later forwards post on (hot_cache_retire.resize_hot_cache_live)."""

from __future__ import annotations

import logging
from typing import Callable, Dict, Mapping, Optional

from sglang.srt.layers.moe.hot_cache_calibration import plan_grow
from sglang.srt.layers.moe.hot_cache_retire import RetireRefused, resize_hot_cache_live

logger = logging.getLogger(__name__)


def plan_release(
    capacity: Mapping[int, int], nbytes: int, floor: int, released: Callable[[int, int], int]
) -> Optional[Dict[int, int]]:
    """Each layer's slots after giving up at least ``nbytes``, one slot at a time from the fullest layer (lowest layer
    id on ties), never below ``floor``; None when the layers cannot free that much. ``released(layer, keep)`` is the
    memory a layer frees when it keeps ``keep`` slots."""
    keep, freed = dict(capacity), 0
    while freed < nbytes:
        layer = max(keep, key=lambda l: (keep[l], -l))
        if keep[layer] <= floor:
            return None
        freed -= released(layer, keep[layer])
        keep[layer] -= 1
        freed += released(layer, keep[layer])
    return keep


class HotCacheLoan:
    def __init__(self, manager):
        self._manager = manager
        self._floor = max(1, 2 * getattr(manager.gpu_residency, "victim_lanes", 0))
        self._base = self._capacity()
        self.spare = 0

    def _capacity(self) -> Dict[int, int]:
        return {layer: cache.capacity for layer, cache in self._manager.caches.items()}

    def _backing(self, layer: int):
        return self._manager.caches[layer].vmm_backing

    @property
    def slots(self) -> int:
        return sum(self._capacity().values())

    @property
    def is_repaid(self) -> bool:
        return self._capacity() == self._base

    def lend(self, nbytes: int) -> bool:
        """Have ``nbytes`` of ``spare`` memory. False when the cache cannot give that up; its slots are then back."""
        if nbytes <= self.spare:
            return True
        keep = plan_release(
            self._capacity(),
            nbytes - self.spare,
            self._floor,
            lambda layer, rows: self._backing(layer).bytes_to_release(rows),
        )
        if keep is None:
            logger.warning("hot cache loan: the expert cache cannot free %.1f MiB", nbytes / 2**20)
            return False
        self._resize(keep)
        if self.spare < nbytes:
            self.reclaim()
            return False
        return True

    def spend(self, nbytes: int) -> None:
        """The borrower mapped ``nbytes`` (negative: it released them)."""
        self.spare -= nbytes

    def reclaim(self) -> None:
        """Add back as many slots as ``spare`` pays for."""
        capacity = self._capacity()
        keep = plan_grow(
            capacity, self.spare, self._base, lambda layer, rows: self._backing(layer).bytes_to_back(rows)
        )
        if keep != capacity:
            self._resize(keep)

    def _resize(self, keep: Mapping[int, int]) -> None:
        try:
            result = resize_hot_cache_live(self._manager, keep)
        except RetireRefused as error:  # raised before anything changes
            logger.warning("hot cache loan: %s", error)
            return
        self.spare += result.freed_bytes
