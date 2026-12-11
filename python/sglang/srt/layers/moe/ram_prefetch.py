"""The NVMe-to-RAM prefetch's Python side (spec docs/superpowers/specs/2026-10-08-dsv41-ram-prefetch-design.md,
Phase 1): the host's bounds, the model's router gates registered at load, and the per-row target table the host's
speculative threads score with."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

import torch

if TYPE_CHECKING:
    from sglang.srt.layers.moe.expert_engine.config import RamPrefetchConfig
    from sglang.srt.layers.moe.ram_prefetch_learned_head import LearnedHeadFile

# The host's bounds: host/gate_scorer.h GateScorer::kDepth and kMaxPerLayer, host/ram_prefetch.h SpecPool::kMaxShare.
MAX_PER_TOKEN = 12
MAX_PER_LAYER = 8
MAX_SPEC_SHARE = 4
# prefetch.ram.idle_deadline_us's bound: a read that waits for an idle drive keeps its pool entry reading
# and, when promoted, a forced miss waiting; 100 ms is far past any useful wait and far under the watchdog's 30 s.
MAX_IDLE_DEADLINE_US = 100_000
# prefetch.ram.idle_pieces's bound: host/ram_prefetch.h RamPrefetchConfig::kMaxIdlePieces.
MAX_IDLE_PIECES = 4
# prefetch.ram.horizon's bound: residency_capture_ref.HORIZONS, the deepest lookahead measured offline.
MAX_HORIZON = 4

# prefetch.ram.scorer's values.
SCORERS = ("cpu", "gpu")
# DSV4.1's GPU-scorer margin floors, its profile's default when prefetch.ram.margin_floors_path is unset (the file says
# what it was fit on).
MARGIN_FLOORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ram_prefetch_margin_floors.json")


@dataclass(frozen=True)
class RouterGate:
    weight: torch.Tensor  # [experts, hidden], the router's own parameter (any device)
    bias: Optional[torch.Tensor]  # [experts] e_score_correction_bias; None on a hash-routed layer
    top_k: int


_GATES: dict[int, RouterGate] = {}


def register_router_gate(layer_id: int, weight: torch.Tensor, bias: Optional[torch.Tensor], top_k: int) -> None:
    """Registers ``layer_id``'s router; the same gate again is a no-op, another one raises (keyed by layer id only,
    so a second model's gate would otherwise replace the first's)."""
    gate = RouterGate(weight, bias, int(top_k))
    old = _GATES.get(int(layer_id))
    if old is not None and (old.weight is not weight or old.bias is not bias or old.top_k != gate.top_k):
        raise ValueError(f"RAM prefetch: layer {int(layer_id)} already has a router gate from another model or load")
    _GATES[int(layer_id)] = gate


def register_moe_gates(layers: Mapping[int, object], top_k: int) -> int:
    """Registers every MoE layer's router: ``layers`` maps a layer id to its decoder layer, whose ``mlp`` holds
    ``gate`` (``weight``, ``e_score_correction_bias``) and ``is_hash``. A dense layer has no gate. Returns how many."""
    registered = 0
    for layer_id, layer in layers.items():
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None)
        if gate is None or not hasattr(gate, "weight"):
            continue
        bias = None if getattr(mlp, "is_hash", False) else getattr(gate, "e_score_correction_bias", None)
        register_router_gate(layer_id, gate.weight, bias, top_k)
        registered += 1
    return registered


def registered_gates() -> dict[int, RouterGate]:
    return dict(_GATES)


def clear_router_gates() -> None:
    _GATES.clear()


@dataclass(frozen=True)
class PrefetchTables:
    targets: torch.Tensor  # int64 [rows, 2]: per source row its target row and gate index, or (-1, -1)
    gates: torch.Tensor  # bf16 [n, experts, hidden], host memory
    bias: torch.Tensor  # fp32 [n, experts]
    top_k: int


@dataclass(frozen=True)
class PrefetchTargets:
    targets: torch.Tensor  # int64 [rows, 2]: per source row its target row and gate index, or (-1, -1)
    gates: tuple  # RouterGate per gate index: the target layer's registered gate, uncopied
    top_k: int


def prefetch_targets(
    layer_ids: Sequence[int], gates: Mapping[int, RouterGate], *, hidden: int, horizon: int = 1
) -> PrefetchTargets:
    """Row r targets the row whose layer is layer_ids[r] + horizon when the rows between are consecutive layers and
    its gate has a bias; a row with no such target (the last ``horizon`` rows, a gap in the layers, a hash-routed
    target) targets nothing. Every target's gate has ``hidden`` columns, one expert count and one top_k."""
    row_of_layer = {layer: row for row, layer in enumerate(layer_ids)}
    picks = []
    for row, layer in enumerate(layer_ids):
        target_row = row_of_layer.get(layer + horizon)
        if target_row is None or any(
            layer_ids[row + i] != layer + i for i in range(1, horizon + 1) if row + i < len(layer_ids)
        ):
            continue
        gate = gates.get(layer + horizon)
        if gate is not None and gate.bias is not None:
            picks.append((row, gate, layer + horizon, target_row))
    if not picks:
        raise ValueError("RAM prefetch: no streamed row has a next layer with a registered, biased router gate")
    experts = int(picks[0][1].weight.shape[0])
    top_k = picks[0][1].top_k
    for _, gate, layer_id, _ in picks:
        if gate.weight.dim() != 2 or int(gate.weight.shape[1]) != hidden:
            raise ValueError(
                f"RAM prefetch: layer {layer_id}'s gate has hidden size {int(gate.weight.shape[-1])}, "
                f"the CPU rows {hidden}"
            )
        if int(gate.weight.shape[0]) != experts:
            raise ValueError(
                f"RAM prefetch: layer {layer_id}'s gate has {int(gate.weight.shape[0])} experts, not {experts}"
            )
        if gate.top_k != top_k:
            raise ValueError(f"RAM prefetch: layer {layer_id}'s top_k {gate.top_k} is not {top_k}")
    targets = torch.full((len(layer_ids), 2), -1, dtype=torch.int64)
    for index, (row, _, _, target_row) in enumerate(picks):
        targets[row, 0], targets[row, 1] = target_row, index
    return PrefetchTargets(targets, tuple(gate for _, gate, _, _ in picks), top_k)


def prefetch_tables(
    layer_ids: Sequence[int],
    gates: Mapping[int, RouterGate],
    *,
    hidden: int,
    node: Optional[int] = None,
    horizon: int = 1,
) -> PrefetchTables:
    """prefetch_targets with each target's gate copied to host memory once, bound to NUMA ``node`` when given, for the
    CPU scorer. The host scorer reads bf16, so an fp32 router (``router_fp32``) is rounded to bf16 here: its ranking can
    differ slightly from the model's, which costs prefetch hit rate and never correctness."""
    picked = prefetch_targets(layer_ids, gates, hidden=hidden, horizon=horizon)
    n = len(picked.gates)
    experts = int(picked.gates[0].weight.shape[0])
    row_bytes = experts * hidden * 2
    if node is None:
        flat = torch.empty((n, row_bytes), dtype=torch.uint8)
    else:
        from sglang.srt.layers.moe.host_numa import allocate_bound

        flat = allocate_bound(n * row_bytes, [(node, 0, n)], row_bytes).view(n, row_bytes)
    weights = flat.view(torch.bfloat16).view(n, experts, hidden)
    bias = torch.empty((n, experts), dtype=torch.float32)
    for index, gate in enumerate(picked.gates):
        weights[index].copy_(gate.weight.detach().to(device="cpu", dtype=torch.bfloat16))
        bias[index].copy_(gate.bias.detach().to(device="cpu", dtype=torch.float32))
    return PrefetchTables(picked.targets, weights, bias, picked.top_k)


@dataclass(frozen=True)
class SpecScoreRow:
    """One source row's GPU scoring (prefetch.ram.scorer "gpu"): its target row's live router gate and VRAM
    hot slots, which the scoring kernels' captured parameters point at."""

    weight: torch.Tensor  # [experts, hidden], bf16 or fp32 (router_fp32): the router's own parameter
    bias: torch.Tensor  # [experts] fp32
    target: int
    hot_slots: torch.Tensor  # int64: the target layer's VRAM slots' experts, -1 empty
    hot_capacity: int


def spec_score_rows(picked: PrefetchTargets, hot: Mapping[int, tuple]) -> dict:
    """The GPU scorer's per-row table: each source row whose target row's hot slots are known (``hot``: row -> (hot
    slots, capacity), filled as rows attach). Refuses a gate the kernels cannot read."""
    rows = {}
    for row, (target, index) in enumerate(picked.targets.tolist()):
        if target < 0 or target not in hot:
            continue
        gate = picked.gates[index]
        if gate.weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"RAM prefetch: the GPU scorer reads a bf16 or fp32 gate; row {target}'s is {gate.weight.dtype}"
            )
        if gate.bias.dtype != torch.float32:
            raise ValueError(f"RAM prefetch: the GPU scorer reads an fp32 bias; row {target}'s is {gate.bias.dtype}")
        hot_slots, capacity = hot[target]
        rows[row] = SpecScoreRow(gate.weight.detach(), gate.bias.detach(), int(target), hot_slots, int(capacity))
    return rows


@dataclass(frozen=True)
class GpuScorer:
    """The GPU scorer as the service started it: the targets and their live gates, and the candidate page the select
    kernel writes and the host reads."""

    picked: PrefetchTargets
    candidates: torch.Tensor
    per_token: int
    top_k_only: bool
    learned_head: Optional[LearnedHeadFile] = None
    per_layer: int = 1


def read_margin_floors(path: str) -> dict[int, float]:
    """The ``min_margin`` table of a margin-floors file (``prefetch.ram.margin_floors_path``): target row ->
    the least margin the GPU scorer's candidates need to be read. ``Infinity`` reads nothing for that row."""
    with open(path) as f:
        table = json.load(f).get("min_margin")
    if not isinstance(table, dict):
        raise ValueError(f"margin floors {path}: no min_margin table")
    floors = {}
    for row, value in table.items():
        if not row.isdigit() or isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
            raise ValueError(f"margin floors {path}: row {row!r} -> {value!r} is not a target row and a number")
        floors[int(row)] = float(value)
    return floors


def margin_floors_path(
    scorer: str, *, profile_floors: Optional[str], ram: Optional[RamPrefetchConfig] = None
) -> Optional[str]:
    """The floors file ``scorer`` runs with: ``SGLANG_EXPERT_STREAM_RAM_PREFETCH_MARGIN_FLOORS`` when set (empty:
    none), else the model profile's table (``profile_floors``, fit on that model's routes; None when it has none) for
    the GPU scorer and none for the CPU scorer. ``ram`` defaults to the process's ``stream_config().prefetch.ram``."""
    from sglang.srt.layers.moe.expert_engine.config import stream_config

    ram = stream_config().prefetch.ram if ram is None else ram
    floors = ram.margin_floors_path
    if floors is None:
        return profile_floors if scorer == "gpu" else None
    return floors or None



def load_margin_floors(path: str, rows: int) -> torch.Tensor:
    """fp32 ``[rows]``: each target row's floor, -inf for a row the file omits."""
    floors = torch.full((rows,), float("-inf"), dtype=torch.float32)
    for row, value in read_margin_floors(path).items():
        if row >= rows:
            raise ValueError(f"margin floors {path}: target row {row} is past the {rows} streamed rows")
        floors[row] = value
    return floors
