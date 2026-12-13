"""Test-only dump of graphed GPTQ INT3 verifies (SGLANG_TEST_EXPERT_VERIFY_DUMP_DIR).

Each graphed verify on a narrowed gather writes ``verify-<seq>.pt``: the verify's logits (top entries as log
probabilities), its batch, and per MoE layer the in-graph MoE's input (fp16), output (fp32) and route tables, the CPU
partial rows, the slot maps before and after, and the lanes the post typed (copied in the graph by ``RowLaneDump``).
Nothing in the dump feeds back into the forward: ``scripts/mimo/verify_dump_check.py`` checks each layer's output
against the separate CPU INT3 kernel offline.
"""

import json
import os
from typing import Optional

import torch

from sglang.srt.environ import envs

TOP_LOGPROBS = 32


def dump_dir() -> Optional[str]:
    return envs.SGLANG_TEST_EXPERT_VERIFY_DUMP_DIR.get()


class RowLaneDump:
    """One row's copies of the post's lane outputs, refreshed by every replay (captured device copies)."""

    def __init__(self) -> None:
        self.buffers: Optional[dict[str, torch.Tensor]] = None

    def record(self, *, side, plan, planned: torch.Tensor, routes: torch.Tensor) -> None:
        sources = {
            "lane_kind": side.lane_kind,
            "lane_slot": side.lane_slot,
            "lane_node": side.lane_node,
            "cpu_lanes": side.cpu_lanes,
            "ce_mask": side.ce_mask,
            "plan_slots": plan.slots,
            "plan_count": plan.count,
            "planned": planned,
            "routes": routes,
        }
        if self.buffers is None:
            self.buffers = {name: src.clone() for name, src in sources.items()}
            return
        for name, src in sources.items():
            self.buffers[name].copy_(src)


class VerifyDump:
    """Snapshots one graphed verify: ``before`` ahead of the forward, ``after`` once the overflow flag was read."""

    def __init__(self, directory: str, manager) -> None:
        self.directory = directory
        self.manager = manager
        self._before: dict[int, dict[str, torch.Tensor]] = {}
        self._eager: Optional[dict[str, torch.Tensor]] = None

    def before(self) -> None:
        self._before = {layer_id: self._slot_maps(streamer) for layer_id, streamer in self.manager.streamers.items()}

    def record_eager(self, out) -> None:
        """Keeps the logits of the same verify run eagerly ahead of the graphed one."""
        self._eager = self._logits(out.logits_output.next_token_logits)

    def after(self, *, out, forward_batch, overflowed: bool) -> None:
        seq = self.manager.graphed_verify_ct
        layers = {}
        for layer_id, streamer in self.manager.streamers.items():
            layer = self._layer(streamer)
            if layer is not None:
                layers[layer_id] = {**layer, **{f"before_{k}": v for k, v in self._before[layer_id].items()}}
        torch.cuda.synchronize()
        record = {
            "seq": seq,
            "overflowed": overflowed,
            "logits": self._logits(out.logits_output.next_token_logits),
            "eager_logits": self._eager,
            "batch": self._batch(forward_batch),
            "layers": {lid: {k: v.cpu() for k, v in layer.items()} for lid, layer in layers.items()},
        }
        os.makedirs(self.directory, exist_ok=True)
        torch.save(record, os.path.join(self.directory, f"verify-{seq:06d}.pt"))
        summary = {
            "seq": seq,
            "overflowed": overflowed,
            "layers": len(layers),
            **{k: v.tolist() for k, v in record["batch"].items()},
            **self._top("", record["logits"]),
        }
        if self._eager is not None:
            summary.update(self._top("eager_", self._eager))
        with open(os.path.join(self.directory, "index.jsonl"), "a") as f:
            f.write(json.dumps(summary) + "\n")

    @staticmethod
    def _top(prefix: str, logits: dict[str, torch.Tensor]) -> dict[str, list]:
        return {
            f"{prefix}top_ids": logits["ids"][:, :3].tolist(),
            f"{prefix}top_logprobs": [[round(p, 4) for p in r] for r in logits["logprobs"][:, :3].tolist()],
        }

    @staticmethod
    def _slot_maps(streamer) -> dict[str, torch.Tensor]:
        maps = {"expert_to_slot": streamer.row_planner.expert_to_slot.clone()}
        backend = streamer.row_backend
        if backend is not None and backend.leased:
            bank = backend.device_side.map_bank
            maps["ram_slot"] = bank["ram_slot"][backend.row].clone()
            maps["staging"] = bank["staging"][backend.row].clone()
        return maps

    @staticmethod
    def _layer(streamer) -> Optional[dict[str, torch.Tensor]]:
        fused = getattr(streamer.layer, "_gptq_int3_fused_moe", None)
        if fused is None:
            return None
        layer = {
            "x16": fused.x16.clone(),
            "out": fused.out.clone(),
            "remap64": fused.remap64.clone(),
            "inv_order": fused.inv_order.clone(),
            "weight_sorted": fused.weight_sorted.clone(),
            "token_sorted": fused.token_sorted.clone(),
            "expert_count": fused.expert_count.clone(),
            "keep": streamer.row_backend.keep.clone(),
            "after_expert_to_slot": streamer.row_planner.expert_to_slot.clone(),
        }
        backend = streamer.row_backend
        if backend.leased:
            side = backend.device_side
            layer["row"] = torch.tensor([backend.row])
            if side.cpu_out_rows is not None:
                layer["cpu_out"] = side.cpu_out_rows[backend.row].clone()
                layer["cpu_x"] = side.cpu_x_rows[backend.row].clone()
            if backend.lane_dump is not None and backend.lane_dump.buffers is not None:
                layer.update({f"lane_{k}": v.clone() for k, v in backend.lane_dump.buffers.items()})
        return layer

    @staticmethod
    def _logits(logits: torch.Tensor) -> dict[str, torch.Tensor]:
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        values, ids = logprobs.topk(TOP_LOGPROBS, dim=-1)
        return {"logprobs": values.cpu(), "ids": ids.cpu()}

    @staticmethod
    def _batch(forward_batch) -> dict[str, torch.Tensor]:
        if forward_batch is None:
            return {}
        return {
            "input_ids": forward_batch.input_ids.cpu(),
            "positions": forward_batch.positions.cpu(),
            "seq_lens": forward_batch.seq_lens.cpu(),
        }
