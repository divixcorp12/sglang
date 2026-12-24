"""DFLY's speculative worker: the target runner plus a plain torch draft module."""

from typing import Any

from sglang.srt.layers.dp_attention import get_dp_tp_group  # noqa: F401
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dfly_components.dfly_config import (  # noqa: F401
    DFlySpec,
    check_against_target,
)
from sglang.srt.speculative.dfly_components.dfly_context import (  # noqa: F401
    gather_dfly_context,
)
from sglang.srt.speculative.dfly_components.dfly_loader import (  # noqa: F401
    load_dfly_draft,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (  # noqa: F401
    alloc_verify_window,
)


class DFlyWorker(BaseSpecWorker):
    """Reads ``config.json`` under ``server_args.speculative_draft_model_path`` and
    the target's ``model_config.context_len``. Owns no draft runner, KV pool or
    attention backend."""

    def __init__(
        self,
        server_args: Any,
        gpu_id: int,
        nccl_port: int,
        target_worker: Any,
    ) -> None:
        raise NotImplementedError("DFlyWorker")

    def forward_batch_generation(
        self,
        batch: Any,
        on_publish: Any = None,
        grammar_barrier: Any = None,
        *,
        pp_proxy_tensors: Any = None,
    ) -> Any:
        raise NotImplementedError("DFlyWorker.forward_batch_generation")

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        raise NotImplementedError("DFlyWorker.on_verify_complete_cpu")

    def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
        raise NotImplementedError("DFlyWorker.note_request_finished")
