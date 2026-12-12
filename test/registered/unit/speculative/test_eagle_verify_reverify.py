"""EAGLE's target verify on a narrowed expert gather: a flagged forward is re-run eagerly, the re-run plans its own
attention metadata, and without a narrowed gather the verify is untouched (CPU)."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner import eager_runner
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.speculative import eagle_worker_common
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Stop(Exception):
    """Raised at run_eagle_verify's first read of the logits: everything checked here happens before it."""


class _Manager:
    def __init__(self, *, narrow, overflows=()):
        self.narrow_graph_gather = narrow
        self._overflows = list(overflows)
        self.suspended = False
        self.reads = 0
        self.discards = 0

    def take_verify_overflow(self, graphed=True):
        self.reads += 1
        return self._overflows.pop(0)

    def discard_overflowed_verify(self):
        self.discards += 1

    @contextmanager
    def suspend_graph_gather(self):
        self.suspended = True
        try:
            yield
        finally:
            self.suspended = False


def _run_verify(monkeypatch, manager):
    """run_eagle_verify up to its first logits read; returns the target forwards as (graphed, gather suspended)."""
    graph_runner = object.__new__(DecodeCudaGraphRunner)
    monkeypatch.setattr(DecodeCudaGraphRunner, "can_run_graph", lambda self, batch: not self._eager_only)
    verify_batch = SimpleNamespace()
    forwards = []

    def forward_batch_generation(*, batch, forward_batch, is_verify, pp_proxy_tensors):
        assert batch is None and forward_batch is verify_batch and is_verify
        graphed = graph_runner.can_run_graph(forward_batch)
        forwards.append((graphed, manager is not None and manager.suspended))
        return SimpleNamespace(can_run_cuda_graph=graphed, logits_output=SimpleNamespace(next_token_logits=None))

    def stop(*args, **kwargs):
        raise _Stop

    monkeypatch.setattr(eagle_worker_common, "record_stream_for_v2_verify", lambda *args: None)
    monkeypatch.setattr(eagle_worker_common, "record_stream_each", lambda *args: None)
    monkeypatch.setattr(eagle_worker_common, "eagle_prepare_for_verify", lambda *args: (verify_batch, True))
    monkeypatch.setattr(eagle_worker_common, "maybe_detect_nan", stop)
    target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(expert_hot_cache_manager=manager, decode_cuda_graph_runner=graph_runner),
        forward_batch_generation=forward_batch_generation,
    )
    batch = SimpleNamespace(
        spec_info=SimpleNamespace(), seq_lens=torch.zeros(1), input_ids=None, out_cache_loc=None, has_grammar=False
    )
    with pytest.raises(_Stop):
        eagle_worker_common.run_eagle_verify(
            batch,
            target_worker=target_worker,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            plan_stream=None,
            plan_stream_ctx=nullcontext(),
            topk=1,
            num_draft_tokens=4,
            device="cpu",
            metadata_ready_pre_pad=False,
            finalize_tree_path=False,
        )
    assert not graph_runner._eager_only
    return forwards


@pytest.mark.parametrize("overflowed, forced", [(True, False), (False, True)])
def test_a_flagged_eagle_verify_is_discarded_and_re_run_eagerly(monkeypatch, overflowed, forced):
    """A verify whose narrowed gather overflowed returns logits that are not a verify result: run_eagle_verify must
    discard it and re-run eagerly with the gather suspended before sampling reads them. SGLANG_TEST_FORCE_REVERIFY
    forces the same re-run under EAGLE. Mutant: call the target forward directly in run_eagle_verify -- red."""
    manager = _Manager(narrow=True, overflows=[overflowed])
    with envs.SGLANG_TEST_FORCE_REVERIFY.override(forced):
        forwards = _run_verify(monkeypatch, manager)
    assert forwards == [(True, False), (False, True)]
    assert manager.reads == 1 and manager.discards == 1 and not manager.suspended


@pytest.mark.parametrize(
    "manager", [None, _Manager(narrow=False)], ids=["no-engine", "full-gather"]
)
def test_without_a_narrowed_gather_the_eagle_verify_runs_once_and_reads_no_flag(monkeypatch, manager):
    """No engine or a gather that serves every route: one forward, no host read of the overflow flag (take_verify_overflow
    syncs the device)."""
    assert _run_verify(monkeypatch, manager) == [(True, False)]
    if manager is not None:
        assert manager.reads == 0 and manager.discards == 0





def test_an_eager_re_run_plans_a_verify_the_graph_path_marked_ready(monkeypatch):
    """eagle_prepare_for_verify marks a graphed verify's batch metadata-ready after load_batch; the eager re-run of that
    same batch must still plan, or attention reads the graph's static metadata. Mutant: drop the target-verify clause
    of EagerRunner._execute_extend's planning condition -- red."""
    planned = []
    model_runner = SimpleNamespace(
        attn_backend=SimpleNamespace(
            init_forward_metadata=planned.append,
            prepare_prefill_shared_read_snapshot=lambda *args, **kwargs: None,
        ),
        model=SimpleNamespace(forward=lambda input_ids, positions, forward_batch, **kwargs: "logits"),
        device_timer=None,
        device="cpu",
        _extend_forward_kwargs=lambda forward_batch, pp_proxy_tensors: {},
    )
    runner = object.__new__(EagerRunner)
    runner.model_runner = model_runner
    runner.enable_pdmux = True  # skips the static-buffer copy, which a fake batch cannot feed
    monkeypatch.setattr(
        eager_runner, "get_parallel", lambda: SimpleNamespace(attn_dcp_size=1, enable_cp_tp_group_sharing=False)
    )
    monkeypatch.setattr(eager_runner, "maybe_publish_prefill_shared_read_done", lambda *args: None)
    marked = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        needs_forward_metadata_init=lambda: False,
        input_ids=torch.zeros(4, dtype=torch.long),
        positions=torch.zeros(4, dtype=torch.long),
        attn_cp_metadata=None,
    )
    assert runner._execute_extend(marked) == "logits"
    assert planned == [marked]
