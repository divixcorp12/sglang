"""A target verify on a narrowed expert gather, re-run eagerly when the gather overflowed (DSV41_REFERENCE.md §33.8).

A verify's graph gather serves at most W distinct misses per layer. A verify with more raises a sticky device flag,
and its output (logits, hidden states, any in-graph epilogue) is not a verify result. The verify is then re-run with
the decode graph and the narrowed gather both off: the eager expert path. DSpark and EAGLE wrap their target verify
forward in ``forward_verify_with_reverify``; the launch gate admits a graphed verify on the expert engine only for them.
"""

from sglang.srt.environ import envs
from sglang.srt.layers.moe.expert_engine.verify_dump import VerifyDump
from sglang.srt.layers.moe.expert_engine.verify_dump import dump_dir as verify_dump_dir


def forward_verify_with_reverify(model_runner, forward, forward_batch=None):
    """Run a target verify; re-run it eagerly when its narrowed expert gather overflowed.

    ``forward`` runs the verify and returns an object with ``can_run_cuda_graph``. The flag is read after every verify
    on a narrowed gather, graphed or not: the gather is chosen by route count, not by whether a graph runs, so a verify
    the runner declined to graph (replace_embeds, a refused attention key) overflows the same way. One host read,
    before anything reads the logits. ``forward_batch`` only labels SGLANG_TEST_EXPERT_VERIFY_DUMP_DIR's dumps.
    """
    manager = getattr(model_runner, "expert_hot_cache_manager", None)
    if manager is None or not manager.narrow_graph_gather:
        return forward()
    directory = verify_dump_dir()
    dump = VerifyDump(directory, manager) if directory else None
    if dump is not None:
        if envs.SGLANG_TEST_EXPERT_VERIFY_DUMP_EAGER.get():
            dump.record_eager(_eager_forward(model_runner=model_runner, manager=manager, forward=forward))
            manager.discard_overflowed_verify()
        dump.before()
    out = forward()
    graphed = bool(out.can_run_cuda_graph)
    overflowed = manager.take_verify_overflow(graphed=graphed)
    if dump is not None and graphed:
        dump.after(out=out, forward_batch=forward_batch, overflowed=overflowed)
    if not overflowed and not (graphed and envs.SGLANG_TEST_FORCE_REVERIFY.get()):
        return out
    # The residency clock saw the discarded forward as a verify; the worker commits once per step, for the re-run.
    manager.discard_overflowed_verify()
    return _eager_forward(model_runner=model_runner, manager=manager, forward=forward)


def _eager_forward(*, model_runner, manager, forward):
    with manager.suspend_graph_gather(), model_runner.decode_cuda_graph_runner.eager_only():
        return forward()


def target_gather_is_narrow(model_runner) -> bool:
    """Whether the target's verify gather serves fewer misses than its routes, and may flag its forward."""
    manager = getattr(model_runner, "expert_hot_cache_manager", None)
    return manager is not None and bool(manager.narrow_graph_gather)
