"""DSpark's target verify in the breakable decode graph with EXL3 expert caching (DSV41_REFERENCE.md §33.8).

A verify's graph gather serves at most W distinct misses per layer. A verify with more raises a sticky device flag,
and its output (logits, epilogue buffers, draft KV) is not a verify result. The verify is then re-run with the decode
graph and the narrowed gather both off: the EXL3 eager MoE, the path DSpark verify ran on before D2.
"""

from sglang.srt.environ import envs


def forward_verify_with_reverify(
    model_runner, forward, *, attempt_capture=None, capture_rows=()
):
    """Run a target verify; re-run it eagerly when its narrowed expert gather overflowed.

    ``forward`` runs the verify and returns an object with ``can_run_cuda_graph``. Returns that object.

    With ``attempt_capture``, every forward is one capture attempt over ``capture_rows`` and the return is
    ``(out, completion)``: the completion is that of the forward whose output is returned. A raise leaves no
    attempt open.
    """
    if attempt_capture is None:
        return _reverify_on_overflow(model_runner, forward)

    generation = None

    def captured_forward():
        nonlocal generation
        if generation is not None:
            attempt_capture.invalidate_attempt(generation=generation)
        generation = attempt_capture.begin_attempt(capture_rows=capture_rows)
        return forward()

    try:
        out = _reverify_on_overflow(model_runner, captured_forward)
        completion = attempt_capture.complete_attempt(
            generation=generation, target_hidden=out.logits_output.hidden_states
        )
    except BaseException:
        if generation is not None:
            attempt_capture.invalidate_attempt(generation=generation)
        raise
    return out, completion


def _reverify_on_overflow(model_runner, forward):
    """The forward, or its eager replacement after an expert gather overflow.

    The flag is read after every verify
    on a narrowed gather, graphed or not: the gather is chosen by route count, not by whether a graph runs, so a verify
    the runner declined to graph (replace_embeds, a refused attention key) overflows the same way. One host read,
    before anything reads the logits.
    """
    out = forward()
    manager = getattr(model_runner, "expert_hot_cache_manager", None)
    if manager is None or not manager.narrow_graph_gather:
        return out
    graphed = bool(out.can_run_cuda_graph)
    overflowed = manager.take_verify_overflow(graphed=graphed)
    if not overflowed and not (graphed and envs.SGLANG_TEST_DSPARK_FORCE_REVERIFY.get()):
        return out
    # The residency clock saw the discarded forward as a verify; the worker commits once per step, for the re-run.
    manager.discard_overflowed_verify()
    with manager.suspend_graph_gather(),model_runner.decode_cuda_graph_runner.eager_only():
        return forward()


def draft_runs_exl3(draft_model) -> bool:
    """Whether the draft's MoE is EXL3."""
    config = getattr(draft_model, "quant_config", None)
    return config is not None and config.get_name() == "exl3"


def draft_graph_allowed(draft_model) -> bool:
    """An EXL3 draft captures its decode graphs (its MoE is graph-safe: draft_moe.py and the draft channel) unless
    SGLANG_EXPERT_STREAM_DISABLE_DRAFT_GRAPH keeps it eager for an A/B."""
    from sglang.srt.layers.moe.expert_engine.config import stream_config

    return not (draft_runs_exl3(draft_model) and stream_config().draft.disable_graph)


def target_gather_is_narrow(model_runner) -> bool:
    """Whether the target's verify gather serves fewer misses than its routes, and may flag its forward."""
    manager = getattr(model_runner, "expert_hot_cache_manager", None)
    return manager is not None and bool(manager.narrow_graph_gather)
