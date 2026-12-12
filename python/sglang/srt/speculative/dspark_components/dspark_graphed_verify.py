"""DSpark's draft graphs with EXL3 expert caching (DSV41_REFERENCE.md §33.8).

The target verify's re-run after an overflowed narrowed gather is ``speculative/expert_gather_reverify.py``.
"""


def draft_runs_exl3(draft_model) -> bool:
    """Whether the draft's MoE is EXL3."""
    config = getattr(draft_model, "quant_config", None)
    return config is not None and config.get_name() == "exl3"


def draft_graph_allowed(draft_model) -> bool:
    """An EXL3 draft captures its decode graphs (its MoE is graph-safe: draft_moe.py and the draft channel) unless
    SGLANG_EXPERT_STREAM_DISABLE_DRAFT_GRAPH keeps it eager for an A/B."""
    from sglang.srt.layers.moe.expert_engine.config import stream_config

    return not (draft_runs_exl3(draft_model) and stream_config().draft.disable_graph)

