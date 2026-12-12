"""Whether a checkpoint declares the MiMo hybrid GPTQ INT3 export.

The launch gate imports this while server arguments are processed, so it imports only the standard library.
"""

from __future__ import annotations

from typing import Any, Mapping

HYBRID_FORMAT = "mimo-hybrid-gptq-v1"


def declares_gptq_int3_experts(config: Any) -> bool:
    """Whether a model config declares the hybrid GPTQ INT3 export (routed experts INT3, the rest unchanged).

    ``config`` is a HF model config or a parsed ``config.json`` mapping; either carries the declaration as its
    top-level ``experimental_quantization`` block.
    """
    if isinstance(config, Mapping):
        declared = config.get("experimental_quantization")
    else:
        declared = getattr(config, "experimental_quantization", None)
    return isinstance(declared, dict) and declared.get("format") == HYBRID_FORMAT
