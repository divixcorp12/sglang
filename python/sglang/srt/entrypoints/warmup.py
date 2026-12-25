from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, List

import numpy as np
import tqdm

from sglang.srt.constants import WARMUP_RID_PREFIX
from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__file__)

_warmup_registry = {}


def warmup_rid() -> str:
    """A warm-up request's rid: the scheduler tells it from a serving request by its prefix."""
    return f"{WARMUP_RID_PREFIX}_{uuid.uuid4().hex}"


def warmup(name: str):
    def decorator(fn):
        _warmup_registry[name] = fn
        return fn

    return decorator


async def execute_warmups(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
):
    for warmup_name in warmup_names:
        if warmup_name not in _warmup_registry:
            logger.warning(f"Could not find custom warmup {warmup_name}")
            continue
        logger.info(f"Running warmup {warmup_name}")
        await _warmup_registry[warmup_name](disaggregation_mode, tokenizer_manager)


@warmup("whisper_autodetect")
async def whisper_autodetect(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Pre-compile the xgrammar FSM for both Whisper auto-detect regexes.

    The first request that uses each structured-generation regex incurs a
    ~15-20s compilation cost. xgrammar caches compiled grammars by the
    exact regex string, so we warm both the notimestamps and timestamps
    variants here — otherwise the first ``language=None +
    timestamp_granularities`` request would still pay the full spike.
    """
    # A short silent audio encoded as base64 WAV (0.1s, 16kHz, mono) —
    # soundfile produces the WAV header + PCM data from a list of floats.
    import base64
    import io

    import soundfile as sf

    from sglang.srt.entrypoints.openai.transcription_adapters.whisper import (
        FUSED_AUTODETECT_FLAG,
        WHISPER_AUTODETECT_REGEX,
        WHISPER_AUTODETECT_TS_REGEX,
    )

    sr, dur = 16000, 0.1
    n = int(sr * dur)
    buf = io.BytesIO()
    sf.write(buf, [0.0] * n, sr, format="WAV")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    audio_data_uri = f"data:audio/wav;base64,{audio_b64}"

    for variant_name, regex in (
        ("notimestamps", WHISPER_AUTODETECT_REGEX),
        ("timestamps", WHISPER_AUTODETECT_TS_REGEX),
    ):
        logger.info(
            "Compiling Whisper auto-detect regex FSM (%s, one-time, ~15-20s)...",
            variant_name,
        )
        req = GenerateReqInput(
            rid=warmup_rid(),
            text="",
            audio_data=audio_data_uri,
            sampling_params={
                "max_new_tokens": 4,
                "temperature": 0,
                "regex": regex,
                "skip_special_tokens": False,
                "spaces_between_special_tokens": False,
                FUSED_AUTODETECT_FLAG: True,
            },
            modalities=["audio"],
        )
        # PD prefill servers assert req.bootstrap_room is not None in the
        # default follow_bootstrap_room scheduler; the fake values match
        # what the voice_chat warmup uses for the same reason.
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        # Drain the generator so the FSM is fully installed and any
        # downstream exception surfaces instead of being swallowed after
        # the first yield.
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
    logger.info("Whisper auto-detect regex FSMs compiled.")


@warmup("voice_chat")
async def voice_chat(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    # this warms up the fused_moe triton kernels and caches them
    # if we don't do this we break real time inference for voice chat
    for i in tqdm.trange(1, 512):
        size = i * 4
        generate_req_input = GenerateReqInput(
            rid=warmup_rid(),
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 30,
                "temperature": 0.8,
                "stop_token_ids": [1],
                "min_p": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("prefill_shapes")
async def prefill_shapes(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    """Warmup Triton kernels across a wide range of prefill seq_lens (up to 32K).

    Uses power-of-2 sizes plus intermediate points to cover the shape space
    that fused_moe, attention extend, and other Triton kernels may encounter.
    """
    page_size = 64
    sizes = set()
    base = 64
    while base <= 32768:
        sizes.add(base)
        mid = base * 3 // 2
        mid = (mid + page_size - 1) // page_size * page_size
        if mid <= 32768:
            sizes.add(mid)
        base *= 2
    sizes = sorted(sizes)

    for size in tqdm.tqdm(sizes, desc="Warmup prefill shapes (up to 32K)"):
        generate_req_input = GenerateReqInput(
            rid=warmup_rid(),
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


# One prompt per prefill Triton variant that DSV4.1 kernels select by token count M:
# Triton's own M == 1 / M % 16 == 0 / other specialization, crossed with the M
# thresholds the launchers branch on (8 and 48 in hc_combine_norm, 64-384 and
# 2048 in mhc's hc_mix_stats), plus a full 4096-token prefill chunk.
# The startup hot-cache calibration replays the same sequence (hot_cache_calibration.calibration_shapes), so its
# allocator history matches this warm-up's.
DSV41_PREFILL_WARMUP_SIZES = (1, 5, 8, 16, 33, 64, 257, 400, 2048, 2049, 4096)


@warmup("dsv41_prefill_shapes")
async def dsv41_prefill_shapes(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Load every prefill Triton variant before the server takes traffic.

    A variant first used mid-serving loads its cubin with little device memory free
    (the triton_load_watch warning). Unlike prefill_shapes, this covers M == 1 and
    non-multiples of 16 and stops at one chunk, because each DSV4.1 prefill chunk
    streams its routed experts and costs seconds.
    """
    rng = np.random.default_rng(0)
    for size in tqdm.tqdm(DSV41_PREFILL_WARMUP_SIZES, desc="Warmup DSV4.1 prefill"):
        req = GenerateReqInput(
            rid=warmup_rid(),
            input_ids=rng.integers(2**16, size=size).tolist(),
            sampling_params={"max_new_tokens": 1, "temperature": 0.0},
        )
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
    # DFLY refuses grammar requests, and a refused warm-up request ends the launch.
    if SpeculativeAlgorithm.from_string(tokenizer_manager.server_args.speculative_algorithm).is_dfly():
        return
    # A grammar request loads xgrammar's bitmask kernel and runs the sampler's grammar token sync.
    req = GenerateReqInput(
        rid=warmup_rid(),
        input_ids=rng.integers(2**16, size=16).tolist(),
        sampling_params={"max_new_tokens": 2, "temperature": 0.0, "regex": "(yes|no)"},
    )
    if disaggregation_mode != "null":
        req.bootstrap_room = 0
        req.bootstrap_host = FAKE_BOOTSTRAP_HOST
    async for _ in tokenizer_manager.generate_request(req, None):
        pass


# (prompt tokens, sampling params) of the decode warm-up, in order. The greedy prompt takes two prefill chunks at
# production's 4096; the second is short because a chunk costs about the experts it routes to (64 tokens ~5 s, 4096
# ~20 s). The sampled prompts are short too: their kernels do not depend on the prompt.
DSV41_DECODE_WARMUP_REQUESTS = (
    (4096 + 64, {"temperature": 0.0}),
    (16, {"temperature": 0.6}),
    (16, {"temperature": 0.6, "top_p": 0.95, "top_k": 20}),
)
DSV41_DECODE_WARMUP_NEW_TOKENS = 16


@warmup("dsv41_decode_paths")
async def dsv41_decode_paths(
    disaggregation_mode: str, tokenizer_manager: TokenizerManager
):
    """Load the Triton kernels that only decoding and SWA eviction reach, which dsv41_prefill_shapes never runs.

    Run it after dsv41_prefill_shapes. That warm-up leaves its prompts' SWA KV cached in the radix tree (8,704 tokens
    of the 11,264-token SWA pool), so the long prompt's first chunk has to evict it. Tree values are int64, unlike
    the int32 request rows every earlier free passed, so the eviction loads the int64 variant of
    get_and_clear_swa_pages_kernel. The sampled requests take DSpark's sampling draft (_online_partial_kernel,
    _online_combine_kernel, _build_step_local_kernel) and its rejection-sampling accept
    (speculative_sampling_classic_kernel, _gather_two_level_bonus_kernel); a greedy batch reaches none of them.
    ignore_eos keeps every request decoding for its full length.

    hot_cache_calibration.calibration_shapes does not replay these: no extend here exceeds the 4096-token chunk
    dsv41_prefill_shapes already ran, and the calibration is compared with that warm-up's first 4096 prefill, which
    comes before this one.
    """
    rng = np.random.default_rng(1)
    for size, params in tqdm.tqdm(DSV41_DECODE_WARMUP_REQUESTS, desc="Warmup DSV4.1 decode"):
        req = GenerateReqInput(
            input_ids=rng.integers(2**16, size=size).tolist(),
            sampling_params={
                **params,
                "max_new_tokens": DSV41_DECODE_WARMUP_NEW_TOKENS,
                "ignore_eos": True,
            },
            rid=warmup_rid(),
        )
        if disaggregation_mode != "null":
            req.bootstrap_room = 0
            req.bootstrap_host = FAKE_BOOTSTRAP_HOST
        async for _ in tokenizer_manager.generate_request(req, None):
            pass
