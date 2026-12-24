"""DFLY against production DSPARK: paired inputs and the FD6 accept-length accounting."""

from __future__ import annotations

from collections.abc import Sequence

import msgspec


class PromptInput(msgspec.Struct, frozen=True, kw_only=True):
    prompt_id: str
    text: str


class PairedInput(msgspec.Struct, frozen=True, kw_only=True):
    prompt_id: str
    prompt_sha256: str
    mode: str
    repeat: int
    temperature: float
    top_p: float
    max_tokens: int
    ignore_eos: bool


class VerifyRecord(msgspec.Struct, frozen=True, kw_only=True):
    algorithm: str
    input: PairedInput
    committed_tokens: int
    logical_verifies: int
    correct_drafts: int


class Totals(msgspec.Struct, frozen=True, kw_only=True):
    committed_tokens: int
    logical_verifies: int

    @property
    def accept_length(self) -> float:
        raise NotImplementedError


class GateOutcome(msgspec.Struct, frozen=True, kw_only=True):
    status: str
    dfly_accept_length: float | None = None
    dspark_accept_length: float | None = None


class Gsm8kOutcome(msgspec.Struct, frozen=True, kw_only=True):
    status: str
    difference_points: float


def paired_inputs(*, prompts: Sequence[PromptInput], max_tokens: int, repeats: int) -> tuple[PairedInput, ...]:
    raise NotImplementedError


def request_body(*, paired: PairedInput, text: str) -> dict:
    raise NotImplementedError


def verify_record(*, algorithm: str, paired: PairedInput, meta_info: dict) -> VerifyRecord:
    raise NotImplementedError


def pooled(records: Sequence[VerifyRecord]) -> Totals:
    raise NotImplementedError


def gate_outcome(*, dfly: Sequence[VerifyRecord], dspark: Sequence[VerifyRecord]) -> GateOutcome:
    raise NotImplementedError


def check_launch(*, expert_format: str, server_log: str) -> int:
    raise NotImplementedError


def gsm8k_outcome(*, dfly_score: float, dspark_score: float) -> Gsm8kOutcome:
    raise NotImplementedError
