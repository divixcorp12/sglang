"""DFLY against production DSPARK: paired inputs and the FD6 accept-length accounting."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import msgspec

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

import arm  # noqa: E402
import arm_env  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SAMPLING_MODES = (("greedy", 0.0, 1.0), ("sampled", 0.6, 0.95))
GSM8K_MARGIN_POINTS = 3.0
REQUEST_TIMEOUT_S = 1800
CODE_PROMPT = (
    "Write a Python module implementing a thread-safe LRU cache with per-entry TTL expiry, a background sweeper "
    "that can be stopped cleanly, and pytest tests covering eviction order, expiry and concurrent access."
)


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
        return self.committed_tokens / self.logical_verifies



class GateOutcome(msgspec.Struct, frozen=True, kw_only=True):
    status: str
    dfly_accept_length: float | None = None
    dspark_accept_length: float | None = None


class Gsm8kOutcome(msgspec.Struct, frozen=True, kw_only=True):
    status: str
    difference_points: float


def paired_inputs(*, prompts: Sequence[PromptInput], max_tokens: int, repeats: int) -> tuple[PairedInput, ...]:
    return tuple(
        PairedInput(
            prompt_id=prompt.prompt_id,
            prompt_sha256=_sha256(prompt.text),
            mode=mode,
            repeat=repeat,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            ignore_eos=False,
        )
        for mode, temperature, top_p in SAMPLING_MODES
        for prompt in prompts
        for repeat in range(repeats)
    )



def request_body(*, paired: PairedInput, text: str) -> dict:
    if _sha256(text) != paired.prompt_sha256:
        raise ValueError(f"prompt {paired.prompt_id!r} is not the text the paired input froze")
    return {
        "messages": [{"role": "user", "content": text}],
        "temperature": paired.temperature,
        "top_p": paired.top_p,
        "max_tokens": paired.max_tokens,
        "ignore_eos": paired.ignore_eos,
        "return_meta_info": True,
        "stream": False,
    }



def verify_record(*, algorithm: str, paired: PairedInput, meta_info: dict) -> VerifyRecord:
    verifies = meta_info.get("spec_verify_ct")
    if not verifies:
        raise ValueError(f"{algorithm} {paired.prompt_id}: the response has no spec_verify_ct: {meta_info}")
    return VerifyRecord(
        algorithm=algorithm,
        input=paired,
        # The first output token comes from prefill, not from a verify.
        committed_tokens=meta_info["completion_tokens"] - 1,
        logical_verifies=verifies,
        correct_drafts=meta_info["spec_num_correct_drafts"],
    )



def pooled(records: Sequence[VerifyRecord]) -> Totals:
    return Totals(
        committed_tokens=sum(record.committed_tokens for record in records),
        logical_verifies=sum(record.logical_verifies for record in records),
    )



def gate_outcome(*, dfly: Sequence[VerifyRecord], dspark: Sequence[VerifyRecord]) -> GateOutcome:
    dfly_sampled = [record for record in dfly if record.input.mode == "sampled"]
    dspark_sampled = [record for record in dspark if record.input.mode == "sampled"]
    if not dfly_sampled or not dspark_sampled:
        return GateOutcome(status="pending")
    if Counter(record.input for record in dfly) != Counter(record.input for record in dspark):
        raise ValueError("the DFLY and DSPARK records are not paired: their frozen inputs differ")
    ours, theirs = pooled(dfly_sampled), pooled(dspark_sampled)
    admitted = ours.committed_tokens * theirs.logical_verifies >= theirs.committed_tokens * ours.logical_verifies
    return GateOutcome(
        status="passed" if admitted else "failed",
        dfly_accept_length=ours.accept_length,
        dspark_accept_length=theirs.accept_length,
    )



def check_launch(*, expert_format: str, server_log: str) -> int:
    if expert_format != "EXL3":
        raise ValueError(f"failed launch: the gate resolved {expert_format!r} expert requirements, not EXL3")
    sizes = re.findall(r"max_total_num_tokens=(\d+)", server_log)
    if not sizes:
        raise ValueError("failed launch: the server log reports no max_total_num_tokens")
    tokens, pin = int(sizes[-1]), arm_env.PROD_DSPARK_MAX_TOTAL_TOKENS
    if tokens != pin:
        raise ValueError(f"failed launch: the KV pool holds {tokens} tokens, not the pinned {pin}")
    return tokens



def gsm8k_outcome(*, dfly_score: float, dspark_score: float) -> Gsm8kOutcome:
    # Rounded so that a difference of exactly 3 points is not lost to binary fractions.
    points = round((dfly_score - dspark_score) * 100, 6)
    return Gsm8kOutcome(status="passed" if points >= -GSM8K_MARGIN_POINTS else "failed", difference_points=points)


class Evidence(msgspec.Struct, frozen=True, kw_only=True):
    expert_format: str
    kv_pool_tokens: int
    hot_cache_budget_mb: str
    hot_cache_log: tuple[str, ...]
    free_vram_mib: int


class Gsm8kRecord(msgspec.Struct, frozen=True, kw_only=True):
    launch: arm.LaunchRecord
    command: tuple[str, ...]
    exit_status: int
    log: str
    evidence: Evidence


class Gsm8kVerdict(msgspec.Struct, frozen=True, kw_only=True):
    dfly: Gsm8kRecord
    dspark: Gsm8kRecord
    dfly_score: float
    dspark_score: float
    outcome: Gsm8kOutcome


class RunReport(msgspec.Struct, frozen=True, kw_only=True):
    mode: str
    status: str
    command: tuple[str, ...]
    launch: arm.LaunchRecord
    evidence: Evidence | None = None
    records: tuple[VerifyRecord, ...] = ()
    summaries: tuple[dict, ...] = ()
    gate: GateOutcome | None = None
    error: str | None = None


def summaries(records: Sequence[VerifyRecord]) -> tuple[dict, ...]:
    """Totals and pooled means per mode (prompt_id None) and per prompt within a mode."""
    groups: dict[tuple[str, str | None], list[VerifyRecord]] = {}
    for record in records:
        for prompt_id in (None, record.input.prompt_id):
            groups.setdefault((record.input.mode, prompt_id), []).append(record)
    result = []
    for (mode, prompt_id), group in groups.items():
        totals = pooled(group)
        result.append(
            {
                "mode": mode,
                "prompt_id": prompt_id,
                "committed_tokens": totals.committed_tokens,
                "logical_verifies": totals.logical_verifies,
                "accept_length": totals.accept_length,
            }
        )
    return tuple(result)


def acceptance_prompts(*, long_context_file: Path) -> tuple[PromptInput, ...]:
    long_context = long_context_file.read_text() + "\n\nList every rule above that protects a measurement, and why."
    return (
        PromptInput(prompt_id="memo", text=(REPO / "SAMPLE_PROMPT_DIVIX01.md").read_text()),
        PromptInput(prompt_id="code", text=CODE_PROMPT),
        PromptInput(prompt_id="long_context", text=long_context),
    )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _base_url(launch: arm.LaunchRecord) -> str:
    return f"http://127.0.0.1:{launch.command[launch.command.index('--port') + 1]}"


def _resolved_expert_format(model_path: str) -> str:
    from sglang.srt.arg_groups.expert_stream_requirements import expert_stream_requirements_for

    launch = SimpleNamespace(model_path=model_path, quantization=None)
    return expert_stream_requirements_for(launch, launch).label


def _free_vram_mib() -> int:
    query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, check=True, capture_output=True, text=True).stdout.split()[0])


def _complete(*, base_url: str, body: dict) -> dict:
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=msgspec.json.encode(body),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return msgspec.json.decode(response.read())["choices"][0]["meta_info"]


def _write_report(*, run_dir: Path, report: RunReport) -> Path:
    path = run_dir / f"{report.mode}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(path, "xb") as stream:
        stream.write(msgspec.json.format(msgspec.json.encode(report)))
    print(f"{report.mode}: {report.status} -> {path}", flush=True)
    return path


def _read_report(path: Path) -> RunReport:
    return msgspec.json.decode(path.read_bytes(), type=RunReport)


def _differing_identity(launch: arm.LaunchRecord, other: arm.LaunchRecord) -> list[str]:
    identity = ("commit", "model_path", "model_config_sha256")
    return [name for name in identity if getattr(launch, name) != getattr(other, name)]


def gsm8k_verdict(
    *, dfly: Gsm8kRecord, dspark: Gsm8kRecord, dfly_score: float, dspark_score: float
) -> Gsm8kVerdict:
    """The verdict on two finished eval records of one commit, model and eval settings."""
    if (dfly.launch.algorithm, dspark.launch.algorithm) != ("DFLY", "DSPARK"):
        raise ValueError("the verdict takes one DFLY record and one DSPARK record")
    if dfly.exit_status or dspark.exit_status:
        raise ValueError(f"sgl-eval failed: exit {dfly.exit_status} (DFLY), {dspark.exit_status} (DSPARK)")
    differing = _differing_identity(dfly.launch, dspark.launch)
    # The first word is each run's own sgl-eval path.
    if dfly.command[1:] != dspark.command[1:]:
        differing.append("settings")
    if differing:
        raise ValueError(f"the records are not paired: they differ in {differing}")
    return Gsm8kVerdict(
        dfly=dfly,
        dspark=dspark,
        dfly_score=dfly_score,
        dspark_score=dspark_score,
        outcome=gsm8k_outcome(dfly_score=dfly_score, dspark_score=dspark_score),
    )


def _gate_against(*, baseline: RunReport, launch: arm.LaunchRecord, records: Sequence[VerifyRecord]) -> GateOutcome:
    if baseline.mode != "acceptance" or baseline.status != "passed":
        raise ValueError(f"the baseline is a {baseline.status} {baseline.mode} report, not a passed acceptance one")
    if {baseline.launch.algorithm, launch.algorithm} != {"DFLY", "DSPARK"}:
        raise ValueError("the gate compares one DFLY run with one DSPARK run")
    differing = _differing_identity(launch, baseline.launch)
    if differing:
        raise ValueError(f"the runs are not paired: they differ in {differing}")
    arms = {baseline.launch.algorithm: baseline.records, launch.algorithm: records}
    return gate_outcome(dfly=arms["DFLY"], dspark=arms["DSPARK"])


def _require_passed_smoke(*, run_dir: Path, launch: arm.LaunchRecord) -> None:
    reports = [_read_report(path) for path in run_dir.glob("smoke-*.json")]
    if not any(report.status == "passed" and report.launch == launch for report in reports):
        raise ValueError(f"{run_dir} has no passed smoke report for this launch")


def check_served(*, server_info: dict, launch: arm.LaunchRecord) -> None:
    """Refuse a server that is not running the launch record's drafter, so its counts are not filed under it."""
    served = (server_info.get("speculative_algorithm"), server_info.get("speculative_draft_model_path"))
    recorded = (launch.algorithm, launch.draft_path)
    if served != recorded:
        raise ValueError(f"the server answering runs {served}, not the recorded launch's {recorded}")


def _server_info(base_url: str) -> dict:
    with urllib.request.urlopen(f"{base_url}/server_info", timeout=REQUEST_TIMEOUT_S) as response:
        return msgspec.json.decode(response.read())


def _evidence(*, run_dir: Path, launch: arm.LaunchRecord) -> Evidence:
    """The launch's format and KV pin, refused when off them, with its hot cache and the free VRAM now."""
    expert_format = _resolved_expert_format(launch.model_path)
    server_log = (run_dir / "server.log").read_text(errors="replace")
    return Evidence(
        expert_format=expert_format,
        kv_pool_tokens=check_launch(expert_format=expert_format, server_log=server_log),
        hot_cache_budget_mb=launch.hot_gpu_mb,
        hot_cache_log=tuple(line for line in server_log.splitlines() if "hot cache calibration" in line),
        free_vram_mib=_free_vram_mib(),
    )


def _serve_requests(
    *,
    mode: str,
    run_dir: Path,
    prompts: Sequence[PromptInput],
    max_tokens: int,
    repeats: int,
    baseline: Path | None = None,
) -> int:
    """Send the frozen inputs to the arm serving from run_dir and write the run's report, failed or not."""
    launch = msgspec.json.decode((run_dir / "launch.json").read_bytes(), type=arm.LaunchRecord)
    records: list[VerifyRecord] = []
    try:
        if mode == "acceptance":
            _require_passed_smoke(run_dir=run_dir, launch=launch)
        check_served(server_info=_server_info(_base_url(launch)), launch=launch)
        texts = {prompt.prompt_id: prompt.text for prompt in prompts}
        for paired in paired_inputs(prompts=prompts, max_tokens=max_tokens, repeats=repeats):
            body = request_body(paired=paired, text=texts[paired.prompt_id])
            meta_info = _complete(base_url=_base_url(launch), body=body)
            records.append(verify_record(algorithm=launch.algorithm, paired=paired, meta_info=meta_info))
        evidence = _evidence(run_dir=run_dir, launch=launch)
        gate = None
        if mode == "acceptance":
            gate = GateOutcome(status="pending")
            if baseline is not None:
                gate = _gate_against(baseline=_read_report(baseline), launch=launch, records=records)
    except Exception as error:
        report = RunReport(
            mode=mode,
            status="failed",
            command=tuple(sys.argv),
            launch=launch,
            records=tuple(records),
            error=repr(error),
        )
        _write_report(run_dir=run_dir, report=report)
        raise
    report = RunReport(
        mode=mode,
        status="passed",
        command=tuple(sys.argv),
        launch=launch,
        evidence=evidence,
        records=tuple(records),
        summaries=summaries(records),
        gate=gate,
    )
    _write_report(run_dir=run_dir, report=report)
    return 0


def _gsm8k(*, run_dir: Path, sgl_eval: str) -> int:
    """Run sgl-eval at the model's recommended generation settings, on a launch that passed smoke."""
    launch = msgspec.json.decode((run_dir / "launch.json").read_bytes(), type=arm.LaunchRecord)
    _require_passed_smoke(run_dir=run_dir, launch=launch)
    check_served(server_info=_server_info(_base_url(launch)), launch=launch)
    command = (
        sgl_eval, "run", "gsm8k",
        "--base-url", f"{_base_url(launch)}/v1",
        "--num-examples", "200",
        "--temperature", "1.0",
        "--top-p", "0.95",
        "--thinking",
        "--chat-template-kwarg", "reasoning_effort=max",
        "--max-tokens", "16384",
    )  # fmt: skip
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = run_dir / f"gsm8k-{stamp}.log"
    with open(log_path, "xb") as log:
        exit_status = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT)
    record = Gsm8kRecord(
        launch=launch,
        command=command,
        exit_status=exit_status,
        log=str(log_path),
        evidence=_evidence(run_dir=run_dir, launch=launch),
    )
    record_path = run_dir / f"gsm8k-{stamp}.json"
    with open(record_path, "xb") as stream:
        stream.write(msgspec.json.format(msgspec.json.encode(record)))
    print(f"gsm8k: exit {exit_status}, score in {log_path}, record in {record_path}", flush=True)
    return exit_status


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure an arm started by arm.py (owner-started).")
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("smoke", "acceptance", "gsm8k"):
        modes.add_parser(name).add_argument("--run-dir", type=Path, required=True)
    acceptance = modes.choices["acceptance"]
    acceptance.add_argument("--baseline", type=Path, help="the other arm's acceptance report; gives the gate outcome")
    acceptance.add_argument("--max-tokens", type=int, default=512)
    acceptance.add_argument("--repeats", type=int, default=3)
    acceptance.add_argument(
        "--long-context-file", type=Path, default=REPO / ".claude/rules/divix01-run-protocol.md"
    )
    gsm8k = modes.choices["gsm8k"]
    gsm8k.add_argument("--sgl-eval", help="the sgl-eval CLI of its own virtualenv; runs the eval")
    gsm8k.add_argument("--dfly-record", type=Path, help="the verdict: both arms' records and their scores")
    gsm8k.add_argument("--dspark-record", type=Path)
    gsm8k.add_argument("--dfly-score", type=float)
    gsm8k.add_argument("--dspark-score", type=float)
    args = parser.parse_args()
    if args.mode == "smoke":
        prompts = (PromptInput(prompt_id="memo", text=(REPO / "SAMPLE_PROMPT_DIVIX01.md").read_text()),)
        return _serve_requests(mode="smoke", run_dir=args.run_dir, prompts=prompts, max_tokens=256, repeats=1)
    if args.mode == "acceptance":
        return _serve_requests(
            mode="acceptance",
            run_dir=args.run_dir,
            prompts=acceptance_prompts(long_context_file=args.long_context_file),
            max_tokens=args.max_tokens,
            repeats=args.repeats,
            baseline=args.baseline,
        )
    verdict_args = (args.dfly_record, args.dspark_record, args.dfly_score, args.dspark_score)
    if all(value is not None for value in verdict_args):
        verdict = gsm8k_verdict(
            dfly=msgspec.json.decode(args.dfly_record.read_bytes(), type=Gsm8kRecord),
            dspark=msgspec.json.decode(args.dspark_record.read_bytes(), type=Gsm8kRecord),
            dfly_score=args.dfly_score,
            dspark_score=args.dspark_score,
        )
        with open(args.run_dir / f"gsm8k-verdict-{time.strftime('%Y%m%d-%H%M%S')}.json", "xb") as stream:
            stream.write(msgspec.json.format(msgspec.json.encode(verdict)))
        print(f"gsm8k: {verdict.outcome.status}, {verdict.outcome.difference_points:+.2f} points", flush=True)
        return 0 if verdict.outcome.status == "passed" else 1
    if args.sgl_eval is None or any(value is not None for value in verdict_args):
        parser.error("gsm8k takes --sgl-eval, or both --dfly-record/--dspark-record and both scores")
    return _gsm8k(run_dir=args.run_dir, sgl_eval=args.sgl_eval)


if __name__ == "__main__":
    raise SystemExit(main())


