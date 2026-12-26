"""Run a frozen prompt list through the DSPARK capture arm, one request at a time.

Each request has rid <prompt id>.a<n> and must leave a session that loads and agrees with the
reply; manifest.jsonl then gets one line. A rerun skips prompts whose session loads. SIGINT stops
after the current request. The server is started and stopped by the operator.
"""

import argparse
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

from capture_client import ClientError, Prompt, file_sha256, load_prompts, send_chat
from capture_reader import Session, load_session

MANIFEST_FILE = "manifest.jsonl"
PROMPTS_HASH_FILE = "prompts.sha256"
UNRECORDED_FILE = "unrecorded.jsonl"
CHAT_TIMEOUT_S = 3600.0
POLL_S = 0.1
INTERRUPTED_STATUS = 130
# What load_session raises on a broken session; an OSError is not the session's fault.
_BROKEN = (ValueError, KeyError, TypeError)


class DriverError(RuntimeError):
    pass


def run(*, url: str, capture_dir, prompts_path, session_timeout_s: float) -> int:
    capture_dir = Path(capture_dir)
    interrupted = False

    def on_sigint(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, on_sigint)
    try:
        prompts = load_prompts(prompts_path)
        _freeze_prompt_list(capture_dir=capture_dir, prompts_path=prompts_path)
        _drop_manifest_fragment(capture_dir)
        for prompt in prompts:
            if interrupted:
                print("capture_driver: stopped on SIGINT", file=sys.stderr)
                return INTERRUPTED_STATUS
            if _resume(capture_dir=capture_dir, prompt=prompt):
                continue
            _capture(
                url=url,
                capture_dir=capture_dir,
                prompt=prompt,
                session_timeout_s=session_timeout_s,
            )
    except (ClientError, DriverError) as error:
        print(f"capture_driver: {error}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous)
    return 0


def _freeze_prompt_list(*, capture_dir: Path, prompts_path) -> None:
    capture_dir.mkdir(parents=True, exist_ok=True)
    stored = capture_dir / PROMPTS_HASH_FILE
    digest = file_sha256(prompts_path)
    if not stored.exists():
        _replace_file(path=stored, data=f"{digest}\n".encode())
    elif stored.read_text().strip() != digest:
        raise DriverError(
            f"{prompts_path} differs from the list {capture_dir} was started with"
        )


def _resume(*, capture_dir: Path, prompt: Prompt) -> bool:
    """Whether the prompt already has a session that loads; its manifest line is made to match."""
    sessions = capture_dir / "sessions"
    names = os.listdir(sessions) if sessions.is_dir() else []
    loaded = {}
    for _, name in sorted(_attempts(names=names, prompt_id=prompt.id)):
        try:
            loaded[name] = load_session(sessions / name)
        except _BROKEN as error:
            _reject(capture_dir=capture_dir, session_id=name)
            print(f"capture_driver: moved to rejected/: {error}", file=sys.stderr)

    lines = _complete_lines(capture_dir / MANIFEST_FILE)
    entries = [json.loads(line) for line in lines]
    kept = [
        (line, entry)
        for line, entry in zip(lines, entries)
        if entry["prompt_id"] != prompt.id or entry["session_id"] in loaded
    ]
    if len(kept) != len(lines):
        _replace_file(
            path=capture_dir / MANIFEST_FILE,
            data=b"".join(line + b"\n" for line, _ in kept),
        )
    if not loaded:
        return False
    if not any(entry["prompt_id"] == prompt.id for _, entry in kept):
        name, session = list(loaded.items())[-1]
        response_len = session.meta["response_len"]
        _append_manifest(
            capture_dir=capture_dir,
            prompt=prompt,
            session_id=name,
            session=session,
            response_token_ids=session.generated_tokens[:response_len].tolist(),
        )
    return True


def _capture(
    *, url: str, capture_dir: Path, prompt: Prompt, session_timeout_s: float
) -> None:
    session_id = f"{prompt.id}.a{_next_attempt(capture_dir=capture_dir, prompt=prompt)}"
    reply = send_chat(
        url=url,
        prompt=prompt,
        max_tokens=prompt.max_tokens,
        rid=session_id,
        return_token_ids=True,
        timeout_s=CHAT_TIMEOUT_S,
    )
    response_token_ids = reply.response_token_ids
    assert response_token_ids is not None  # send_chat requires them when asked for
    _await_session(
        capture_dir=capture_dir, session_id=session_id, timeout_s=session_timeout_s
    )
    try:
        session = load_session(capture_dir / "sessions" / session_id)
        _compare(
            session=session,
            prompt_tokens=reply.usage.get("prompt_tokens"),
            response_token_ids=response_token_ids,
        )
    except _BROKEN as error:
        _reject(capture_dir=capture_dir, session_id=session_id)
        raise DriverError(f"{session_id} moved to rejected/: {error}") from error
    _append_manifest(
        capture_dir=capture_dir,
        prompt=prompt,
        session_id=session_id,
        session=session,
        response_token_ids=response_token_ids,
    )


def _compare(*, session: Session, prompt_tokens, response_token_ids) -> None:
    if prompt_tokens != session.meta["prompt_len"]:
        raise ValueError(
            f"the reply counts {prompt_tokens} prompt tokens, "
            f"the session {session.meta['prompt_len']}"
        )
    captured = session.generated_tokens[: session.meta["response_len"]].tolist()
    if response_token_ids != captured:
        raise ValueError("the response token ids differ from the captured tokens")


def _await_session(*, capture_dir: Path, session_id: str, timeout_s: float) -> None:
    # The writer thread publishes, or records the reason, after the reply is sent.
    deadline = time.monotonic() + timeout_s
    while True:
        expired = time.monotonic() >= deadline
        if (capture_dir / "sessions" / session_id).is_dir():
            return
        reason = _unrecorded(capture_dir).get(session_id)
        if reason is not None:
            raise DriverError(f"{session_id} left no session: {reason}")
        if expired:
            raise DriverError(
                f"{session_id} left no session within {timeout_s:g} s "
                "and no reason was recorded"
            )
        time.sleep(POLL_S)


def _next_attempt(*, capture_dir: Path, prompt: Prompt) -> int:
    names = list(_unrecorded(capture_dir))
    for folder in ("sessions", "rejected", "partial"):
        path = capture_dir / folder
        if path.is_dir():
            names += os.listdir(path)
    attempts = _attempts(names=names, prompt_id=prompt.id)
    return 1 + max((number for number, _ in attempts), default=0)


def _attempts(*, names: list[str], prompt_id: str) -> list[tuple[int, str]]:
    pattern = re.compile(re.escape(prompt_id) + r"\.a(\d+)")
    matches = (pattern.fullmatch(name) for name in names)
    return [(int(match[1]), match[0]) for match in matches if match]


def _unrecorded(capture_dir: Path) -> dict[str, str]:
    path = capture_dir / UNRECORDED_FILE
    try:
        entries = [json.loads(line) for line in _complete_lines(path)]
        return {entry["session_id"]: entry["reason"] for entry in entries}
    except _BROKEN as error:
        raise DriverError(f"bad line in {path}: {error!r}") from error


def _complete_lines(path: Path) -> list[bytes]:
    # An unterminated last line is still being appended, or its writer died.
    if not path.exists():
        return []
    return path.read_bytes().split(b"\n")[:-1]


def _drop_manifest_fragment(capture_dir: Path) -> None:
    path = capture_dir / MANIFEST_FILE
    if path.exists():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            _replace_file(path=path, data=data[: data.rfind(b"\n") + 1])


def _reject(*, capture_dir: Path, session_id: str) -> None:
    rejected = capture_dir / "rejected"
    rejected.mkdir(exist_ok=True)
    (capture_dir / "sessions" / session_id).rename(rejected / session_id)


def _append_manifest(
    *,
    capture_dir: Path,
    prompt: Prompt,
    session_id: str,
    session: Session,
    response_token_ids: list[int],
) -> None:
    entry = {
        "prompt_id": prompt.id,
        "sampling": prompt.sampling,
        "session_id": session_id,
        "prompt_token_count": session.meta["prompt_len"],
        "generated_token_count": session.meta["num_generated_tokens"],
        "response_token_ids": response_token_ids,
    }
    with open(capture_dir / MANIFEST_FILE, "a") as file:
        file.write(json.dumps(entry) + "\n")


def _replace_file(*, path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="base URL of the capture arm")
    parser.add_argument(
        "--capture-dir", required=True, help="the arm's capture directory"
    )
    parser.add_argument("--prompts", required=True, help="the frozen JSONL prompt list")
    parser.add_argument("--session-timeout-s", type=float, default=60.0)
    args = parser.parse_args()
    return run(
        url=args.url,
        capture_dir=args.capture_dir,
        prompts_path=args.prompts,
        session_timeout_s=args.session_timeout_s,
    )


if __name__ == "__main__":
    sys.exit(main())
