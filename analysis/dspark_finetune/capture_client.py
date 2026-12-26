"""Frozen prompt list and one non-streaming chat request, for the capture driver and timing client.
The list is JSONL: id, messages, sampling (request fields such as temperature) and max_tokens."""

import hashlib
import http.client
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

_SAFE_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")
# Request fields the client sets itself; sampling settings must not change them.
_CLIENT_FIELDS = frozenset(
    {
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "n",
        "stream",
        "rid",
        "return_meta_info",
        "return_token_ids",
    }
)


class ClientError(RuntimeError):
    pass


class Prompt(NamedTuple):
    id: str
    messages: list[dict[str, Any]]
    sampling: dict[str, Any]
    max_tokens: int


class ChatReply(NamedTuple):
    response_token_ids: list[int] | None
    meta_info: dict[str, Any]
    usage: dict[str, Any]


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_prompts(path) -> list[Prompt]:
    prompts = []
    seen = set()
    for number, line in enumerate(Path(path).read_text().split("\n"), start=1):
        if not line.strip():
            continue
        where = f"{path}:{number}"
        prompt = _parse_prompt(line=line, where=where)
        if prompt.id in seen:
            raise ClientError(f"{where}: duplicate prompt id {prompt.id!r}")
        seen.add(prompt.id)
        prompts.append(prompt)
    return prompts


def _parse_prompt(*, line: str, where: str) -> Prompt:
    try:
        entry = json.loads(line)
        prompt = Prompt(**{name: entry[name] for name in Prompt._fields})
    except (ValueError, TypeError, KeyError) as error:
        raise ClientError(f"{where}: bad prompt line: {error!r}") from error
    if not isinstance(prompt.id, str) or not _SAFE_ID.fullmatch(prompt.id):
        raise ClientError(f"{where}: unsafe prompt id {prompt.id!r}")
    reserved = sorted(_CLIENT_FIELDS.intersection(prompt.sampling))
    if reserved:
        raise ClientError(f"{where}: sampling must not set {', '.join(reserved)}")
    return prompt


def send_chat(
    *,
    url: str,
    prompt: Prompt,
    max_tokens: int,
    rid: str | None = None,
    return_token_ids: bool = False,
    timeout_s: float,
) -> ChatReply:
    body = {
        **prompt.sampling,
        "messages": prompt.messages,
        "max_tokens": max_tokens,
        "stream": False,
        "return_meta_info": True,
        "return_token_ids": return_token_ids,
    }
    if rid is not None:
        body["rid"] = rid
    reply = _post_json(
        url=f"{url.rstrip('/')}/v1/chat/completions", body=body, timeout_s=timeout_s
    )
    try:
        choice = reply["choices"][0]
        return ChatReply(
            response_token_ids=(
                _required(mapping=choice, name="response_token_ids")
                if return_token_ids
                else None
            ),
            meta_info=_required(mapping=choice, name="meta_info"),
            usage=_required(mapping=reply, name="usage"),
        )
    except (KeyError, IndexError, TypeError) as error:
        raise ClientError(f"prompt {prompt.id}: reply lacks {error}") from error


def _required(*, mapping: dict[str, Any], name: str) -> Any:
    value = mapping[name]
    if value is None:
        raise KeyError(name)
    return value


def _post_json(*, url: str, body: dict[str, Any], timeout_s: float) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise ClientError(f"{url}: HTTP {error.code}: {detail}") from error
    except (OSError, http.client.HTTPException, ValueError) as error:
        raise ClientError(f"{url}: {error!r}") from error
