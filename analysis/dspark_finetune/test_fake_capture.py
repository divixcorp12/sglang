import hashlib
import json

import numpy as np
import pytest
import torch
from capture_driver import MANIFEST_FILE, PROMPTS_HASH_FILE
from capture_reader import iter_sessions
from dense_cache import open_cache
from fake_capture import CaptureSession, build_training_cache, write_capture
from fake_sessions import Verify
from verify_inputs import check_session

VERIFIES = [Verify(1), Verify(0, draft_probs_present=False), Verify(3)]
# Token 0, then each verify's accepted drafts and its bonus token.
COMMITTED = 8


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return build_training_cache(tmp_path_factory.mktemp("fake_capture_cache"))


def _sessions(capture):
    return {session.meta["session_id"]: session for session in iter_sessions(capture)}


def _manifest(capture):
    return [json.loads(line) for line in (capture / MANIFEST_FILE).read_text().splitlines()]


def _files(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_the_cache_is_built_from_the_synthetic_draft_under_root(tmp_path):
    cache = open_cache(build_training_cache(tmp_path, hidden_size=48))

    assert cache.manifest["draft_dir"] == str((tmp_path / "draft").resolve())
    assert cache.manifest["target_dir"] == str((tmp_path / "target").resolve())
    assert (cache.model.head_dim, cache.model.rope_dim, cache.model.hidden_size) == (80, 16, 48)


@pytest.mark.parametrize(
    "session",
    [
        CaptureSession(prompt_id="fit-py-0", verifies=VERIFIES),
        CaptureSession(prompt_id="fit-py-0", verifies=VERIFIES, response_len=3, window_rows_absent=2),
        CaptureSession(prompt_id="dev-rs-0", verifies=VERIFIES, temperature=None, sts_temperatures=None),
        CaptureSession(prompt_id="dev-chat-0", verifies=VERIFIES, schema_version=1, target_top_k=64, seed=7),
    ],
)
def test_a_session_loads_and_belongs_to_the_cache(tmp_path, cache_dir, session):
    cache = open_cache(cache_dir)

    capture = write_capture(tmp_path / "capture", cache=cache, sessions=[session])

    (loaded,) = _sessions(capture).values()
    check_session(session=loaded, cache=cache)
    meta, vocabulary = loaded.meta, cache.model.vocab_size
    response_len = COMMITTED if session.response_len is None else session.response_len
    assert (meta["num_generated_tokens"], meta["response_len"]) == (COMMITTED, response_len)
    assert meta["window"] == cache.model.window
    assert meta["window_rows_absent"] == session.window_rows_absent
    assert meta["schema_version"] == session.schema_version
    assert meta["sampling"] == ({} if session.temperature is None else {"temperature": session.temperature})
    if session.schema_version == 2:
        temperatures = session.sts_temperatures
        assert meta["sts_temperatures"] == (None if temperatures is None else list(temperatures))
    for tokens in (loaded.tokens, loaded.generated_tokens, loaded.verify_proposed_tokens, loaded.target_topk_ids):
        assert tokens.min() >= 0 and tokens.max() < vocabulary
    assert torch.from_numpy(np.array(loaded.features).view(np.int16)).view(torch.bfloat16).isfinite().all()


def test_the_target_distribution_is_consistent(tmp_path, cache_dir):
    cache = open_cache(cache_dir)
    session = CaptureSession(prompt_id="fit-py-0", verifies=VERIFIES)

    (loaded,) = _sessions(write_capture(tmp_path / "capture", cache=cache, sessions=[session])).values()

    logits = loaded.target_topk_logits.astype(np.float64)
    assert (np.diff(logits, axis=1) <= 0).all()
    mass = np.exp(logits - loaded.target_logsumexp[:, None]).sum(axis=1)
    assert (mass > 0).all() and (mass <= 1).all()
    assert all(len(set(row)) == len(row) for row in loaded.target_topk_ids.tolist())


def test_manifest_lines_name_the_listed_sessions(tmp_path, cache_dir):
    cache = open_cache(cache_dir)
    sessions = [
        CaptureSession(prompt_id="fit-py-0", verifies=VERIFIES, response_len=4),
        CaptureSession(prompt_id=None, verifies=VERIFIES),
        CaptureSession(prompt_id="dev-rs-0", verifies=VERIFIES),
    ]

    capture = write_capture(tmp_path / "capture", cache=cache, sessions=sessions)

    loaded, entries = _sessions(capture), _manifest(capture)
    assert len(loaded) == 3
    assert [entry["prompt_id"] for entry in entries] == ["fit-py-0", "dev-rs-0"]
    for entry in entries:
        session = loaded[entry["session_id"]]
        response = session.generated_tokens[: session.meta["response_len"]].tolist()
        assert entry == {
            "prompt_id": entry["prompt_id"],
            "sampling": {"temperature": 0.6},
            "session_id": entry["session_id"],
            "prompt_token_count": session.meta["prompt_len"],
            "generated_token_count": COMMITTED,
            "response_token_ids": response,
        }
    digest = (capture / PROMPTS_HASH_FILE).read_text().strip()
    assert len(digest) == len(hashlib.sha256().hexdigest())


def test_a_second_write_grows_the_capture_under_the_same_prompt_list(tmp_path, cache_dir):
    cache = open_cache(cache_dir)
    session = CaptureSession(prompt_id="fit-py-0", verifies=VERIFIES)
    capture = write_capture(tmp_path / "capture", cache=cache, sessions=[session])
    digest = (capture / PROMPTS_HASH_FILE).read_bytes()

    write_capture(capture, cache=cache, sessions=[session])

    assert len(_sessions(capture)) == 2
    assert len({entry["session_id"] for entry in _manifest(capture)}) == 2
    assert (capture / PROMPTS_HASH_FILE).read_bytes() == digest


def test_the_same_seed_gives_the_same_bytes(tmp_path, cache_dir):
    cache = open_cache(cache_dir)

    def files(name, seed):
        session = CaptureSession(prompt_id="fit-py-0", verifies=VERIFIES, seed=seed)
        return _files(write_capture(tmp_path / name, cache=cache, sessions=[session]))

    assert files("a", 0) == files("b", 0)
    assert files("a2", 1) != files("b2", 0)
