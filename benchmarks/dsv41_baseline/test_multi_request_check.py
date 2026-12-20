"""multi_request_check: its judging, and its phases against a fake server."""

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import multi_request_check as check
import pytest


def test_the_longest_gap_counts_waits_that_cross_the_windows_edges():
    assert check.longest_gap([0, 1, 2, 3, 10], 0.5, 3.5) == 7  # still open at the end
    assert check.longest_gap([0, 6, 7], 5, 7) == 6  # began before the start
    assert check.longest_gap([0, 1], 0, 9) == 8  # no token after
    assert check.longest_gap([], 2, 5) == 3


def test_kl_is_zero_for_equal_tops_and_counts_the_rest_of_the_mass():
    p = {1: math.log(0.6), 2: math.log(0.3)}
    assert check.kl(p, p) == pytest.approx(0, abs=1e-9)
    q = {1: math.log(0.5), 2: math.log(0.3)}
    assert check.kl(p, q) == pytest.approx(0.6 * math.log(0.6 / 0.5) + 0.1 * math.log(0.1 / 0.2))


def test_follow_reads_every_position_after_the_same_text():
    wanted, calls = [1, 2, 3, 4, 5], []

    def generate(ids, max_new):
        done = len(ids) - 1
        calls.append((ids, max_new))
        out = wanted[done:]
        if done == 0:
            out = [1, 9, 9, 9, 9]  # leaves the text at position 1
        return out, [{"at": done + i, "after": ids + out[:i]} for i in range(max_new)]

    tops = check.follow(generate, [0], wanted)
    assert calls == [([0], 5), ([0, 1, 2], 3)]
    assert [t["after"] for t in tops] == [[0] + wanted[:i] for i in range(5)]


def test_pool_moves_reads_the_resizers_own_log_line():
    import inspect

    from sglang.srt.managers.context_pool_resizer import ContextPoolResizer

    form = "Context pool: %d -> %d tokens (wanted %d), expert cache %d -> %d slots, %.0f ms"
    assert form in inspect.getsource(ContextPoolResizer.resize)
    assert check.pool_moves("x\n[t] " + form % (409600, 512000, 512000, 1013, 1000, 12.4)) == [
        (409600, 512000, 1013, 1000, 12)
    ]


class _Tokenizer:
    """One id per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _Fake(BaseHTTPRequestHandler):
    """Answers with the document's code and then dots, ``active`` requests at once."""

    active = threading.Semaphore(8)
    aborted: set = set()
    holding: dict = {}

    def log_message(self, *args):
        pass

    def do_GET(self):
        tokens = sum(self.holding.values())
        size = check.MAX_TOKENS if tokens > 5 * 390_000 else 1_024_000 if tokens > 500_000 else check.REST_TOKENS
        self._json({"internal_states": [{"memory_usage": {"token_capacity": size}}]})

    def _json(self, data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/abort_request":
            self.aborted.add(body["rid"])
            return self._json({})
        ids, max_new = body["input_ids"], body["sampling_params"]["max_new_tokens"]
        text = "".join(map(chr, ids))
        codes = check.CODE.findall(text)
        answer = (f" {codes[0]}." if codes else "").ljust(min(max_new, 2_000), ".")[:max_new]
        if not body.get("stream"):
            out = [ord(c) for c in answer]
            tops = [[[math.log(0.9), t, None], [math.log(0.05), 1, None]] for t in out]
            return self._json({"output_ids": out, "text": answer, "meta_info": {"output_top_logprobs": tops}})
        rid = body["rid"]
        with self.active:
            self.holding[rid] = len(ids)
            self.send_response(200)
            self.end_headers()
            time.sleep(len(ids) / 1e6)
            finish = {"type": "length"}
            for end in range(1, len(answer) + 1):
                if rid in self.aborted:
                    finish = {"type": "abort"}
                    break
                self._event(answer[:end], None)
                time.sleep(0.005)
            self._event(answer[:end], finish)
            self.holding.pop(rid)

    def _event(self, text, finish):
        data = {"text": text, "output_ids": [ord(c) for c in text], "meta_info": {"finish_reason": finish}}
        self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield check.Server(f"http://127.0.0.1:{httpd.server_port}", _Tokenizer(), [ord("a")] * 400_000)
    httpd.shutdown()


def _failed(result):
    return [c["criterion"] for c in result["checks"] if not c["pass"]]


def test_the_phases_pass_on_a_server_that_behaves(server, tmp_path):
    log = tmp_path / "server.log"
    log.write_text("")
    args = SimpleNamespace(base=None, log=None)
    assert _failed(check.alone(server, args)) == []
    prompts = {"128000": {"ttft_s": 60.0}, "399000": {"ttft_s": 60.0}}
    (tmp_path / "base.json").write_text(json.dumps({"step_ms_median": 1e-3, "prompts": prompts}))
    slow = check.alone(server, SimpleNamespace(base=str(tmp_path / "base.json"), log=None))
    assert _failed(slow) == ["median decode step alone (ms)"]
    assert _failed(check.eight(server, args)) == []
    assert _failed(check.shared(server, args)) == []
    assert _failed(check.resize(server, args)) == []


def test_a_server_that_runs_a_ninth_request_fails_the_queue_check(server, monkeypatch):
    monkeypatch.setattr(_Fake, "active", threading.Semaphore(9))
    assert _failed(check.eight(server, SimpleNamespace())) == ["the ninth starts after one of the eight ends"]
