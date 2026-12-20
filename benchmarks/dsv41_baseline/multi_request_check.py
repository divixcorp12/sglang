"""The full-server acceptance checks for several active requests (spec F217), against a running server.

    python multi_request_check.py --url http://127.0.0.1:7867 --out DIR alone          # also on the base build
    python multi_request_check.py ... --base DIR/base/alone.json --log server.log eight shared resize cancel quality

Each phase writes DIR/<phase>.json with its measurements and a verdict per criterion. ``alone`` on the one-request base
build gives the decode step and times to first token the others are held to.``resize`` and ``quality`` grow the pool with requests that share one
long document, so its full size is reached without prefilling 2M tokens. Every other prompt starts with a nonce, so none
is served from the prefix cache."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REST_TOKENS, MAX_TOKENS = 409_600, 2_048_000
LONG_PROMPTS = (128_000, 399_000)
MAX_GAP_S = 5.0
SHARED_CODE = "GNT-6184"
SHARED_ANSWER = 4_000  # fits the 400,000-token limit beside the 395k shared document
CODE = re.compile(r"\b[A-Z]{3}-\d{4}\b")


# ---- judging (pure) ----


def gaps(times: list) -> list:
    return [b - a for a, b in zip(times, times[1:])]


def longest_gap(times: list, start: float, end: float) -> float:
    """The longest wait for a token inside [start, end], counting one that began before it or is still open at its end."""
    before = [t for t in times if t <= start][-1:]
    inside = [t for t in times if start < t < end]
    after = [t for t in times if t >= end][:1]
    marks = [*(before or [start]), *inside, *(after or [end])]
    return max(gaps(marks), default=0.0)


def judge(name: str, value, limit, ok: bool) -> dict:
    return {"criterion": name, "value": value, "limit": limit, "pass": bool(ok)}


def kl(p_top: dict, q_top: dict) -> float:
    """KL(p || q) over p's top tokens; what either side leaves out of them is one more outcome."""
    total, p_rest, q_rest, floor = 0.0, 1.0, 1.0, min(q_top.values())
    for token, lp in p_top.items():
        lq = q_top.get(token, floor)
        total += math.exp(lp) * (lp - lq)
        p_rest -= math.exp(lp)
        q_rest -= math.exp(lq)
    if p_rest > 1e-6:
        total += p_rest * math.log(p_rest / max(q_rest, 1e-6))
    return max(total, 0.0)





def follow(generate, prompt: list, wanted: list) -> list:
    """The top tokens at every position of ``wanted`` after ``prompt``. Where the output leaves ``wanted``, a new call
    goes on from there, so every position is read after the same text."""
    tops: list = []
    while len(tops) < len(wanted):
        done = len(tops)
        ids, new = generate(prompt + wanted[:done], len(wanted) - done)
        same = next((i for i, (a, b) in enumerate(zip(ids, wanted[done:])) if a != b), len(ids) - 1)
        tops += new[: same + 1]
    return tops



def pool_moves(log: str) -> list:
    """The scheduler's resize lines: (tokens before, after, slots before, after, ms)."""
    line = r"Context pool: (\d+) -> (\d+) tokens \(wanted \d+\), expert cache (\d+) -> (\d+) slots, (\d+) ms"
    return [tuple(map(int, m)) for m in re.findall(line, log)]


def ttft_alone(args) -> dict:
    """Each long prompt's time to first token on the one-request base build, for this corpus: how many experts a text
    routes to sets its time, so another text's timing is no reference. Empty without --base."""
    if not args.base:
        return {}
    prompts = json.loads(Path(args.base).read_text())["prompts"]
    return {int(tokens): run["ttft_s"] for tokens, run in prompts.items()}


# ---- the server ----


class Call(threading.Thread):
    """One streamed /generate request and when its tokens arrived."""

    def __init__(self, server: "Server", ids: list, max_new: int, *, ignore_eos: bool = False):
        super().__init__(daemon=True)
        self.server, self.ids, self.rid = server, ids, uuid.uuid4().hex
        self.sampling = {"max_new_tokens": max_new, "temperature": 0, "ignore_eos": ignore_eos}
        self.sent, self.times, self.output_ids, self.text, self.error, self.finish = 0.0, [], [], "", None, None

    def run(self):
        body = {"input_ids": self.ids, "sampling_params": self.sampling, "stream": True, "rid": self.rid}
        self.sent = time.monotonic()
        try:
            with self.server.post("/generate", body, timeout=7200) as response:
                for raw in response:
                    if not raw.startswith(b"data: ") or raw.startswith(b"data: [DONE]"):
                        continue
                    now, data = time.monotonic(), json.loads(raw[6:])
                    if "error" in data:
                        self.error = str(data["error"])
                        return
                    ids = data.get("output_ids") or []
                    if len(ids) > len(self.output_ids):
                        self.times.append(now)
                        self.output_ids, self.text = ids, data["text"]
                    self.finish = data["meta_info"].get("finish_reason") or self.finish
        except Exception as error:  # a worker thread: the phase reports it
            self.error = repr(error)

    @property
    def ttft(self):
        return self.times[0] - self.sent if self.times else None

    @property
    def ok(self) -> bool:
        return self.error is None and self.finish is not None and self.finish.get("type") != "abort"

    def wait_first(self, timeout: float = 7200) -> "Call":
        return self.wait_tokens(1, timeout)

    def wait_tokens(self, count: int, timeout: float = 7200) -> "Call":
        end = time.monotonic() + timeout
        while len(self.output_ids) < count and self.is_alive() and time.monotonic() < end:
            time.sleep(0.05)
        if len(self.output_ids) < count:
            raise RuntimeError(f"request {self.rid} gave {len(self.output_ids)} of {count} tokens: {self.error}")
        return self

    def abort(self):
        self.server.post("/abort_request", {"rid": self.rid}).read()

    def summary(self) -> dict:
        step = gaps(self.times)
        return {
            "prompt_tokens": len(self.ids),
            "output_tokens": len(self.output_ids),
            "ttft_s": self.ttft,
            "step_ms_median": statistics.median(step) * 1e3 if step else None,
            "step_ms_max": max(step) * 1e3 if step else None,
            "finish": self.finish,
            "error": self.error,
        }


class Server:
    def __init__(self, url: str, tokenizer, corpus: list):
        self.url, self.tokenizer, self.corpus = url.rstrip("/"), tokenizer, corpus
        self.shared: list | None = None

    def post(self, path: str, body: dict, timeout: float = 600):
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        return urllib.request.urlopen(request, timeout=timeout)

    def capacity(self) -> int:
        with urllib.request.urlopen(self.url + "/server_info", timeout=60) as response:
            states = json.load(response)["internal_states"]
        return int(states[0]["memory_usage"]["token_capacity"])

    def encode(self, text: str) -> list:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def prompt(self, tokens: int, ask: str, code: str | None = None, depth: float = 0.5) -> list:
        """``tokens`` ids: a nonce, the corpus with ``code`` hidden at ``depth``, and the question."""
        head, tail = self.encode(f"Document {uuid.uuid4().hex}\n\n"), self.encode(f"\n\n{ask}")
        note = self.encode(f"\n\nThe access code is {code}.\n\n") if code else []
        fill = tokens - len(head) - len(tail) - len(note)
        assert 0 < fill <= len(self.corpus), f"{tokens} tokens need {fill} of the corpus's {len(self.corpus)}"
        cut = int(fill * depth)
        return head + self.corpus[:cut] + note + self.corpus[cut:fill] + tail

    def recall(self, tokens: int, code: str, depth: float = 0.5) -> list:
        ask = "Question: what is the access code stated in the document above?\nAnswer: The access code is"
        return self.prompt(tokens, ask, code, depth)

    def shared_recall(self, name: str) -> list:
        """A question about one 395k document that every such request of this run shares as its cached prefix."""
        if self.shared is None:
            self.shared = self.prompt(395_000, "Questions follow.", SHARED_CODE)
        ask = f"\n\nReader {name} asks: what is the access code stated in the document above?\nAnswer: The access code is"
        return self.shared + self.encode(ask)

    def call(self, ids: list, max_new: int, **kw) -> Call:
        call = Call(self, ids, max_new, **kw)
        call.start()
        return call

    def answering(self, max_new: int = 100_000) -> Call:
        """A request that keeps writing until aborted."""
        return self.call(self.prompt(600, "Continue the document:"), max_new, ignore_eos=True).wait_first()

    def generate(self, ids: list, max_new: int) -> tuple:
        """Greedy tokens and the top tokens' log-probabilities at each. (Prompt log-probabilities are refused with
        --enable-decoder-swa-bounded-replay, so only generated positions can be compared.)"""
        body = {
            "input_ids": ids,
            "sampling_params": {"max_new_tokens": max_new, "temperature": 0, "ignore_eos": True},
            "return_logprob": True,
            "top_logprobs_num": 20,
        }
        with self.post("/generate", body, timeout=7200) as response:
            data = json.load(response)
        tops = [{int(item[1]): float(item[0]) for item in top} for top in data["meta_info"]["output_top_logprobs"]]
        assert len(tops) == len(data["output_ids"]) == max_new, (len(tops), len(data["output_ids"]), max_new)
        return data["output_ids"], tops



# ---- phases ----


def alone(server: Server, args) -> dict:
    server.call(server.prompt(600, "Continue the document:"), 256, ignore_eos=True).join()  # warm-up, not measured
    runs, checks, alone_s = {}, [], ttft_alone(args)
    for tokens in LONG_PROMPTS:
        call = server.call(server.recall(tokens, "KQX-4417"), 24)
        call.join()
        runs[tokens] = {**call.summary(), "recalled": "KQX-4417" in call.text}
        checks.append(judge(f"hidden code recalled, {tokens} tokens", call.text[:80], None, runs[tokens]["recalled"]))
        if alone_s:
            limit = alone_s[tokens] * 1.05
            ok = call.ttft is not None and call.ttft <= limit
            checks.append(judge(f"time to first token alone, {tokens} tokens (s)", call.ttft, limit, ok))
    decodes = []
    for _ in range(3):
        call = server.call(server.prompt(600, "Continue the document:"), 512, ignore_eos=True)
        call.join()
        decodes.append(call.summary())
    step = statistics.median(run["step_ms_median"] for run in decodes)
    if args.base:
        base = json.loads(Path(args.base).read_text())["step_ms_median"]
        checks.append(judge("median decode step alone (ms)", step, base * 1.03, step <= base * 1.03))
    return {"step_ms_median": step, "decodes": decodes, "prompts": runs, "checks": checks}


def eight(server: Server, args) -> dict:
    codes = [f"{a}{a}{b}-{i}{i}{i}7" for i, (a, b) in enumerate(zip("BCDFGHJKL", "MNPQRSTVW"))]
    sizes = [1_000, 2_000, 3_000, 4_500, 6_000, 1_500, 2_500, 12_000, 1_200]
    calls = []
    for code, size in zip(codes, sizes):
        calls.append(server.call(server.recall(size, code), 512, ignore_eos=True))
        time.sleep(0.2)
    for call in calls:
        call.join()
    active = calls[:8]
    together = max(c.times[0] for c in active if c.times) < min(c.times[-1] for c in active if c.times)
    first_end = min(c.times[-1] for c in active if c.times)
    ninth = calls[8].times[0] if calls[8].times else 0.0
    recalled = [code in call.text for code, call in zip(codes, calls)]
    return {
        "requests": [{**c.summary(), "recalled": r} for c, r in zip(calls, recalled)],
        "checks": [
            judge("all nine finish", [c.error for c in calls if not c.ok], None, all(c.ok for c in calls)),
            judge("eight answer at the same time", together, True, together),
            judge("the ninth starts after one of the eight ends", ninth - first_end, 0.0, ninth >= first_end),
            judge("every hidden code recalled", recalled, None, all(recalled)),
        ],
    }


def shared(server: Server, args) -> dict:
    runs, checks, alone_s = {}, [], ttft_alone(args)
    for tokens in LONG_PROMPTS:
        answer = server.answering()
        long = server.call(server.recall(tokens, "WZT-9026"), 24)
        long.join()
        end = time.monotonic()
        answer.abort()
        answer.join(60)
        first = long.times[0] if long.times else end
        gap = longest_gap(answer.times, long.sent, first)
        recalled = "WZT-9026" in long.text
        runs[tokens] = {"long": long.summary(), "longest_gap_s": gap, "recalled": recalled}
        checks += [
            judge(f"longest wait for a token beside a {tokens}-token prompt (s)", gap, MAX_GAP_S, gap <= MAX_GAP_S),
            judge(f"hidden code recalled, shared {tokens} tokens", long.text[:80], None, recalled),
        ]
        if tokens == 128_000 and alone_s:
            limit = 2.2 * alone_s[tokens]
            checks.append(judge("time to first token, 128k shared (s)", long.ttft, limit, (long.ttft or 1e9) <= limit))
    return {"runs": runs, "checks": checks}


def _wait_capacity(server: Server, size: int, timeout: float) -> tuple:
    start, seen = time.monotonic(), []
    while time.monotonic() - start < timeout:
        now = server.capacity()
        if not seen or seen[-1] != now:
            seen.append(now)
        if now == size:
            return True, time.monotonic() - start, seen
        time.sleep(1.0)
    return False, timeout, seen


def resize(server: Server, args) -> dict:
    """Grow to the maximum and back, twice, with a request answering while it grows. Five requests share one long
    document: each counts in full toward the pool's size, and its prefill is paid once."""
    start = Path(args.log).stat().st_size if args.log else 0
    cycles, checks = [], []
    for cycle in range(2):
        prime = server.call(server.shared_recall("prime"), 1)
        prime.join()
        answer = server.answering()
        calls = [server.call(server.shared_recall(str(i)), SHARED_ANSWER, ignore_eos=True) for i in range(5)]
        grown, grow_s, up = _wait_capacity(server, MAX_TOKENS, 600)
        recalled = []
        for call in calls:
            try:
                call.wait_tokens(24)
            except RuntimeError:
                pass
            recalled.append(SHARED_CODE in call.text)
        for call in calls:
            call.abort()
        for call in calls:
            call.join(120)
        # A page the answering request holds in the pool's tail can stop the shrink: recorded, not judged.
        early, _, _ = _wait_capacity(server, REST_TOKENS, 60)
        alive = answer.is_alive()
        answer.abort()
        answer.join(60)
        rested, rest_s, down = _wait_capacity(server, REST_TOKENS, 300)
        cycles.append({
            "prime": prime.summary(), "grow_s": grow_s, "sizes_up": up, "rested_while_answering": early,
            "rest_s": rest_s, "sizes_down": down, "answering": answer.summary(),
            "requests": [call.summary() for call in calls],
        })
        checks += [
            judge(f"cycle {cycle}: pool reaches its maximum", up[-1], MAX_TOKENS, grown),
            judge(f"cycle {cycle}: hidden code recalled by all five", recalled, None, all(recalled)),
            judge(f"cycle {cycle}: the answering request ran through the resizes", answer.error, None, alive),
            judge(f"cycle {cycle}: pool returns to rest", down[-1], REST_TOKENS, rested),
        ]
    after = server.call(server.recall(3_000, "PLV-3358"), 24)
    after.join()
    result = {"cycles": cycles}
    checks.append(judge("a request after the resizes is correct", after.text[:80], None, "PLV-3358" in after.text))
    if args.log:
        with open(args.log, "rb") as f:
            f.seek(start)
            moves = pool_moves(f.read().decode(errors="replace"))
        result["moves"] = moves
        # An earlier phase may have left the pool grown: the resting count is the one before a move away from rest.
        resting = [slots for before, _, slots, _, _ in moves if before == REST_TOKENS]
        slots = (resting[0], moves[-1][3]) if resting else (None, None)
        back = bool(resting) and slots[0] == slots[1]
        checks.append(judge("expert slots back at their resting count", slots[1], slots[0], back))
    return {**result, "checks": checks}


def cancel(server: Server, args) -> dict:
    answer = server.answering()
    long = server.call(server.prompt(128_000, "Summarize:"), 16)
    time.sleep(15)  # several pauses in
    long.abort()
    long.join(60)
    stopped = not long.is_alive()
    nxt = server.call(server.recall(32_000, "HRD-7710"), 24)
    nxt.join()
    alive = answer.is_alive()
    answer.abort()
    answer.join(60)
    rested, _, seen = _wait_capacity(server, REST_TOKENS, 300)
    return {
        "next": nxt.summary(),
        "checks": [
            judge("the cancelled prompt ends", long.error, None, stopped and not long.times),
            judge("the answering request goes on", answer.error, None, alive),
            judge("the next long prompt is correct", nxt.text[:80], None, "HRD-7710" in nxt.text),
            judge("the pool is at rest", seen[-1], REST_TOKENS, rested),
        ],
    }


def quality(server: Server, args) -> dict:
    """The idle server writes greedily and returns its top tokens at every position. The same positions are then
    compared while a long prompt takes turns and the pool grows and shrinks. A second idle run gives the noise floor."""
    texts = [server.prompt(2_000 + 500 * i, "Continue the document:") for i in range(4)]
    wanted = [server.generate(text, 256) for text in texts]

    def compare(runs: list) -> tuple:
        pairs = [(p, q) for (_, tops), run in zip(wanted, runs) for p, q in zip(tops, run)]
        agree = statistics.mean(max(p, key=p.get) == max(q, key=q.get) for p, q in pairs)
        return statistics.mean(kl(p, q) for p, q in pairs), agree, len(pairs)

    idle = compare([follow(server.generate, text, ids) for text, (ids, _) in zip(texts, wanted)])
    server.call(server.shared_recall("prime"), 1).join()
    log_start = Path(args.log).stat().st_size if args.log else 0
    long, done, sizes = server.call(server.prompt(LONG_PROMPTS[-1], "Summarize:"), 16), threading.Event(), set()

    def churn():
        while not done.is_set():
            calls = [server.call(server.shared_recall(str(i)), SHARED_ANSWER, ignore_eos=True) for i in range(2)]
            done.wait(20)
            sizes.add(server.capacity())
            for call in calls:
                call.abort()
            done.wait(40)
            sizes.add(server.capacity())

    churning = threading.Thread(target=churn, daemon=True)
    churning.start()
    with ThreadPoolExecutor(len(texts)) as pool:
        runs = list(pool.map(lambda pair: follow(server.generate, pair[0], pair[1][0]), zip(texts, wanted)))
    beside_long = not long.times
    done.set()
    churning.join(60)
    long.abort()
    long.join(60)
    mean_kl, top1, positions = compare(runs)
    result = {"positions": positions, "idle_kl": idle[0], "idle_top1": idle[1], "pool_sizes": sorted(sizes)}
    if args.log:
        with open(args.log, "rb") as f:
            f.seek(log_start)
            result["moves"] = pool_moves(f.read().decode(errors="replace"))
    return {
        **result,
        "checks": [
            judge("compared while the long prompt was running", beside_long, True, beside_long),
            judge("the pool changed size meanwhile", sorted(sizes), None, len(sizes) > 1),
            judge("mean KL, loaded against idle (nats)", mean_kl, 1e-3, mean_kl <= 1e-3),
            judge("top-1 agreement, loaded against idle", top1, 0.995, top1 >= 0.995),
        ],
    }


PHASES = {f.__name__: f for f in (alone, eight, shared, resize, cancel, quality)}


def load_corpus(tokenizer, root: Path, tokens: int) -> list:
    """Text of the repository's docs and sources, as ids. Anything that looks like a hidden code is dropped."""
    ids: list = []
    for path in sorted([*root.glob("docs/**/*.md*"), *root.glob("python/sglang/srt/**/*.py")]):
        ids += tokenizer.encode(CODE.sub("", path.read_text(errors="ignore")) + "\n\n", add_special_tokens=False)
        if len(ids) >= tokens:
            return ids
    raise SystemExit(f"the corpus under {root} has {len(ids)} tokens, {tokens} needed")


def main() -> int:
    import arm_env
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phases", nargs="+", choices=list(PHASES))
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base", help="alone.json of the one-request base build")
    parser.add_argument("--log", help="the server's log, for the resize lines")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(arm_env.MODEL_PATH)
    server = Server(args.url, tokenizer, load_corpus(tokenizer, Path(__file__).resolve().parents[2], 400_000))
    out, failed = Path(args.out), 0
    out.mkdir(parents=True, exist_ok=True)
    for name in args.phases:
        started = time.monotonic()
        result = PHASES[name](server, args)
        result["seconds"] = time.monotonic() - started
        (out / f"{name}.json").write_text(json.dumps(result, indent=1))
        print(f"== {name} ({result['seconds']:.0f} s)")
        for check in result["checks"]:
            failed += not check["pass"]
            print(f"{'PASS' if check['pass'] else 'FAIL'}  {check['criterion']}: {check['value']} (limit {check['limit']})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
