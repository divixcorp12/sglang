"""Private text resource pilot. Launch under the disk and GPU locks for timed stages."""
import argparse
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests
import torch

from razor_inventory import MODEL, digest, require
from sglang.srt.calibration.razor_hope.capture import checksum, specs, verify

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/dsv41_baseline"))
import arm_env

PORT = 31984
URL = f"http://127.0.0.1:{PORT}"


def write(path, value):
    with path.with_suffix(".tmp").open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    path.with_suffix(".tmp").rename(path)


def histories():
    """Synthetic, independent problems for capacity measurement only."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    for i, length in enumerate([2048] * 48 + [1696]):
        rng = random.Random(121400 + i)
        rows = [f"{rng.randrange(1000000)} {rng.randrange(1000000)}" for _ in range(600)]
        problem = ("Write Python to find the largest absolute difference between paired readings."
                   if i % 2 else "Find the median sum of the following pairs. Explain the computation.")
        messages = [dict(role="user", content=problem + "\n" + "\n".join(rows))]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        require(len(tokens) >= length, "short prompt")
        yield dict(history=i, seed=121400+i, source="synthetic", modality="text",
                   split="resource", domain="code" if i % 2 else "math", ids=tokens[:length])


def prepare(out):
    inventory = json.loads((out / "inventory.json").read_text())
    require(inventory["verified_rows"] == 15360, "incomplete inventory")
    for name, expected in inventory["hashes"].items():
        require(digest(MODEL / name) == expected, name)
    config = json.loads((MODEL / "config.json").read_text())["text_config"]
    expected = dict(num_hidden_layers=40, hidden_size=5120, moe_intermediate_size=2304,
                    n_routed_experts=384, num_experts_per_tok=6, n_shared_experts=1,
                    hc_mult=4, routed_scaling_factor=1.5, engram_layer_ids=[1, 14],
                    dspark_n_routed_experts=128, dspark_num_experts_per_tok=3)
    require(all(config[k] == v for k, v in expected.items()), "architecture drift")
    data = list(histories())
    require(sum(len(d["ids"]) for d in data) == 100000, "token count")
    write(out / "corpus.json", data)
    write(out / "RUN.json", dict(schema=1, revision=revision(), inventory=checksum(out / "inventory.json"),
                                 corpus=checksum(out / "corpus.json"), target=digest(Path(arm_env.MODEL_PATH) / "config.json"),
                                 stages=[8192, 100000], scale=1.5, direct_layers=[0,1,14,*range(17,24),39],
                                 max_bias=.02, min_spearman=.98, max_regret=.02,
                                 hardware=subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv"], text=True),
                                 torch_version=torch.__version__, python=sys.version, seed=121400,
                                 masks="all-keep", codebook="mul1", domain_weights=None, hot_mb=10752, mem_fraction_static=.73,
                                 context=8192, max_total_tokens=16384, decoder_replay=False, hicache=False, cpu_experts=False,
                                 replay="stride per chunk, approximately 128 samples", precision="EXL3",
                                 scope="synthetic text capacity only", export=False))


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def request(ids, generate=1):
    start = time.monotonic()
    response = requests.post(URL + "/generate", json=dict(input_ids=ids, return_logprob=True,
                             sampling_params=dict(max_new_tokens=generate, temperature=0, ignore_eos=True)), timeout=900)
    response.raise_for_status()
    result = response.json()
    require(result["meta_info"]["prompt_tokens"] == len(ids), "prompt length")
    return dict(seconds=time.monotonic()-start, output=result["output_ids"],
                logprobs=result["meta_info"]["output_token_logprobs"])


def run(root, data, capture):
    from razor_resources import monitor

    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", PORT))
    env = dict(os.environ)
    env.update(arm_env.base_env())
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Serving only needs the final SWA tail past the last KV source. Calibration
    # needs all prompt rows, so turn off both tail replay and its layer-major driver.
    env["SGLANG_LAYER_MAJOR_PREFILL_MIN_TOKENS"] = "0"
    env["SGLANG_EXPERT_STREAM_HOT_GPU_MB"] = "10752"
    env["SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS"] = "0"
    args = arm_env.ServerArgs(port=PORT, host="127.0.0.1", mem_fraction_static="0.73",
                              context_length=8192, max_total_tokens=16384).argv()
    start = args.index("--enable-decoder-swa-bounded-replay")
    end = args.index("--language-model-only")
    args[start:end] = ["--no-enable-decoder-swa-bounded-replay"]
    if capture:
        args.extend(["--forward-hooks", json.dumps(specs(root))])
    with (root / "server.log").open("x") as log:
        proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            with monitor(root, proc):
                for _ in range(600):
                    require(proc.poll() is None, "server exited")
                    try:
                        if requests.get(URL + "/health", timeout=2).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(2)
                else:
                    raise TimeoutError("startup")
                if capture:
                    (root / "armed").touch(exist_ok=False)
                results = []
                for item in data:
                    for attempt in range(41):
                        flushed = requests.post(URL + "/flush_cache", timeout=60)
                        if flushed.status_code != 400 or attempt == 40:
                            flushed.raise_for_status()
                            break
                        time.sleep(.25)
                    results.append(request(item["ids"], 8))
                    write(root / f"request-{item['history']:03}.json", results[-1])
                return results
        finally:
            (root / "armed").unlink(missing_ok=True)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "baseline", "capture", "oracle"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, choices=[8192, 100000], default=8192)
    opts = parser.parse_args()
    out = opts.out.resolve()
    if opts.stage == "prepare":
        return prepare(out)
    manifest = json.loads((out / "RUN.json").read_text())
    require(manifest["revision"] == revision() and manifest["corpus"] == checksum(out / "corpus.json")
            and manifest["inventory"] == checksum(out / "inventory.json")
            and manifest["target"] == digest(Path(arm_env.MODEL_PATH) / "config.json"), "stale manifest")
    free = int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"]))
    require(free >= 31000, "GPU occupied")
    disk = shutil.disk_usage(out)
    require(disk.free - 128 * 2**30 > disk.free * .2, "scratch reserve")
    root = out / f"{opts.stage}-{opts.tokens}"
    root.mkdir()
    try:
        data = json.loads((out / "corpus.json").read_text())[:4 if opts.tokens == 8192 else 49]
        if opts.stage == "oracle":
            from sglang.srt.calibration.razor_hope.replay import compare
            os.environ.update(arm_env.base_env())
            result = compare(out / f"capture-{opts.tokens}", MODEL, manifest)
        else:
            capture = opts.stage == "capture"
            baseline = out / f"baseline-{opts.tokens}" / "result.json"
            if capture:
                reference = json.loads(baseline.read_text())["requests"]
            responses = run(root, data, capture)
            result = dict(requests=responses, tokens=opts.tokens, verdict="measured")
            if capture:
                require([r["output"][0] for r in reference] == [r["output"][0] for r in responses], "first token drift")
                result["files"] = verify(root, opts.tokens)
        write(root / "result.json", result)
    except Exception as exc:
        write(root / "failure.json", dict(verdict="fail", reason=str(exc)))
        raise


if __name__ == "__main__":
    main()
