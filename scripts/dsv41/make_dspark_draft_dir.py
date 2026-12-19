"""Build a DSpark draft-only checkpoint dir from the DSV4.1 EXL3 export.

The truncated target dir drops every ``mtp.*`` tensor; the draft loader
(``DeepseekV4ForCausalLMDSpark``) reads only those, so it gets a dir holding just
them, with the target's config and ``num_nextn_predict_layers`` restored from the
export's ``text_config``. Reads only the shards that hold ``mtp.*`` keys.
"""

import argparse
import json
import os

from safetensors import safe_open
from safetensors.torch import save_file


EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".mul1")


def make_draft_dir(src: str, target_dir: str, out: str, dense_src: str = "") -> int:
    weight_map = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    dense_map = (
        json.load(open(os.path.join(dense_src, "model.safetensors.index.json")))["weight_map"] if dense_src else {}
    )
    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key.startswith("mtp."):
            dense = dense_src and key.endswith(EXL3_SUFFIXES) and ".ffn.experts." not in key
            path = os.path.join(dense_src, dense_map[key]) if dense else os.path.join(src, shard)
            by_shard.setdefault(path, []).append(key)
    tensors = {}
    for path, keys in sorted(by_shard.items()):
        with safe_open(path, "pt") as f:
            for key in keys:
                tensors[key] = f.get_tensor(key)
    src_cfg = json.load(open(os.path.join(src, "config.json")))
    nextn = src_cfg.get("text_config", src_cfg)["num_nextn_predict_layers"]
    cfg = json.load(open(os.path.join(target_dir, "config.json")))
    if "text_config" in cfg:
        cfg["text_config"]["num_nextn_predict_layers"] = nextn
    else:
        cfg["num_nextn_predict_layers"] = nextn
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "model.safetensors"))
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump({"weight_map": {k: "model.safetensors" for k in sorted(tensors)}},
              open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)
    return len(tensors)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--target-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dense-src", default="", help="another export of the same model (its index and mtp.* shards) to take the EXL3 "
                   "tensors outside the routed experts from, e.g. one that stores them at more bits")
    a = p.parse_args()
    print(make_draft_dir(a.src, a.target_dir, a.out, a.dense_src), "tensors")
