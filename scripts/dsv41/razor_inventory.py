"""Read-only 1214 qualification. Compare every packed projection to its source."""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from safetensors import safe_open

MODEL = Path("/mnt/nvme0/dsv41-1214/dsv41-1214")
ROOTS = [Path(f"/mnt/nvme{i}/dsv41_1214/exl3_row_images") for i in (0, 2, 4)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, where):
    if not ok:
        raise ValueError(where)


def check_layer(layer, index):
    name = f"layer-{layer:03}.rows"
    paths = [root / name for root in ROOTS]
    sides = [Path(str(path) + ".digests.json") for path in paths]
    side = json.loads(sides[0].read_text())
    layout = side["layout"]
    stride = 8892416 if 18 <= layer <= 22 else 13316096
    require(side["layer"] == layer and side["file"] == name and
            layout["row_stride"] == stride and len(side["digests"]) == 384, name)
    require(all(p.stat().st_size == 384 * stride for p in paths), name)
    require(all(json.loads(s.read_text()) == side for s in sides), sides)
    for shard, size in side["source"]["shards"]:
        require((MODEL / shard).stat().st_size == size, shard)
    prefix = f"layers.{layer}.ffn.experts."
    handles = {}
    with paths[0].open("rb") as first, paths[1].open("rb") as second, paths[2].open("rb") as third:
        for expert, expected in enumerate(side["digests"]):
            row = first.read(stride)
            require(row == second.read(stride) == third.read(stride), (name, expert, "mirror"))
            image = memoryview(row)[:layout["image_bytes"]]
            require(hashlib.blake2b(image, digest_size=8).hexdigest() == expected, (name, expert))
            for field, offset, size in zip(layout["names"], layout["name_offsets"], layout["row_bytes"], strict=True):
                part, kind = field.split("_")
                start = offset
                for projection in part[1:]:
                    key = f"{prefix}{expert}.w{projection}.{kind}"
                    shard = index[key]
                    if shard not in handles:
                        handles[shard] = safe_open(MODEL / shard, framework="pt")
                    tensor = handles[shard].get_tensor(key)
                    data = memoryview(tensor.view(-1).numpy()).cast("B")
                    require(image[start:start + len(data)] == data, key)
                    start += len(data)
                require(start == offset + size, field)
    print(name, "verified", flush=True)
    return digest(sides[0])


def inventory():
    hashes = {p.name: digest(p) for p in MODEL.iterdir() if p.is_file() and p.suffix != ".safetensors"}
    require(hashes["config.json"] == "5d62d4739016779492e3599a8736323e3dca7966b67e807815d1dad10bf24685", "config")
    require(hashes["exl3_k_map.json"] == "eae12280cea7eebd5805a59da4522dc8ac4e64fa49dd13a46a565401232702cc", "K map")
    require("base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214" in (MODEL / "README.md").read_text(), "base")
    config = json.loads((MODEL / "config.json").read_text())
    require(config["quantization_config"]["quant_method"] == "exl3", "quant")
    bits = json.loads((MODEL / "exl3_k_map.json").read_text())
    require(bits["codebook"] == "mul1" and all(bits["routed"][str(i)] == (2 if 18 <= i <= 22 else 3) for i in range(40)), "bits")
    shards = {p.name: p.stat().st_size for p in sorted(MODEL.glob("*.safetensors"))}
    require(len(shards) == 45, "shards")
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda i: check_layer(i, index), range(40)))
    return dict(revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                hashes=hashes, shards=shards, sidecars=rows, verified_rows=15360)


if __name__ == "__main__":
    result = inventory()
    with Path(sys.argv[1]).open("x") as output:
        json.dump(result, output, indent=2)
