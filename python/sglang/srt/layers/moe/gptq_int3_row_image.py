"""GPTQ INT3 row images: each expert's six planes back to back, as the slabs and the INT3 kernels hold them.

An INT3 image is a repack of the sealed export's GPTQ words (``prepare_expert``'s low2/high1/FP16-scale planes), not
a copy of checkpoint bytes, so its layout comes from the planes' sizes (:func:`gptq_int3_row_image_layout`) rather
than a segment map. Its source is the export itself: the export manifest's SHA-256, every expert payload's identity
(path, size and SHA-256 as that manifest lists them) and the dims, read from the export rather than given by a caller.

On disk, under ``<root>/gptq_int3_row_images/``, the files and manifest are those of ``exl3_row_image.py``. The images
are built by ``scripts/mimo/build_int3_row_images.py``; :func:`open_gptq_int3_row_images` validates a set of roots,
and :func:`round_trip_mismatches` checks that an image unpacks to exactly the export's codes and scales.
"""

from __future__ import annotations

import errno
import hashlib
import json
import mmap
import os
import re
import struct
from typing import Iterable, Mapping, Sequence

import torch

from sglang.srt.layers.moe.cpu_experts.gptq_int3 import SLAB_NAMES, ExportedExperts
from sglang.srt.layers.moe.exl3_row_image import (
    PAGE,
    RowImageFormat,
    RowImageLayout,
    RowImageSet,
    slab_row_image_layout,
    validate_row_images,
)

GPTQ_INT3_ROW_IMAGES = RowImageFormat(
    names=tuple(SLAB_NAMES),
    subdir="gptq_int3_row_images",
    format="gptq-int3-row-images",
    version=1,
    builder="scripts/mimo/build_int3_row_images.py",
)

GROUP_SIZE = 128
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_PAYLOAD = re.compile(r"experts/layer-(\d+)/expert-(\d+)/weights\.safetensors")


def payload_path(layer: int, expert: int) -> str:
    """An expert's payload, relative to the export root (``ExportedExperts.load``'s naming)."""
    return f"experts/layer-{layer:02d}/expert-{expert:03d}/weights.safetensors"


def gptq_int3_plane_shapes(
    *, hidden_size: int, intermediate_size: int
) -> dict[str, tuple[tuple[int, int], torch.dtype]]:
    """One expert's planes, ``name -> (shape, dtype)`` in ``SLAB_NAMES`` order, as ``prepare_expert`` makes them.

    w13 stacks gate over up, ``2 * intermediate`` rows of ``hidden`` inputs; w2 has ``hidden`` rows of
    ``intermediate`` inputs. A row of K inputs holds K/4 low2 bytes, K/8 high1 bytes and K/128 FP16 scales.
    """
    for what, size in (("hidden_size", hidden_size), ("intermediate_size", intermediate_size)):
        if size <= 0 or size % GROUP_SIZE:
            raise ValueError(f"GPTQ INT3 row images: {what} {size} is not a positive multiple of {GROUP_SIZE}")
    w13_rows, w2_rows = 2 * intermediate_size, hidden_size
    return dict(
        zip(
            SLAB_NAMES,
            (
                ((w13_rows, hidden_size // 4), torch.uint8),
                ((w13_rows, hidden_size // 8), torch.uint8),
                ((w13_rows, hidden_size // GROUP_SIZE), torch.float16),
                ((w2_rows, intermediate_size // 4), torch.uint8),
                ((w2_rows, intermediate_size // 8), torch.uint8),
                ((w2_rows, intermediate_size // GROUP_SIZE), torch.float16),
            ),
        )
    )


def gptq_int3_row_image_layout(*, hidden_size: int, intermediate_size: int) -> RowImageLayout:
    """The image layout of one expert of these dims; MiMo's (6144, 2048) image is 14,745,600 B."""
    shapes = gptq_int3_plane_shapes(hidden_size=hidden_size, intermediate_size=intermediate_size)
    return slab_row_image_layout(
        names=GPTQ_INT3_ROW_IMAGES.names,
        row_bytes=[rows * cols * dtype.itemsize for (rows, cols), dtype in shapes.values()],
    )


def gptq_int3_dims(planes: Mapping[str, torch.Tensor]) -> tuple[int, int]:
    """``(hidden_size, intermediate_size)`` of one expert's ``prepare_expert`` planes."""
    return planes["w2_low2"].shape[0], planes["w13_low2"].shape[0] // 2


def export_experts(files: Mapping[str, dict]) -> dict[int, int]:
    """Each MoE layer of an export manifest's ``files`` and its expert count.

    Raises ``ValueError`` unless every layer holds experts ``0..E-1`` and every layer the same ``E``.
    """
    by_layer: dict[int, set[int]] = {}
    for relative in files:
        match = _PAYLOAD.fullmatch(relative)
        if match is not None:
            by_layer.setdefault(int(match.group(1)), set()).add(int(match.group(2)))
    if not by_layer:
        raise ValueError("GPTQ INT3 row images: the export lists no expert payloads")
    counts = {layer: len(experts) for layer, experts in by_layer.items()}
    for layer, experts in by_layer.items():
        if experts != set(range(len(experts))):
            raise ValueError(f"GPTQ INT3 row images: layer {layer}'s experts are not 0..{len(experts) - 1}")
    if len(set(counts.values())) != 1:
        raise ValueError(f"GPTQ INT3 row images: layers hold different expert counts {sorted(set(counts.values()))}")
    return dict(sorted(counts.items()))



def export_dims(export: ExportedExperts) -> tuple[int, int]:
    """``(hidden_size, intermediate_size)`` of the export, from the shapes its first payload's header gives.

    Plane sizes depend on the dims' product only, so the dims come from the export rather than from a caller; gate's
    scales are ``[hidden/128, intermediate]`` and down's ``[intermediate/128, hidden]``, which must agree.
    """
    layer = min(export_experts(export.files))
    relative = payload_path(layer, 0)
    path = (export.root / relative).resolve()
    if export.root not in path.parents:
        raise ValueError("export path escapes root")
    with open(path, "rb") as f:
        (header_size,) = struct.unpack("<Q", f.read(8))
        if header_size > export.files[relative]["bytes"]:
            raise ValueError(f"GPTQ INT3 row images: {relative} has a {header_size} B header, past its size")
        header = json.loads(f.read(header_size))
    prefix = f"model.layers.{layer}.mlp.experts.0."
    gate = header[f"{prefix}gate_proj.scales"]["shape"]
    down = header[f"{prefix}down_proj.scales"]["shape"]
    hidden, intermediate = down[1], gate[1]
    if gate[0] * GROUP_SIZE != hidden or down[0] * GROUP_SIZE != intermediate:
        raise ValueError(f"GPTQ INT3 row images: {relative}'s gate scales {gate} and down scales {down} disagree")
    return hidden, intermediate


def gptq_int3_source_fingerprint(export: ExportedExperts) -> dict:
    """What an INT3 image set was built from: the export manifest's SHA-256, every expert payload's identity, and the
    export's dims (which the layout alone does not tell apart: it depends on hidden * intermediate only).

    A payload's identity is its relative path, size and SHA-256 as the trusted manifest lists them, so the
    fingerprint follows the export's content, not where its files happen to sit.
    """
    payloads = hashlib.sha256()
    count = 0
    for relative in sorted(export.files):
        if _PAYLOAD.fullmatch(relative) is None:
            continue
        entry = export.files[relative]
        payloads.update(f"{relative},{entry['bytes']},{entry['sha256']};".encode())
        count += 1
    experts = export_experts(export.files)
    hidden_size, intermediate_size = export_dims(export)
    return {
        "export_manifest_sha256": export.manifest_sha256,
        "layers": list(experts),
        "num_experts": next(iter(experts.values())),
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "payloads": count,
        "payloads_sha256": payloads.hexdigest(),
    }


def image_of_planes(layout: RowImageLayout, planes: Mapping[str, torch.Tensor]) -> bytearray:
    """One expert's image (``image_bytes``, no padding) from its six planes; raises for a plane of the wrong size."""
    image = bytearray(layout.image_bytes)
    for name, offset, size in zip(layout.names, layout.name_offsets, layout.row_bytes):
        plane = planes[name]
        if plane.device.type != "cpu" or not plane.is_contiguous() or plane.numel() * plane.element_size() != size:
            raise ValueError(
                f"GPTQ INT3 row images: plane {name} is {plane.numel() * plane.element_size()} B "
                f"({plane.device}, contiguous {plane.is_contiguous()}), the layout holds {size} B"
            )
        image[offset : offset + size] = memoryview(plane.reshape(-1).view(torch.uint8).numpy())
    return image


def planes_of_image(
    layout: RowImageLayout, image: bytes | bytearray | memoryview, *, hidden_size: int, intermediate_size: int
) -> dict[str, torch.Tensor]:
    """The six planes an image holds, as tensors over a copy of its bytes."""
    shapes = gptq_int3_plane_shapes(hidden_size=hidden_size, intermediate_size=intermediate_size)
    data = torch.frombuffer(bytearray(image[: layout.image_bytes]), dtype=torch.uint8)
    out = {}
    for name, offset, size in zip(layout.names, layout.name_offsets, layout.row_bytes):
        shape, dtype = shapes[name]
        out[name] = data[offset : offset + size].view(dtype).reshape(shape)
    return out


def stored_codes(qweight: torch.Tensor) -> torch.Tensor:
    """The ``[K, N]`` 3-bit codes of a GPTQ ``qweight`` (``[K/32*3, N]`` int32), decoded 32 codes per 3 words.

    Deliberately not the adapter's ``_unpack``, so that a fault there cannot hide on both sides of a round trip.
    """
    words = qweight.to(torch.int64).bitwise_and(0xFFFFFFFF).reshape(-1, 3, qweight.shape[1])
    codes = []
    for n in range(32):
        word, bit = divmod(n * 3, 32)
        value = words[:, word] >> bit
        if bit > 29:
            value = value | (words[:, word + 1] << (32 - bit))
        codes.append((value & 7).to(torch.uint8))
    return torch.stack(codes, dim=1).reshape(-1, qweight.shape[1])


def plane_codes(low2: torch.Tensor, high1: torch.Tensor) -> torch.Tensor:
    """The ``[N, K]`` 3-bit codes of low2 ``[N, K/4]`` (2 bits per code, code 4j+i at bit 2i of byte j) and high1
    ``[N, K/8]`` (each code's third bit, code 8j+i at bit i of byte j)."""
    n = low2.shape[0]
    low = (low2.unsqueeze(-1) >> torch.arange(0, 8, 2, dtype=torch.uint8)) & 3
    high = (high1.unsqueeze(-1) >> torch.arange(8, dtype=torch.uint8)) & 1
    return low.reshape(n, -1) | (high.reshape(n, -1) << 2)


def round_trip_mismatches(
    planes: Mapping[str, torch.Tensor], stored: Mapping[str, Mapping[str, torch.Tensor]]
) -> list[str]:
    """What differs between one expert's image planes and the export's stored GPTQ tensors; empty when lossless.

    ``stored[projection]`` holds that projection's ``qweight`` and ``scales``. The planes' codes are unpacked from
    low2/high1 and their scales transposed back to GPTQ's ``[K/128, N]``; both must equal the stored ones bit for bit.
    """
    i = planes["w13_low2"].shape[0] // 2
    rows = {"gate_proj": ("w13", slice(0, i)), "up_proj": ("w13", slice(i, 2 * i)), "down_proj": ("w2", slice(None))}
    bad = []
    for projection, (prefix, part) in rows.items():
        codes = plane_codes(planes[f"{prefix}_low2"][part], planes[f"{prefix}_high1"][part])
        want = stored_codes(stored[projection]["qweight"]).t()
        if codes.shape != want.shape or not torch.equal(codes, want):
            bad.append(f"{projection} codes")
        scales = planes[f"{prefix}_scales"][part].t().contiguous().view(torch.int16)
        want_scales = stored[projection]["scales"].contiguous().view(torch.int16)
        if scales.shape != want_scales.shape or not torch.equal(scales, want_scales):
            bad.append(f"{projection} scales")
    return bad


def stored_projections(export: ExportedExperts, layer: int, expert: int) -> dict[str, dict[str, torch.Tensor]]:
    """The export's GPTQ ``qweight`` and ``scales`` of one expert, from a payload whose size and SHA-256 match the
    trusted manifest. Read with O_DIRECT, so a full readback does not fill the page cache."""
    from safetensors.torch import load

    relative = payload_path(layer, expert)
    entry = export.files[relative]
    path = (export.root / relative).resolve()
    if export.root not in path.parents:
        raise ValueError("export path escapes root")
    raw = _read_direct(str(path), entry["bytes"])
    if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"expert payload SHA/size mismatch: {relative}")
    tensors = load(bytes(raw))
    prefix = f"model.layers.{layer}.mlp.experts.{expert}."
    return {p: {f: tensors[f"{prefix}{p}.{f}"] for f in ("qweight", "scales")} for p in PROJECTIONS}


def _read_direct(path: str, nbytes: int) -> memoryview:
    """The whole file at ``path`` (``nbytes`` long), read with O_DIRECT where the filesystem takes it."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as error:
        if error.errno != errno.EINVAL:
            raise
        fd = os.open(path, os.O_RDONLY)
    try:
        buffer = mmap.mmap(-1, max(PAGE, -(-nbytes // PAGE) * PAGE))
        view, got = memoryview(buffer), 0
        while got < nbytes:
            count = os.preadv(fd, [view[got:]], got)
            if count <= 0:
                break
            got += count
        return view[:got]
    finally:
        os.close(fd)


def verify_expert_image(
    *,
    export: ExportedExperts,
    layout: RowImageLayout,
    layer: int,
    expert: int,
    image: bytes | bytearray | memoryview,
    hidden_size: int,
    intermediate_size: int,
) -> list[str]:
    """Every way one expert's image differs from the export; empty when it is exact.

    The image must unpack to the payload's stored codes and scales (:func:`round_trip_mismatches`) and equal, byte for
    byte, the planes ``ExportedExperts.load_into`` writes for the same expert.
    """
    planes = planes_of_image(layout, image, hidden_size=hidden_size, intermediate_size=intermediate_size)
    bad = round_trip_mismatches(planes, stored_projections(export, layer, expert))
    shapes = gptq_int3_plane_shapes(hidden_size=hidden_size, intermediate_size=intermediate_size)
    loaded = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in shapes.items()}
    export.load_into(layer, expert, loaded)
    if image_of_planes(layout, loaded) != bytes(image[: layout.image_bytes]):
        bad.append("load_into planes")
    return bad


def open_gptq_int3_row_images(
    roots: Sequence[str], *, export: ExportedExperts, layer_ids: Iterable[int]
) -> RowImageSet:
    """The INT3 images of ``layer_ids`` on every root, for the verified ``export`` (its dims come from the export).

    Raises ``ValueError`` unless every layer is one of the export's MoE layers and each root's manifest is complete,
    is of this format, was built from this export (manifest SHA-256, payloads and dims), holds this layout and the
    same row digests as the other roots, and its files have their full size.
    """
    experts = export_experts(export.files)
    layer_ids = sorted(layer_ids)
    unknown = [layer for layer in layer_ids if layer not in experts]
    if unknown:
        raise ValueError(f"GPTQ INT3 row images: layers {unknown} are not MoE layers of the export")
    source = gptq_int3_source_fingerprint(export)
    layout = gptq_int3_row_image_layout(
        hidden_size=source["hidden_size"], intermediate_size=source["intermediate_size"]
    )
    return validate_row_images(
        roots,
        fmt=GPTQ_INT3_ROW_IMAGES,
        image_layouts={layer: layout for layer in layer_ids},
        source=source,
        source_name=str(export.root),
        num_experts=next(iter(experts.values())),
    )
