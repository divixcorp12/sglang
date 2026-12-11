"""Row images: expert rows re-laid so an O_DIRECT readv lands them in the slabs.

The format-neutral parts (:class:`RowImageFormat`, the layout, digests, manifest and
:func:`validate_row_images`) serve every format; EXL3's are described below, and GPTQ
INT3's, whose image is a repack rather than a copy, live in ``gptq_int3_row_image.py``.

A checkpoint row packs its tensors with no padding at odd file offsets, so its bytes
can only reach the per-name pinned slabs through a bounce buffer and a copy. A row
image is the same row with every byte already where the slabs hold it: the
streamed names' slab rows back to back, in the format's ``names`` order. Every slab
row is a multiple of 512 bytes, so every name starts on a 512-byte boundary of the
image, and a readv whose file offset and segment lengths are 512-aligned scatters an
image range into the slab rows (probe: analysis/dsv41-drive/direct-read-probe).

The byte mapping is ``image[image_offset(s) : + s.nbytes] = row[s.src_offset : +
s.nbytes]`` for each :class:`RowSegment` ``s`` of the format's segment map, the same
copies the packing path makes into the slabs.

On disk, under ``<mirror root>/exl3_row_images/``:

* ``layer-LLL.rows`` per layer: expert ``e``'s image at byte ``e * row_stride``,
  zero-padded to ``row_stride`` (``image_bytes`` rounded up to a page). A reader
  reads exactly ``image_bytes``; the padding is never read.
* ``manifest.json``, written last (by rename): the format, the image layouts (one per
  distinct row geometry; each layer names its own), the source it was built from, and
  a digest per row. A root without a complete manifest that matches the live layout is
  refused, never read.

Layers of a mixed-K checkpoint have different rows, so each layer's image layout is
derived from its own geometry (``Exl3ExpertLayout.geometry``).

This file holds the layout (:class:`RowImageLayout`), the packing and digest helpers,
the manifest read/write, and :func:`open_row_images`, which validates a set of roots.
The images are built by ``scripts/dsv41/build_row_images.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Iterable, Mapping, Sequence

import msgspec

from sglang.srt.layers.moe.expert_engine.formats.exl3 import (
    EXL3_STREAMED_NAMES,
    RowSegment,
    layer_segments,
)
from sglang.srt.layers.moe.exl3_expert_layout import Exl3ExpertLayout

ROW_IMAGE_SUBDIR = "exl3_row_images"
FORMAT = "exl3-row-images"
# 2: a layout per row geometry, named by each layer (mixed-K checkpoints).
VERSION = 2
MANIFEST = "manifest.json"
# O_DIRECT alignment on the mirror drives (XFS and ext4, 512 B logical blocks), for
# file offsets and segment lengths.
IO_ALIGN = 512
PAGE = 4096


class RowImageFormat(msgspec.Struct, frozen=True, kw_only=True):
    """What tells one format's row images apart on disk.

    ``names`` are the streamed slab names in image order, ``subdir`` the image directory under a root, ``format`` and
    ``version`` the manifest's, and ``builder`` the tool a missing manifest's error points at.
    """

    names: tuple[str, ...]
    subdir: str
    format: str
    version: int
    builder: str


EXL3_ROW_IMAGES = RowImageFormat(
    names=tuple(EXL3_STREAMED_NAMES),
    subdir=ROW_IMAGE_SUBDIR,
    format=FORMAT,
    version=VERSION,
    builder="scripts/dsv41/build_row_images.py",
)



def layer_file_name(layer_id: int) -> str:
    """The image file name of ``layer_id`` inside a root's image directory."""
    return f"layer-{layer_id:03d}.rows"


def row_image_dir(root: str, fmt: RowImageFormat = EXL3_ROW_IMAGES) -> str:
    """The directory holding ``root``'s row images and manifest of format ``fmt``."""
    return os.path.join(root, fmt.subdir)


class RowImageLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Where each streamed name's slab row sits in a row image.

    ``row_bytes`` and ``name_offsets`` are indexed in ``names`` order (the format's streamed names); ``segments`` is
    the segment map a copied image was derived from, empty for a format whose images are a repack (GPTQ INT3).
    Immutable, and serialized by ``to_json`` into the manifest, where a reader compares it against the live layout.
    """

    names: tuple[str, ...]
    row_bytes: tuple[int, ...]
    name_offsets: tuple[int, ...]
    image_bytes: int
    row_stride: int
    segments: tuple[RowSegment, ...]

    def image_offset(self, segment: RowSegment) -> int:
        """Byte offset in the image where ``segment`` lands."""
        return self.name_offsets[self.names.index(segment.name)] + segment.dst_offset

    def to_json(self) -> dict:
        """The manifest form of the layout."""
        return {
            "names": list(self.names),
            "row_bytes": list(self.row_bytes),
            "name_offsets": list(self.name_offsets),
            "image_bytes": self.image_bytes,
            "row_stride": self.row_stride,
            "segments": [
                [s.name, s.part, s.dst_offset, s.src_offset, s.nbytes]
                for s in self.segments
            ],
        }


def row_image_layout(
    segments: Sequence[RowSegment], *, names: Sequence[str]
) -> RowImageLayout:
    """The image layout of a format's segment map, for a format whose image copies checkpoint bytes (EXL3).

    Raises ``ValueError`` for a map a readv could not land directly: a name with no
    segment, gaps or overlaps within a name, a slab row that is not a multiple of
    512 bytes, or segments naming a tensor that is not streamed.
    """
    row_bytes = []
    for name in names:
        spans = sorted(
            (s.dst_offset, s.dst_offset + s.nbytes) for s in segments if s.name == name
        )
        if not spans:
            raise ValueError(f"row images: no segment fills streamed name {name}")
        cursor = 0
        for lo, hi in spans:
            if lo != cursor:
                raise ValueError(
                    f"row images: {name}'s segments leave a gap or overlap at byte {cursor}"
                )
            cursor = hi
        row_bytes.append(cursor)
    unknown = sorted({s.name for s in segments} - set(names))
    if unknown:
        raise ValueError(f"row images: segments name {unknown}, which are not streamed")
    return _back_to_back(names=names, row_bytes=row_bytes, segments=tuple(segments))


def slab_row_image_layout(*, names: Sequence[str], row_bytes: Sequence[int]) -> RowImageLayout:
    """The image layout of a format whose image is a repack, from each streamed name's slab row size (GPTQ INT3).

    Raises ``ValueError`` unless every name has a positive size that is a multiple of 512 bytes.
    """
    if len(row_bytes) != len(names):
        raise ValueError(f"row images: {len(row_bytes)} slab sizes for {len(names)} names")
    for name, size in zip(names, row_bytes):
        if size <= 0:
            raise ValueError(f"row images: {name}'s slab row is {size} B")
    return _back_to_back(names=names, row_bytes=row_bytes, segments=())


def _back_to_back(
    *, names: Sequence[str], row_bytes: Sequence[int], segments: tuple[RowSegment, ...]
) -> RowImageLayout:
    """The slab rows of ``names`` back to back, each on a 512-byte boundary, padded to a page per row."""
    for name, size in zip(names, row_bytes):
        if size % IO_ALIGN:
            raise ValueError(
                f"row images: {name}'s slab row is {size} B, not a multiple of {IO_ALIGN}"
            )
    offsets, at = [], 0
    for size in row_bytes:
        offsets.append(at)
        at += size
    return RowImageLayout(
        names=tuple(names),
        row_bytes=tuple(row_bytes),
        name_offsets=tuple(offsets),
        image_bytes=at,
        row_stride=-(-at // PAGE) * PAGE,
        segments=segments,
    )


def row_image_layouts(layout: Exl3ExpertLayout, layer_ids: Iterable[int]) -> dict[int, RowImageLayout]:
    """Each of ``layer_ids``' image layout, from its own row geometry (layers sharing a geometry share the object)."""
    by_geometry: dict[int, RowImageLayout] = {}
    out = {}
    for layer in sorted(layer_ids):
        g = layout.layer_geometry[layer]
        if g not in by_geometry:
            by_geometry[g] = row_image_layout(
                layer_segments(layout, layer), names=EXL3_ROW_IMAGES.names
            )
        out[layer] = by_geometry[g]
    return out


def image_of_row(
    layout: RowImageLayout, row: bytes | bytearray | memoryview
) -> bytearray:
    """The image (``image_bytes``, no padding) of one on-disk row.

    ``row`` is the record's ``nbytes`` from its file offset.
    """
    raw = memoryview(row)
    image = bytearray(layout.image_bytes)
    for s in layout.segments:
        if s.src_offset + s.nbytes > len(raw):
            raise ValueError(f"row images: segment {s} runs past the {len(raw)} B row")
        at = layout.image_offset(s)
        image[at : at + s.nbytes] = raw[s.src_offset : s.src_offset + s.nbytes]
    return image


def row_digest(image: bytes | bytearray | memoryview) -> str:
    """A short digest of one row image, recorded per row in the manifest."""
    return hashlib.blake2b(image, digest_size=8).hexdigest()


def source_fingerprint(layout: Exl3ExpertLayout, source_root: str) -> dict:
    """What an image set was built from.

    Every shard the layout reads (relative path, size) and a digest of the row
    records and tensor spans. Two layouts with equal fingerprints read the same
    bytes into the same places.
    """
    shards = sorted({r.path for r in layout.records.values()})
    records = hashlib.sha256()
    for key in sorted(layout.records):
        r = layout.records[key]
        records.update(
            f"{r.layer},{r.expert},{os.path.relpath(r.path, source_root)},{r.file_offset},{r.nbytes};".encode()
        )
    for geometry in layout.geometries:
        for t in geometry.tensors:
            records.update(
                f"{t.name},{t.rel_offset},{t.nbytes},{t.dtype},{tuple(t.shape)};".encode()
            )
        records.update(b"|")
    return {
        "shards": [
            [os.path.relpath(p, source_root), os.path.getsize(p)] for p in shards
        ],
        "num_layers": layout.num_layers,
        "num_experts": layout.num_experts,
        "row_bytes": [geometry.row_bytes for geometry in layout.geometries],
        "layer_geometry": list(layout.layer_geometry),
        "records_sha256": records.hexdigest(),
    }


def manifest_json(
    image_layouts: RowImageLayout | Mapping[int, RowImageLayout],
    fingerprint: dict,
    digests: Mapping[int, Sequence[str]],
    *,
    fmt: RowImageFormat = EXL3_ROW_IMAGES,
) -> dict:
    """The manifest of a complete image set of format ``fmt``.

    ``image_layouts`` is each layer's image layout, or one layout every layer shares.
    ``digests[layer_id][expert]`` is ``row_digest`` of that expert's image.
    """
    if isinstance(image_layouts, RowImageLayout):
        image_layouts = {layer: image_layouts for layer in digests}
    distinct: list[dict] = []
    layers = {}
    for layer, d in sorted(digests.items()):
        if image_layouts[layer].names != fmt.names:
            raise ValueError(
                f"row images: layer {layer}'s layout streams {image_layouts[layer].names}, not {fmt.format}'s names"
            )
        form = image_layouts[layer].to_json()
        if form not in distinct:
            distinct.append(form)
        layers[str(layer)] = {
            "file": layer_file_name(layer),
            "layout": distinct.index(form),
            "digests": list(d),
        }
    return {
        "format": fmt.format,
        "version": fmt.version,
        "complete": True,
        "layouts": distinct,
        "source": fingerprint,
        "layers": layers,
    }


def write_manifest(root: str, manifest: dict, *, fmt: RowImageFormat = EXL3_ROW_IMAGES) -> None:
    """Write ``manifest`` into ``root``'s image dir atomically.

    Atomic means tmp file, fsync, rename, fsync of the directory. Call it only after
    every layer file is written and fsynced: the manifest is what makes the set
    readable.
    """
    directory = row_image_dir(root, fmt)
    tmp = os.path.join(directory, MANIFEST + ".tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, os.path.join(directory, MANIFEST))
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_manifest(root: str, *, fmt: RowImageFormat = EXL3_ROW_IMAGES) -> dict:
    """Load ``root``'s manifest of format ``fmt``; raises ``ValueError`` if it does not exist."""
    path = os.path.join(row_image_dir(root, fmt), MANIFEST)
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        raise ValueError(
            f"row images: {path} is missing; build the images with {fmt.builder}"
        ) from None


class RowImageSet(msgspec.Struct, frozen=True, kw_only=True):
    """Validated row images on one or more roots.

    ``paths[layer_id][p]`` is root ``p``'s file for that layer, and ``layouts[layer_id]``
    its image layout. Only :func:`open_row_images` builds one.
    """

    roots: tuple[str, ...]
    layouts: Mapping[int, RowImageLayout]
    num_experts: int
    paths: Mapping[int, tuple[str, ...]]

    @property
    def layout(self) -> RowImageLayout:
        """The one image layout of a set whose layers all share it; raises for a mixed-K set."""
        distinct = set(self.layouts.values())
        if len(distinct) != 1:
            raise ValueError(
                f"these row images have {len(distinct)} image layouts (a mixed-K checkpoint); "
                "read each layer's from layouts[layer]"
            )
        return distinct.pop()


def validate_row_images(
    roots: Sequence[str],
    *,
    fmt: RowImageFormat,
    image_layouts: Mapping[int, RowImageLayout],
    source: dict,
    source_name: str,
    num_experts: int,
) -> RowImageSet:
    """The images of every layer of ``image_layouts`` on every root, for any format.

    Raises ``ValueError`` unless each root's manifest is complete, is of format ``fmt``, records ``source`` as what
    it was built from (``source_name`` names it in errors), gives each layer its layout of ``image_layouts``, carries
    the same row digests as the others, and its files have their full size.
    """
    if not roots:
        raise ValueError("row images need at least one root")
    layer_ids = sorted(image_layouts)
    first_digests = None
    paths: dict[int, list[str]] = {layer: [] for layer in layer_ids}
    for root in roots:
        m = read_manifest(root, fmt=fmt)
        where = row_image_dir(root, fmt)
        if m.get("format") != fmt.format or m.get("version") != fmt.version:
            raise ValueError(
                f"row images at {where}: format {m.get('format')!r} v{m.get('version')!r}, expected {fmt.format!r} v{fmt.version}"
            )
        if m.get("complete") is not True:
            raise ValueError(
                f"row images at {where}: the manifest is not marked complete"
            )
        if m.get("source") != source:
            raise ValueError(
                f"row images at {where}: built from a different source than {source_name}"
            )
        layers = m.get("layers", {})
        missing = [layer for layer in layer_ids if str(layer) not in layers]
        if missing:
            raise ValueError(f"row images at {where}: no images for layers {missing}")
        written = m.get("layouts", [])
        digests = {layer: layers[str(layer)]["digests"] for layer in layer_ids}
        for layer in layer_ids:
            paths[layer].append(
                _validated_layer_path(
                    where=where,
                    entry=layers[str(layer)],
                    written=written,
                    layer=layer,
                    image_layout=image_layouts[layer],
                    num_digests=len(digests[layer]),
                    num_experts=num_experts,
                )
            )
        if first_digests is None:
            first_digests = digests
        elif digests != first_digests:
            raise ValueError(
                f"row images at {where}: row digests differ from {row_image_dir(roots[0], fmt)}'s"
            )
    return RowImageSet(
        roots=tuple(roots),
        layouts=dict(image_layouts),
        num_experts=num_experts,
        paths={layer: tuple(p) for layer, p in paths.items()},
    )


def _validated_layer_path(
    *,
    where: str,
    entry: dict,
    written: list,
    layer: int,
    image_layout: RowImageLayout,
    num_digests: int,
    num_experts: int,
) -> str:
    """The file of one layer's manifest ``entry``; raises unless it names this layout, a digest per expert and a full file."""
    index = entry.get("layout")
    if not isinstance(index, int) or not 0 <= index < len(written):
        raise ValueError(f"row images at {where}: layer {layer} names no image layout")
    if written[index] != image_layout.to_json():
        raise ValueError(
            f"row images at {where}: layer {layer} was built for a different image layout than this "
            "checkpoint's"
        )
    if num_digests != num_experts:
        raise ValueError(
            f"row images at {where}: layer {layer} has {num_digests} digests for {num_experts} experts"
        )
    path = os.path.join(where, entry["file"])
    size = os.path.getsize(path) if os.path.exists(path) else -1
    want = num_experts * image_layout.row_stride
    if size != want:
        raise ValueError(f"row images: {path} is {size} B, expected {want}")
    return path



def open_row_images(
    roots: Sequence[str],
    layout: Exl3ExpertLayout,
    source_root: str,
    layer_ids: Iterable[int],
) -> RowImageSet:
    """The EXL3 images of ``layer_ids`` on every root.

    Raises ``ValueError`` unless each root's manifest is complete, describes this
    exact layout and source (each layer's image layout from its own row geometry),
    carries the same row digests as the others, and its files have their full size.
    """
    return validate_row_images(
        roots,
        fmt=EXL3_ROW_IMAGES,
        image_layouts=row_image_layouts(layout, layer_ids),
        source=source_fingerprint(layout, source_root),
        source_name=source_root,
        num_experts=layout.num_experts,
    )
