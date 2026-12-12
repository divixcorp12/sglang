"""The flat tables the native RAM-miss reader runs from.

``Exl3RamMissTables`` and ``row_image_ram_miss_tables`` flatten any format's row images
and each layer's pinned slabs into the int64 tensors the native thread reads;
``open_service_row_image_set`` opens the images. ``exl3_ram_miss_tables`` and
``open_service_row_images`` are their EXL3 callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

import torch

from sglang.srt.layers.moe.exl3_expert_layout import Exl3ExpertLayout
from sglang.srt.layers.moe.exl3_read_split import SplitPolicy, StaticSplitPolicy
from sglang.srt.layers.moe.exl3_row_image import (
    EXL3_ROW_IMAGES,
    RowImageLayout,
    RowImageSet,
    row_image_layouts,
)
from sglang.srt.layers.moe.expert_engine.formats.exl3 import EXL3_STREAMED_NAMES


@dataclass(frozen=True)
class Exl3RamMissTables:
    """The flat tables the native RAM-miss reader runs from.

    Dimensions: ``L`` streamed layers (ascending layer id is row order), ``E`` experts
    per layer, ``F`` files, ``P`` parts (mirror roots) per row, ``S`` segments per row.

    Files and extents:

    - ``paths``, ``source_paths``, ``file_sizes`` (int64 ``[F]``): per file, its path,
      the source shard it copies (itself with no mirror roots) and its size.
    - ``extents`` (int64 ``[L, E, P, 4]``): file index, aligned offset, aligned length
      and destination offset in the row's slot. Part ``p`` of a row is served by root
      ``p``. Parts sum to the row's aligned length, and a zero-length part means this
      root serves none of the row (no read is issued).
    - ``starts`` (int64 ``[L, E]``): where the row starts inside its aligned superset.
    - ``parts``: ``P``, mirror roots per row (1 with no roots).

    Destination, per layer (a mixed-K checkpoint's layers have rows of different sizes):

    - ``segments`` (int64 ``[L, S, 4]``): each layer's name index, destination offset,
      source offset and bytes. ``S`` is the same for every layer.
    - ``slabs`` (int64 ``[L, 6]``): slab base addresses in the format's streamed
      ``names`` order (``EXL3_STREAMED_NAMES`` for EXL3, ``SLAB_NAMES`` for GPTQ INT3).
      ``row_bytes`` (int64 ``[L, 6]``) is each layer's slab row sizes and
      ``capacity`` (int64 ``[L]``) each layer's row count.
    - ``slot_bytes``: bytes of the largest row slot, the largest layer's image size.

    ``row_images`` marks the only supported source: the files are row-image layer
    files (see ``exl3_row_image``), a row's parts tile its layer's image (``starts`` is
    0 and the extents' destination is the position in the image), each layer's segments
    are its six identity segments, and the reader reads straight into the slabs (its
    direct mode).

    ``keepalive`` holds every slab tensor whose address is in ``slabs``: the native
    reader writes through those raw addresses, so the tables must keep the slabs alive.
    """

    layer_ids: list[int]
    paths: list[str]
    source_paths: list[str]
    file_sizes: torch.Tensor
    extents: torch.Tensor
    starts: torch.Tensor
    parts: int
    segments: torch.Tensor
    slabs: torch.Tensor
    row_bytes: torch.Tensor
    capacity: torch.Tensor
    slot_bytes: int
    row_images: bool = False
    keepalive: tuple = field(default=(), repr=False, compare=False)


def exl3_ram_miss_tables(
    layout: Exl3ExpertLayout,
    slabs_by_layer: Mapping[int, Mapping[str, torch.Tensor]],
    *,
    roots: Sequence[str] = (),
    policy: Optional[SplitPolicy] = None,
    source_root: Optional[str] = None,
    row_images: Optional[RowImageSet] = None,
) -> Exl3RamMissTables:
    """Tables for the streamed layers in ``slabs_by_layer`` (ascending id is row order).

    ``row_images`` is an ``open_row_images`` set over ``roots``, split across them as
    ``policy`` splits the mirrors; see ``row_image_ram_miss_tables``. ``source_root`` is
    accepted only so ``mirror_table_args()`` can be passed whole.

    Row images are the only supported source: the native reader reads them with
    O_DIRECT straight into the slabs, and shard tables would need a bounce-and-pack
    path that no longer exists. A call without ``row_images`` raises ``ValueError``
    naming the converter.
    """
    # The images carry their own paths, so the mirrors' source root names nothing here.
    del source_root
    if row_images is None:
        raise ValueError(
            "the RAM-miss reader reads row images only: build them for this checkpoint with "
            "scripts/dsv41/build_row_images.py and pass the opened set (row_images=...); shard tables were refused"
        )
    return row_image_ram_miss_tables(
        names=EXL3_STREAMED_NAMES,
        image_layouts=row_image_layouts(layout, slabs_by_layer),
        num_experts=layout.num_experts,
        slabs_by_layer=slabs_by_layer,
        images=row_images,
        roots=roots,
        policy=policy,
    )


def _slab_table(
    layer_ids, slabs_by_layer, row_bytes: torch.Tensor, names
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every streamed layer's slab base addresses (int64 ``[L, len(names)]``, columns by
    ``names``' name -> index) and row counts.

    Raises ``ValueError`` for a slab the native reader could not write through its raw
    address: non-contiguous, not on the CPU, or with a row size other than its layer's
    ``row_bytes[row]``.
    """
    slabs = torch.empty((len(layer_ids), len(names)), dtype=torch.int64)
    capacity = torch.empty(len(layer_ids), dtype=torch.int64)
    for row, layer_id in enumerate(layer_ids):
        tensors = slabs_by_layer[layer_id]
        rows = {int(tensors[name].shape[0]) for name in names}
        if len(rows) != 1:
            raise ValueError(
                f"layer {layer_id}: pinned slabs disagree on their row count {rows}"
            )
        capacity[row] = rows.pop()
        for name, index in names.items():
            slab = tensors[name]
            if not slab.is_contiguous() or slab.device.type != "cpu":
                raise ValueError(
                    f"layer {layer_id} {name}: slab must be a contiguous CPU tensor"
                )
            per_row = slab.numel() * slab.element_size() // max(int(capacity[row]), 1)
            if per_row != int(row_bytes[row, index]):
                raise ValueError(
                    f"layer {layer_id} {name}: slab rows hold {per_row} B, expected {int(row_bytes[row, index])}"
                )
            slabs[row, index] = slab.data_ptr()
    return slabs, capacity


def row_image_ram_miss_tables(
    *,
    names: Sequence[str],
    image_layouts: Mapping[int, RowImageLayout],
    num_experts: int,
    slabs_by_layer: Mapping[int, Mapping[str, torch.Tensor]],
    images: RowImageSet,
    roots: Sequence[str] = (),
    policy: Optional[SplitPolicy] = None,
) -> Exl3RamMissTables:
    """The native reader's tables over any format's row images, each layer's from its own image layout.

    - ``names``: the format's streamed slab names in image order (EXL3's ``EXL3_STREAMED_NAMES``, GPTQ INT3's
      ``SLAB_NAMES``). The ``slabs`` and ``row_bytes`` columns and the segments' name indices follow it.
    - ``image_layouts``: every streamed layer's ``RowImageLayout`` (EXL3: ``row_image_layouts``; INT3:
      ``gptq_int3_row_image_layout`` for each layer); each one's ``names`` must be ``names``.
    - ``num_experts``: experts per layer, which ``images`` must hold.
    - ``slabs_by_layer``: the streamed layers' pinned slabs (ascending layer id is row order), a contiguous CPU tensor
      per name whose rows hold that name's ``row_bytes``.
    - ``images``: the set opened for at least the streamed layers (``open_row_images``,
      ``open_gptq_int3_row_images``), with exactly these layouts.
    - ``roots``, ``policy``: the mirror roots, empty for the images' own, and the split policy the mirrors use, which
      may be None only for one root.

    File ``row * parts + p`` is root ``p``'s image file of streamed row ``row``. Expert ``e``'s image is split across
    the roots as ``policy`` splits its layer's page-rounded ``row_stride``, each part clipped at ``image_bytes``. The
    last part ends exactly at the image's end because the padding after it is never read: a ``readv`` of it would run
    past the last slab row.

    Part ``p`` is ``(file, e * row_stride + start, bytes, start)``, with ``start`` its position in the image.
    ``starts`` is 0 and each layer's segments are the identity (name ``n``'s slab row is image bytes
    ``[name_offsets[n], + row_bytes[n])``), so piece ``j`` of the reader's geometry is exactly sub-read ``j``. Every
    length and offset is a multiple of 512, as the image layout's names are; the reader re-checks that at open against
    O_DIRECT's alignment. Raises ``ValueError`` for any argument that disagrees with another.
    """
    parts = len(images.roots)
    policy = _split_policy(images, roots=roots, policy=policy)
    layer_ids = sorted(slabs_by_layer)
    image_of = _streamed_image_layouts(
        names=names, image_layouts=image_layouts, num_experts=num_experts, images=images, layer_ids=layer_ids
    )
    extents = _extent_table(image_of, policy=policy, parts=parts, num_experts=num_experts)
    paths = [images.paths[layer][part] for layer in layer_ids for part in range(parts)]
    # Every root's file of a layer copies root 0's; the reader's open-time size check names that source.
    copied = [images.paths[layer][0] for layer in layer_ids for _ in range(parts)]
    file_bytes = [num_experts * image.row_stride for image in image_of for _ in range(parts)]
    row_bytes = torch.tensor([image.row_bytes for image in image_of], dtype=torch.int64).reshape(
        len(layer_ids), len(names)
    )
    slabs, capacity = _slab_table(
        layer_ids, slabs_by_layer, row_bytes, {name: index for index, name in enumerate(names)}
    )
    return Exl3RamMissTables(
        layer_ids=layer_ids,
        paths=paths,
        source_paths=copied,
        file_sizes=torch.tensor(file_bytes, dtype=torch.int64),
        extents=extents,
        starts=torch.zeros((len(layer_ids), num_experts), dtype=torch.int64),
        parts=parts,
        segments=_identity_segments(image_of, num_names=len(names)),
        slabs=slabs,
        row_bytes=row_bytes,
        capacity=capacity,
        slot_bytes=max((image.image_bytes for image in image_of), default=0),
        row_images=True,
        keepalive=tuple(slabs_by_layer[layer_id][name] for layer_id in layer_ids for name in names),
    )


def _split_policy(images: RowImageSet, *, roots: Sequence[str], policy: Optional[SplitPolicy]) -> SplitPolicy:
    """``policy``, or the whole-image policy of a single root; raises for roots other than the images'."""
    if tuple(roots) and tuple(roots) != tuple(images.roots):
        raise ValueError(f"row images are on {images.roots}, the tables were asked for roots {tuple(roots)}")
    if policy is not None:
        return policy
    if len(images.roots) != 1:
        raise ValueError("row images on several roots need the split policy the mirrors use")
    return StaticSplitPolicy((1.0,))


def _streamed_image_layouts(
    *,
    names: Sequence[str],
    image_layouts: Mapping[int, RowImageLayout],
    num_experts: int,
    images: RowImageSet,
    layer_ids: Sequence[int],
) -> list[RowImageLayout]:
    """Each streamed layer's image layout, in row order, once the images and the layouts are checked to agree."""
    if images.num_experts != num_experts:
        raise ValueError(f"row images hold {images.num_experts} experts per layer, the layout {num_experts}")
    missing = [layer for layer in layer_ids if layer not in images.paths]
    if missing:
        raise ValueError(f"row images were not opened for streamed layers {missing}")
    unknown = [layer for layer in layer_ids if layer not in image_layouts]
    if unknown:
        raise ValueError(f"no image layout was given for streamed layers {unknown}")
    foreign = [layer for layer in layer_ids if image_layouts[layer].names != tuple(names)]
    if foreign:
        raise ValueError(f"image layouts of layers {foreign} do not hold the names {tuple(names)} in that order")
    wrong = [layer for layer in layer_ids if images.layouts[layer] != image_layouts[layer]]
    if wrong:
        raise ValueError(
            f"row images of layers {wrong} were opened for a different row geometry than the tables are built from"
        )
    return [image_layouts[layer] for layer in layer_ids]


def _extent_table(
    image_of: Sequence[RowImageLayout], *, policy: SplitPolicy, parts: int, num_experts: int
) -> torch.Tensor:
    """int64 ``[L, E, P, 4]``: each part's file, image-file offset, bytes and position in the image."""
    # Layers sharing an image layout share its split: planned once per distinct layout.
    clipped_of = {}
    for image in image_of:
        if image not in clipped_of:
            clipped_of[image] = _clipped_parts(image, policy, parts)
    extents = torch.empty((len(image_of), num_experts, parts, 4), dtype=torch.int64)
    experts = torch.arange(num_experts, dtype=torch.int64)
    for row, image in enumerate(image_of):
        for part, (lo, hi) in enumerate(clipped_of[image]):
            extents[row, :, part, 0] = row * parts + part
            extents[row, :, part, 1] = experts * image.row_stride + lo
            extents[row, :, part, 2] = hi - lo
            extents[row, :, part, 3] = lo
    return extents


def _identity_segments(image_of: Sequence[RowImageLayout], *, num_names: int) -> torch.Tensor:
    """int64 ``[L, num_names, 4]``: name ``n``'s slab row is image bytes ``[name_offsets[n], + row_bytes[n])``."""
    return torch.tensor(
        [[[n, 0, image.name_offsets[n], image.row_bytes[n]] for n in range(num_names)] for image in image_of],
        dtype=torch.int64,
    ).reshape(len(image_of), num_names, 4)


def _clipped_parts(
    image: RowImageLayout, policy: SplitPolicy, parts: int
) -> list[tuple[int, int]]:
    """Each root's ``[lo, hi)`` of an image of ``image``'s layout: the policy's split of its
    ``row_stride``, clipped at ``image_bytes``."""
    split = policy.plan(image.row_stride)
    if len(split.part_bytes) != parts:
        raise ValueError(
            f"split policy plans {len(split.part_bytes)} parts for {parts} row-image roots"
        )
    return [
        (min(start, image.image_bytes), min(start + nbytes, image.image_bytes))
        for start, nbytes in zip(split.starts, split.part_bytes)
    ]


def open_service_row_images(
    layout, mirrors: dict, direct: bool, streamers
) -> RowImageSet:
    """Open the EXL3 row images the service reads with; they are its only row source.

    The images live beside the mirrored shards, one set per mirror root, and are split
    across the roots exactly as the mirrors are (``mirrors`` is
    ``mirror_table_args()``). See ``open_service_row_image_set`` for the refusals.
    ``open_row_images`` raises unless every root holds a complete set matching this
    checkpoint for every streamed layer, and names the converter
    (``scripts/dsv41/build_row_images.py``).
    """
    from sglang.srt.layers.moe.exl3_row_image import open_row_images

    return open_service_row_image_set(
        roots=mirrors["roots"] if mirrors else (),
        direct=direct,
        builder=EXL3_ROW_IMAGES.builder,
        opener=lambda roots: open_row_images(
            roots, layout, mirrors["source_root"], list(streamers)
        ),
    )


def open_service_row_image_set(
    *,
    roots: Sequence[str],
    direct: bool,
    builder: str,
    opener: Callable[[tuple[str, ...]], RowImageSet],
) -> RowImageSet:
    """Any format's row images for the RAM-miss service: ``opener(roots)`` once the service can read them.

    ``roots`` are ``SGLANG_EXPERT_STREAM_MIRROR``'s dirs, ``direct`` whether reads are O_DIRECT and ``builder`` the
    format's image builder, named by the refusals. ``opener`` validates the set (EXL3: ``open_row_images``; INT3:
    ``open_gptq_int3_row_images``). Raises ``RuntimeError`` without roots (there is nowhere to read from) and without
    O_DIRECT reads (the point is a ``readv`` straight into the pinned slabs).

    A direct read overwrites its victim slot from submission, so only the lease check
    in victim selection keeps a slot that a GPU copy may still be reading from being
    chosen.
    """
    if not roots:
        raise RuntimeError(
            "RAM miss: the RAM-miss service reads row images and needs SGLANG_EXPERT_STREAM_MIRROR's dirs (roots "
            f"holding images built by {builder})"
        )
    if not direct:
        raise RuntimeError(
            "RAM miss: the RAM-miss service reads row images and needs SGLANG_EXPERT_STREAM_FILE_READER=uring_direct"
        )
    return opener(tuple(roots))


