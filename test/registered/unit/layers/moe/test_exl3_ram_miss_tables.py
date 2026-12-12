"""The extent table ``exl3_ram_miss_tables`` builds for the native (in-graph) RAM-miss reader (CPU).

Row images are the only tables (plan 2026-09-29-hotpath-zero-overhead D4): file ``row * parts + p`` is root ``p``'s
image file of streamed row ``row``, and expert ``e``'s image is split across the roots as the policy splits its
page-rounded ``row_stride``, each part clipped at ``image_bytes``.
"""

import hashlib
import os

import pytest
import torch

from sglang.srt.layers.moe import exl3_row_image as ri
from sglang.srt.layers.moe.exl3_read_split import StaticSplitPolicy
from sglang.srt.layers.moe.expert_engine.formats.exl3_tables import (
    exl3_ram_miss_tables,
    open_service_row_images,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.expert_stream_ram_miss_fixtures import ram_miss_setup

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LAYERS, EXPERTS = 2, 7


class _Checkpoint:
    def __init__(self, tmp_path, weights=None):
        self.s = ram_miss_setup(tmp_path, capacity=2, layers=LAYERS, experts=EXPERTS, mirror_weights=weights)
        self.source = str(tmp_path)
        self.weights = (1.0,) if weights is None else tuple(weights)
        self.images = ri.open_row_images(self.s.roots, self.s.layout, self.source, range(LAYERS))
        self.image = self.images.layout

    @property
    def tables(self):
        return self.s.tables

    def build(self, **kwargs):
        return exl3_ram_miss_tables(self.s.layout, self.s.slabs, **kwargs)

    def clipped(self, policy):
        split = policy.plan(self.image.row_stride)
        return [
            (min(start, self.image.image_bytes), min(start + nbytes, self.image.image_bytes))
            for start, nbytes in zip(split.starts, split.part_bytes)
        ]


def test_one_root_reads_each_expert_image_whole(tmp_path):
    """Converted from the shard tables' test_no_roots_reproduces_the_single_file_reads: one part per row, reading the
    expert's whole image from its own offset in the layer's file, and nothing past it."""
    ck = _Checkpoint(tmp_path)
    t, image = ck.tables, ck.image
    assert t.row_images and t.parts == 1
    assert t.extents.shape == (LAYERS, EXPERTS, 1, 4) and t.starts.shape == (LAYERS, EXPERTS)
    for row in range(LAYERS):
        for expert in range(EXPERTS):
            assert t.extents[row, expert, 0].tolist() == [row, expert * image.row_stride, image.image_bytes, 0]
    assert not t.starts.any()
    assert t.paths == [ck.images.paths[layer][0] for layer in range(LAYERS)]
    assert t.file_sizes.tolist() == [os.path.getsize(p) for p in t.paths] == [EXPERTS * image.row_stride] * LAYERS
    assert t.slot_bytes == image.image_bytes


def test_two_equal_roots_split_every_row_in_two(tmp_path):
    ck = _Checkpoint(tmp_path, (1.0, 1.0))
    t, image = ck.tables, ck.image
    assert t.parts == 2 and t.extents.shape == (LAYERS, EXPERTS, 2, 4)
    (lo0, hi0), (lo1, hi1) = ck.clipped(StaticSplitPolicy((1.0, 1.0)))
    assert lo0 == 0 and hi0 == lo1 and hi1 == image.image_bytes  # the parts tile the image, and no more
    for row in range(LAYERS):
        for expert in range(EXPERTS):
            base = expert * image.row_stride
            assert t.extents[row, expert].tolist() == [
                [row * 2, base + lo0, hi0 - lo0, lo0],
                [row * 2 + 1, base + lo1, hi1 - lo1, lo1],
            ]
    # Row-major, root-minor: each layer's image file under root 0, then root 1.
    assert t.paths == [ck.images.paths[layer][part] for layer in range(LAYERS) for part in range(2)]
    assert all(path.startswith(ck.s.roots[i % 2]) for i, path in enumerate(t.paths))
    assert len(t.paths) == t.file_sizes.numel()


def test_a_zero_weight_root_keeps_its_part_with_no_bytes(tmp_path):
    ck = _Checkpoint(tmp_path, (1.0, 0.0))
    t, image = ck.tables, ck.image
    assert t.parts == 2
    for row in range(LAYERS):
        for expert in range(EXPERTS):
            (f0, o0, n0, d0), (f1, o1, n1, d1) = t.extents[row, expert].tolist()
            assert (n0, d0, o0) == (image.image_bytes, 0, expert * image.row_stride)
            assert (n1, d1) == (0, image.image_bytes)  # present, empty, positioned at the end of the image
            assert f1 == f0 + 1


def test_the_native_split_is_the_eager_split(tmp_path):
    weights = (3.0, 1.0, 2.0)
    ck = _Checkpoint(tmp_path, weights)
    t = ck.tables
    clipped = ck.clipped(StaticSplitPolicy(weights))
    for row in range(LAYERS):
        for expert in range(EXPERTS):
            assert t.extents[row, expert, :, 2].tolist() == [hi - lo for lo, hi in clipped]
            assert t.extents[row, expert, :, 3].tolist() == [lo for lo, _ in clipped]


def test_the_policy_is_planned_once(tmp_path):
    """Every expert's image has the same stride, so the split is planned once for all of them."""
    ck = _Checkpoint(tmp_path, (1.0, 1.0))
    calls = []

    class Counting(StaticSplitPolicy):
        def plan(self, length):
            calls.append(length)
            return super().plan(length)

    ck.build(roots=ck.s.roots, policy=Counting((1.0, 1.0)), row_images=ck.images)
    assert calls == [ck.image.row_stride]


def test_a_mixed_k_checkpoint_gets_each_layers_own_extents_sizes_and_segments(tmp_path):
    """Derived property: each layer's extents, file size, segments and slab row sizes come from its own image layout
    (layer 1 is K2, its rows smaller than layer 0's K3), and the slot is the largest layer's image. One image layout
    applied to every layer would read past a K2 layer's file and scatter its bytes at K3 offsets."""
    s = ram_miss_setup(tmp_path, capacity=2, layers=LAYERS, experts=EXPERTS, layer_bits={1: (2, 2)})
    images = ri.open_row_images(s.roots, s.layout, str(tmp_path), range(LAYERS))
    t = s.tables
    small, large = images.layouts[1], images.layouts[0]
    assert small.image_bytes < large.image_bytes and t.slot_bytes == large.image_bytes
    for row, image in enumerate((large, small)):
        assert t.extents[row, :, 0].tolist() == [
            [row, expert * image.row_stride, image.image_bytes, 0] for expert in range(EXPERTS)
        ]
        assert int(t.file_sizes[row]) == os.path.getsize(t.paths[row]) == EXPERTS * image.row_stride
        assert t.row_bytes[row].tolist() == list(image.row_bytes)
        assert t.segments[row].tolist() == [
            [n, 0, image.name_offsets[n], image.row_bytes[n]] for n in range(len(image.row_bytes))
        ]


def test_a_slab_sized_for_another_layer_is_refused(tmp_path):
    """Negative branch of the per-layer slab check: a K2 layer handed K3-sized slabs (one layer's row sizes taken for
    every layer) is refused, naming the layer, before the native reader could write K2 rows at K3 strides."""
    s = ram_miss_setup(tmp_path, capacity=2, layers=LAYERS, experts=EXPERTS, layer_bits={1: (2, 2)})
    images = ri.open_row_images(s.roots, s.layout, str(tmp_path), range(LAYERS))
    wrong = {0: s.slabs[0], 1: s.slabs[0]}
    with pytest.raises(ValueError, match="layer 1 .*slab rows hold"):
        exl3_ram_miss_tables(s.layout, wrong, roots=s.roots, policy=StaticSplitPolicy((1.0,)), row_images=images)


def test_tables_without_row_images_are_refused_naming_the_converter(tmp_path):
    """Shard tables would need the deleted bounce-and-pack path: refused, naming how to build images."""
    ck = _Checkpoint(tmp_path)
    with pytest.raises(ValueError, match="build_row_images"):
        ck.build()
    with pytest.raises(ValueError, match="row images only"):
        ck.build(roots=ck.s.roots, policy=StaticSplitPolicy((1.0,)), source_root=ck.source)


def test_inconsistent_mirror_arguments_are_refused(tmp_path):
    ck = _Checkpoint(tmp_path, (1.0, 1.0))
    with pytest.raises(ValueError, match="row images are on"):
        ck.build(roots=ck.s.roots[::-1], policy=StaticSplitPolicy((1.0, 1.0)), row_images=ck.images)
    with pytest.raises(ValueError, match="need the split policy"):
        ck.build(roots=ck.s.roots, row_images=ck.images)
    with pytest.raises(ValueError, match="plans 1 parts for 2 row-image roots"):
        ck.build(roots=ck.s.roots, policy=StaticSplitPolicy((1.0,)), row_images=ck.images)


# SHA-256 of every field of the EXL3 tables of _DIGEST_CASES, recorded on divix01 at cb42fe0b7b, before the table
# builder was made format-neutral.
_EXL3_TABLES_SHA256 = "2713d1421c3e726d59b1b619d076a88efc928b3f6797f885acfe2c665ba43e5d"

_DIGEST_CASES = (
    dict(mirror_weights=None),
    dict(mirror_weights=(1.0, 1.0)),
    dict(mirror_weights=(3.0, 1.0, 2.0)),
    dict(mirror_weights=(1.0, 1.0), layer_bits={1: (2, 2)}),
)


def _hash_tables(h, tables, *, source: str, slabs_by_layer) -> None:
    """Every field of ``tables``: slab addresses and keepalive as the (layer, name) slab they point at, paths relative
    to the checkpoint, tensors by dtype, shape and bytes."""
    owner = {
        slab.data_ptr(): (layer, name) for layer, slabs in slabs_by_layer.items() for name, slab in slabs.items()
    }
    for name, value in vars(tables).items():
        if name == "slabs":
            shown = [[owner[address] for address in row] for row in value.tolist()]
        elif name == "keepalive":
            shown = [owner[slab.data_ptr()] for slab in value]
        elif name in ("paths", "source_paths"):
            shown = [path.replace(source, "<source>") for path in value]
        elif isinstance(value, torch.Tensor):
            h.update(f"{name}:{value.dtype}:{tuple(value.shape)}:".encode())
            h.update(value.contiguous().numpy().tobytes())
            continue
        else:
            shown = value
        h.update(f"{name}={shown!r};".encode())



def _exl3_tables_digest(tmp_path) -> str:
    h = hashlib.sha256()
    for index, case in enumerate(_DIGEST_CASES):
        source = tmp_path / f"case{index}"
        source.mkdir()
        s = ram_miss_setup(source, capacity=2, layers=LAYERS, experts=EXPERTS, **case)
        weights = case["mirror_weights"] or (1.0,)
        mirrors = dict(roots=s.roots, policy=StaticSplitPolicy(weights), source_root=str(source))
        for layers in (range(LAYERS), [1]):
            slabs = {layer: s.slabs[layer] for layer in layers}
            images = open_service_row_images(s.layout, mirrors, True, dict.fromkeys(slabs))
            tables = exl3_ram_miss_tables(s.layout, slabs, **mirrors, row_images=images)
            _hash_tables(h, tables, source=str(source), slabs_by_layer=slabs)
    return h.hexdigest()


def test_exl3_tables_are_byte_identical_to_the_recorded_build(tmp_path):
    """DSV4.1's RAM-miss tables must not change when the builder serves other formats: every array and field EXL3
    produces (one to three roots, a mixed-K checkpoint, a subset of streamed layers) hashes to the recorded digest."""
    assert _exl3_tables_digest(tmp_path) == _EXL3_TABLES_SHA256



if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
