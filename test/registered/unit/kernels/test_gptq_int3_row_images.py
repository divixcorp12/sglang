"""GPTQ INT3 row images (gptq_int3_row_image) and their builder, scripts/mimo/build_int3_row_images.py.

Every export here is a few experts of small dims under ``tmp_path``; the builder's reads and writes are O_DIRECT, as on
the drives.
"""

import contextlib
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "scripts", "mimo"))

import build_int3_row_images as bir  # noqa: E402

from sglang.kernels.ops.io.uring_file_reader import UringFileReader  # noqa: E402
from sglang.srt.layers.moe import exl3_row_image as ri  # noqa: E402
from sglang.srt.layers.moe import gptq_int3_row_image as gri  # noqa: E402
from sglang.srt.layers.moe.cpu_experts.gptq_int3 import (  # noqa: E402
    SLAB_NAMES,
    ExportedExperts,
    prepare_expert,
    prepare_projection,
)
from sglang.srt.layers.moe.exl3_read_split import StaticSplitPolicy  # noqa: E402
from sglang.srt.layers.moe.expert_engine.formats.exl3 import EXL3_STREAMED_NAMES  # noqa: E402
from sglang.srt.layers.moe.expert_engine.formats.exl3_tables import row_image_ram_miss_tables  # noqa: E402
from sglang.srt.layers.moe.row_image_row_source import RowImageRowSource  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang.test.gptq_int3_fake_export import projection, write_fake_int3_export  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

LAYERS, EXPERTS = [1, 2], 5
# Small dims whose six planes are all multiples of 512 B; the 38,400 B image pads to a 40,960 B stride.
HIDDEN, INTERMEDIATE = 256, 128


def test_int3_layout_is_prepare_expert_planes_back_to_back_and_mimos_sizes():
    """The layout is derived from dims, the planes from the export: the two must agree byte for byte, and MiMo's
    (hidden 6144, intermediate 2048) sizes are the ones the slab and kernel side were sized for."""
    hidden, intermediate = 6144, 2048
    planes = prepare_expert(
        *(
            prepare_projection(projection(n, k, seed))
            for n, k, seed in ((intermediate, hidden, 1), (intermediate, hidden, 2), (hidden, intermediate, 3))
        )
    )
    layout = gri.gptq_int3_row_image_layout(hidden_size=hidden, intermediate_size=intermediate)
    assert layout.names == SLAB_NAMES
    assert layout.row_bytes == tuple(planes[name].numel() * planes[name].element_size() for name in SLAB_NAMES)
    assert layout.row_bytes == (6_291_456, 3_145_728, 393_216, 3_145_728, 1_572_864, 196_608)
    assert layout.image_bytes == layout.row_stride == 14_745_600
    assert gri.gptq_int3_dims(planes) == (hidden, intermediate)
    image = gri.image_of_planes(layout, planes)
    back = gri.planes_of_image(layout, image, hidden_size=hidden, intermediate_size=intermediate)
    assert all(torch.equal(back[name].view(torch.uint8), planes[name].view(torch.uint8)) for name in SLAB_NAMES)


class _Case:
    def __init__(self, tmp_path):
        self.export_root = str(tmp_path / "export")
        os.mkdir(self.export_root)
        self.sha = write_fake_int3_export(
            self.export_root, layers=LAYERS, experts=EXPERTS, hidden=HIDDEN, intermediate=INTERMEDIATE
        )
        self.roots = [str(tmp_path / "nvme_a"), str(tmp_path / "nvme_b")]
        for root in self.roots:
            os.mkdir(root)
        self.lock = str(tmp_path / "rowimg-disk.lock")
        self.layout = gri.gptq_int3_row_image_layout(hidden_size=HIDDEN, intermediate_size=INTERMEDIATE)

    def run(self, *extra, sha=None):
        return bir.main(
            [
                "--export-root", self.export_root,
                "--manifest-sha256", sha or self.sha,
                "--roots", os.pathsep.join(self.roots),
                "--threads", "2",
                "--lock", self.lock,
                *extra,
            ]
        )  # fmt: skip

    def export(self):
        return ExportedExperts(self.export_root, expected_manifest_sha256=self.sha)

    def image(self, root, layer, expert):
        with open(bir.layer_path(root, layer), "rb") as f:
            f.seek(expert * self.layout.row_stride)
            return f.read(self.layout.row_stride)

    def flip(self, path, at):
        with open(path, "r+b") as f:
            f.seek(at)
            (byte,) = f.read(1)
            f.seek(-1, os.SEEK_CUR)
            f.write(bytes([byte ^ 0x01]))


def test_build_writes_each_experts_planes_and_the_set_opens_and_round_trips(tmp_path):
    case = _Case(tmp_path)
    assert case.run() == bir.EXIT_OK
    export = case.export()
    images = gri.open_gptq_int3_row_images(case.roots, export=export, layer_ids=LAYERS)
    assert images.paths[2] == tuple(os.path.join(r, "gptq_int3_row_images", "layer-002.rows") for r in case.roots)
    manifest = ri.read_manifest(case.roots[0], fmt=gri.GPTQ_INT3_ROW_IMAGES)
    assert (manifest["format"], manifest["version"]) == ("gptq-int3-row-images", 1)
    assert manifest["source"]["export_manifest_sha256"] == case.sha
    for root in case.roots:
        for layer in LAYERS:
            for expert in range(EXPERTS):
                row = case.image(root, layer, expert)
                planes = export.load(layer, expert)
                assert row[: case.layout.image_bytes] == gri.image_of_planes(case.layout, planes)
                assert row[case.layout.image_bytes :] == bytes(case.layout.row_stride - case.layout.image_bytes)
    assert case.run("--verify") == bir.EXIT_OK
    assert case.run("--verify", "--layers", "2") == bir.EXIT_NOT_COMPLETE


def test_the_round_trip_catches_a_changed_code_scale_or_plane_byte(tmp_path):
    """Digests only prove the bytes are the ones written; the round trip must also catch a repack that wrote the wrong
    bytes, and name the projection: a changed code bit in up's and down's planes and a changed gate scale fail it."""
    case = _Case(tmp_path)
    export = case.export()
    image = gri.image_of_planes(case.layout, export.load(1, 3))
    kwargs = dict(export=export, layout=case.layout, layer=1, expert=3, hidden_size=HIDDEN, intermediate_size=INTERMEDIATE)
    assert gri.verify_expert_image(image=image, **kwargs) == []
    names = dict(zip(case.layout.names, case.layout.name_offsets))
    for at, finding in (
        (names["w13_high1"] + 130 * 32, "up_proj codes"),  # w13 rows 128.. are up's; a row is 256 / 8 B
        (names["w13_scales"] + 5 * 4, "gate_proj scales"),
        (names["w2_low2"], "down_proj codes"),
    ):
        tampered = bytearray(image)
        tampered[at] ^= 0x04
        assert finding in gri.verify_expert_image(image=tampered, **kwargs)


def test_a_stopped_build_resumes_from_its_finished_layers(tmp_path, monkeypatch, capsys):
    case = _Case(tmp_path)
    original = bir._build_chunk

    def fail_on_layer_2(job, first, count, log):
        if job.layer == 2 and first > 0:
            raise OSError("stopped")
        original(job, first, count, log)

    monkeypatch.setattr(bir, "_build_chunk", fail_on_layer_2)
    assert case.run("--threads", "1") == bir.EXIT_USAGE
    assert not any(os.path.exists(os.path.join(r, "gptq_int3_row_images", "manifest.json")) for r in case.roots)
    assert all(os.path.exists(bir.sidecar_path(r, 1)) and not os.path.exists(bir.sidecar_path(r, 2)) for r in case.roots)
    monkeypatch.setattr(bir, "_build_chunk", original)
    # A finished layer whose bytes changed since is rebuilt, not kept.
    case.flip(bir.layer_path(case.roots[1], 1), 3 * case.layout.row_stride + 9)
    capsys.readouterr()
    assert case.run() == bir.EXIT_OK
    out = capsys.readouterr().out
    assert "build: 3 layer file(s) to write, 1 kept" in out
    assert f"layer 1 on {case.roots[1]}: 1 row(s) differ from its sidecar" in out
    assert case.run("--verify") == bir.EXIT_OK


def test_a_tampered_payload_or_untrusted_manifest_is_refused(tmp_path, capsys):
    case = _Case(tmp_path)
    assert case.run("--manifest-sha256", "0" * 64) == bir.EXIT_USAGE
    assert "export manifest SHA mismatch" in capsys.readouterr().err
    relative = gri.payload_path(2, 3)
    case.flip(os.path.join(case.export_root, relative), os.path.getsize(os.path.join(case.export_root, relative)) - 1)
    assert case.run() == bir.EXIT_USAGE
    assert "expert payload SHA/size mismatch" in capsys.readouterr().err
    assert not any(os.path.exists(os.path.join(r, "gptq_int3_row_images", "manifest.json")) for r in case.roots)


def test_open_refuses_images_of_another_export_or_dims(tmp_path):
    """(hidden, intermediate) and (intermediate, hidden) give the same plane sizes, so the same layout JSON: the dims
    must come from the export and be recorded with the set, and a set recorded for other dims or another export's
    payloads is refused."""
    case = _Case(tmp_path)
    swapped_root = str(tmp_path / "swapped")
    swapped_sha = write_fake_int3_export(
        swapped_root, layers=LAYERS, experts=EXPERTS, hidden=INTERMEDIATE, intermediate=HIDDEN
    )
    swapped = ExportedExperts(swapped_root, expected_manifest_sha256=swapped_sha)
    assert gri.export_dims(case.export()) == (HIDDEN, INTERMEDIATE)
    assert gri.export_dims(swapped) == (INTERMEDIATE, HIDDEN)
    assert gri.gptq_int3_row_image_layout(hidden_size=HIDDEN, intermediate_size=INTERMEDIATE).to_json() == (
        gri.gptq_int3_row_image_layout(hidden_size=INTERMEDIATE, intermediate_size=HIDDEN).to_json()
    )
    assert case.run() == bir.EXIT_OK
    source = ri.read_manifest(case.roots[0], fmt=gri.GPTQ_INT3_ROW_IMAGES)["source"]
    assert (source["hidden_size"], source["intermediate_size"]) == (HIDDEN, INTERMEDIATE)
    for root in case.roots:
        path = os.path.join(root, "gptq_int3_row_images", "manifest.json")
        m = json.load(open(path))
        m["source"].update(hidden_size=INTERMEDIATE, intermediate_size=HIDDEN)
        json.dump(m, open(path, "w"))
    with pytest.raises(ValueError, match="different source"):
        gri.open_gptq_int3_row_images(case.roots, export=case.export(), layer_ids=[1])
    manifest = os.path.join(case.export_root, "export-manifest.json")
    m = json.load(open(manifest))
    m["files"][gri.payload_path(1, 0)]["sha256"] = "0" * 64
    encoded = json.dumps(m).encode()
    with open(manifest, "wb") as f:
        f.write(encoded)
    other = ExportedExperts(case.export_root, expected_manifest_sha256=hashlib.sha256(encoded).hexdigest())
    with pytest.raises(ValueError, match="different source"):
        gri.open_gptq_int3_row_images(case.roots, export=other, layer_ids=[1])



def test_a_subset_rebuild_keeps_the_other_layers_openable(tmp_path, capsys):
    """Rebuilding one layer after a full build must not orphan the others: its manifest still lists every layer an
    earlier run finished and verified."""
    case = _Case(tmp_path)
    assert case.run() == bir.EXIT_OK
    case.flip(bir.layer_path(case.roots[0], 2), 7)  # so the rebuild has a layer file to write
    capsys.readouterr()
    assert case.run("--layers", "2") == bir.EXIT_OK
    out = capsys.readouterr().out
    assert "build: 1 layer file(s) to write, 1 kept" in out and "carrying 1 layer(s)" in out
    images = gri.open_gptq_int3_row_images(case.roots, export=case.export(), layer_ids=LAYERS)
    assert sorted(images.paths) == LAYERS
    assert case.run("--verify") == bir.EXIT_OK


def test_a_refused_run_leaves_the_existing_set_readable(tmp_path, monkeypatch, capsys):
    """A run refused before it writes (here: too little free space) must leave a valid set's manifest in place."""
    case = _Case(tmp_path)
    assert case.run() == bir.EXIT_OK
    case.flip(bir.layer_path(case.roots[1], 2), 7)  # so the rerun has a layer file to write and checks its space
    monkeypatch.setattr(bir, "SPACE_MARGIN", 1 << 62)
    capsys.readouterr()
    assert case.run() == bir.EXIT_USAGE
    assert "free; the build writes" in capsys.readouterr().err
    assert all(os.path.exists(os.path.join(r, "gptq_int3_row_images", "manifest.json")) for r in case.roots)
    gri.open_gptq_int3_row_images(case.roots, export=case.export(), layer_ids=LAYERS)


def test_a_payload_corrupted_after_the_build_fails_verify_as_a_mismatch(tmp_path, capsys):
    """A payload that no longer passes the export's SHA check is a verification failure (exit 2), not a usage error."""
    case = _Case(tmp_path)
    assert case.run() == bir.EXIT_OK
    relative = gri.payload_path(2, 3)
    case.flip(os.path.join(case.export_root, relative), os.path.getsize(os.path.join(case.export_root, relative)) - 1)
    capsys.readouterr()
    assert case.run("--verify") == bir.EXIT_MISMATCH
    out = capsys.readouterr().out
    assert "layer 2 expert 3: export check failed: expert payload SHA/size mismatch" in out


# ---- RowImageRowSource and the RAM-miss table builder over INT3 images ----

_needs_uring = pytest.mark.skipif(
    not os.path.exists("/usr/include/liburing.h"), reason="RowImageRowSource reads through io_uring (liburing headers)"
)
_SHAPES = gri.gptq_int3_plane_shapes(hidden_size=HIDDEN, intermediate_size=INTERMEDIATE)


def _built(tmp_path):
    case = _Case(tmp_path)
    assert case.run() == bir.EXIT_OK
    return case, case.export()


def _page_aligned_rows(name, rows):
    """``rows`` destination rows of ``name`` starting on a page, so the source may read them with O_DIRECT."""
    shape, dtype = _SHAPES[name]
    nbytes = rows * shape[0] * shape[1] * dtype.itemsize
    storage = torch.empty(nbytes + ri.PAGE, dtype=torch.uint8)
    start = (-storage.data_ptr()) % ri.PAGE
    return storage[start : start + nbytes].view(dtype).view(rows, *shape)


def _same_bytes(a, b):
    # reshape, not contiguous: a [N, 1] scale plane counts as contiguous with a last-dim stride of N.
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


@_needs_uring
def test_the_row_image_source_reads_each_experts_planes_from_every_root(tmp_path):
    """Each (expert, name) is one extent at ``expert * row_stride + name_offset``: the source must land exactly the
    export's planes in the slots asked for, from either root alone and from both, into page-aligned rows (O_DIRECT for
    the page-sized names, buffered for the 512 B-aligned rest)."""
    case, export = _built(tmp_path)
    experts, slots = [4, 0, 3, 1], [2, 0, 3, 1]
    for roots in ([case.roots[0]], [case.roots[1]], case.roots):
        images = gri.open_gptq_int3_row_images(roots, export=export, layer_ids=LAYERS)
        for layer in LAYERS:
            source = RowImageRowSource(images, layer, direct=True)
            assert source.file_bytes_per_expert == case.layout.image_bytes
            out = {name: _page_aligned_rows(name, len(experts)) for name in SLAB_NAMES}
            stats = source.read(torch.tensor(experts), out, torch.tensor(slots))
            assert (stats.rows, stats.file_bytes) == (len(experts), len(experts) * case.layout.image_bytes)
            for expert, slot in zip(experts, slots):
                planes = export.load(layer, expert)
                assert all(_same_bytes(out[name][slot], planes[name]) for name in SLAB_NAMES), (roots, layer, expert)


@_needs_uring
def test_the_row_image_source_alternates_roots_across_reads(tmp_path):
    """Reads spread over the mirrored drives: consecutive single-row reads come from root 0, root 1, root 0. Root 1's
    copy is zeroed after the set is opened, so the bytes of each read show which root served it."""
    case, export = _built(tmp_path)
    images = gri.open_gptq_int3_row_images(case.roots, export=export, layer_ids=LAYERS)
    layer, expert, name = LAYERS[0], 2, "w13_low2"
    with open(images.paths[layer][1], "r+b") as f:
        f.write(bytes(os.fstat(f.fileno()).st_size))
    source = RowImageRowSource(images, layer, direct=False)
    want = export.load(layer, expert)[name]
    served_by_root_0 = []
    for _ in range(3):
        out = torch.empty((1, *_SHAPES[name][0]), dtype=_SHAPES[name][1])
        source.read(torch.tensor([expert]), {name: out})
        served_by_root_0.append(_same_bytes(out[0], want))
    assert served_by_root_0 == [True, False, True]


@_needs_uring
def test_the_row_image_source_leaves_the_pinned_tier_unregistered(tmp_path):
    """Registering MiMo's 143 GB pinned tier as io_uring fixed buffers took 36 s on an idle box and over 40 min under
    memory pressure, for eager reads no faster than plain O_DIRECT ones: the source must register none of it."""
    case, export = _built(tmp_path)
    images = gri.open_gptq_int3_row_images(case.roots, export=export, layer_ids=LAYERS)
    reader = UringFileReader()
    source = RowImageRowSource(images, LAYERS[0], direct=True, reader=reader)
    tier = [_page_aligned_rows(name, 2) for name in SLAB_NAMES]
    assert source.register_destinations(tier) == 0
    # unregister_buffer counts the reader's registered chunks inside a tensor: none may exist.
    assert [reader.unregister_buffer(tensor) for tensor in tier] == [0] * len(tier)



@_needs_uring
def test_the_row_image_source_refuses_an_unknown_layer_expert_or_name(tmp_path):
    case, export = _built(tmp_path)
    images = gri.open_gptq_int3_row_images(case.roots, export=export, layer_ids=LAYERS)
    with pytest.raises(ValueError, match="not opened for layer 0"):
        RowImageRowSource(images, 0, direct=False)
    source = RowImageRowSource(images, LAYERS[0], direct=False)
    out = {"w2_scales": torch.empty((1, *_SHAPES["w2_scales"][0]), dtype=torch.float16)}
    for bad in (EXPERTS, -1):
        with pytest.raises(ValueError, match="outside"):
            source.read(torch.tensor([bad]), out)
    with pytest.raises(ValueError, match="does not cover"):
        source.read(torch.tensor([0]), {"w13_weight": out["w2_scales"]})
    assert source.covers("w2_scales") and not source.covers("w13_weight")


def test_the_table_builder_lays_out_int3_slabs_from_int3_names_and_layouts(tmp_path):
    """``row_image_ram_miss_tables`` is format-neutral: over INT3 images, each layer's slab columns, row sizes and
    identity segments follow ``SLAB_NAMES`` and INT3's own layout, and names its layouts do not hold are refused."""
    case, export = _built(tmp_path)
    images = gri.open_gptq_int3_row_images(case.roots, export=export, layer_ids=LAYERS)
    slabs = {
        layer: {name: torch.empty((2, *shape), dtype=dtype) for name, (shape, dtype) in _SHAPES.items()}
        for layer in LAYERS
    }
    kwargs = dict(
        image_layouts={layer: case.layout for layer in LAYERS},
        num_experts=EXPERTS,
        slabs_by_layer=slabs,
        images=images,
        roots=case.roots,
        policy=StaticSplitPolicy((1.0, 1.0)),
    )
    tables = row_image_ram_miss_tables(names=SLAB_NAMES, **kwargs)
    image = case.layout
    assert tables.paths == [images.paths[layer][part] for layer in LAYERS for part in range(2)]
    assert tables.file_sizes.tolist() == [EXPERTS * image.row_stride] * 2 * len(LAYERS)
    assert int(tables.extents[:, :, :, 2].sum(-1).unique().item()) == image.image_bytes
    for row, layer in enumerate(LAYERS):
        assert tables.slabs[row].tolist() == [slabs[layer][name].data_ptr() for name in SLAB_NAMES]
        assert tables.row_bytes[row].tolist() == list(image.row_bytes)
        assert tables.segments[row].tolist() == [
            [n, 0, image.name_offsets[n], image.row_bytes[n]] for n in range(len(SLAB_NAMES))
        ]
    with pytest.raises(ValueError, match="do not hold the names"):
        row_image_ram_miss_tables(names=EXL3_STREAMED_NAMES, **kwargs)



# ---- GptqInt3ExpertFormat over the configured row images ----


@contextlib.contextmanager
def _engine_env(case, *, reader="uring_direct", dirs=None, weights="", sha=None):
    """The engine envs a MiMo INT3 launch sets: the image roots as the mirror, the export and its trusted hash."""
    from sglang.srt.environ import envs

    mirror = {"dirs": os.pathsep.join(case.roots) if dirs is None else dirs, "weights": weights}
    with contextlib.ExitStack() as stack:
        for field, value in (
            (envs.SGLANG_EXPERT_STREAM_MIRROR, json.dumps(mirror)),
            (envs.SGLANG_EXPERT_STREAM_EXPERT_DIR, case.export_root),
            (envs.SGLANG_EXPERT_STREAM_EXPERT_MANIFEST_SHA256, case.sha if sha is None else sha),
            (envs.SGLANG_EXPERT_STREAM_FILE_READER, reader),
        ):
            stack.enter_context(field.override(value))
        yield


def _int3_format(layer_id):
    """The format of a layer as ``GptqInt3MoEMethod.create_weights`` leaves it."""
    from sglang.srt.layers.moe.expert_engine.formats.gptq_int3 import GptqInt3ExpertFormat

    layer = torch.nn.Module()
    layer.layer_id = layer_id
    layer.int3_num_experts, layer.int3_hidden, layer.int3_inter = EXPERTS, HIDDEN, INTERMEDIATE
    assert GptqInt3ExpertFormat.layer_dims(layer) == (EXPERTS, HIDDEN)
    return GptqInt3ExpertFormat.for_layer(layer)


def test_the_formats_specs_are_its_image_rows():
    """The native reader lands image bytes ``[name_offset, + row_bytes)`` straight into each slab row, so the specs the
    pinned slabs are allocated from (slab shapes) must be the image layout's rows (plane shapes), name for name."""
    fmt = _int3_format(1)
    layout = gri.gptq_int3_row_image_layout(hidden_size=HIDDEN, intermediate_size=INTERMEDIATE)
    specs = fmt.tensor_specs(None)
    assert tuple(spec.name for spec in specs) == fmt.names == layout.names
    assert [spec.row_bytes for spec in specs] == list(layout.row_bytes)
    assert [(spec.row_shape, spec.dtype) for spec in specs] == list(_SHAPES.values())
    assert fmt.num_experts(None) == EXPERTS and fmt.source(None, "w13_low2") is None


def test_the_formats_engine_tables_read_the_configured_images_export_and_mirror_split(tmp_path):
    """``engine_tables`` takes the roots, the split weights, the export and its hash from the resolved config: its
    tables are the builder's over those images, and a launch missing any of them is refused naming the env."""
    case, export = _built(tmp_path)
    formats = {layer: _int3_format(layer) for layer in LAYERS}
    slabs = {
        layer: {name: torch.empty((2, *shape), dtype=dtype) for name, (shape, dtype) in _SHAPES.items()}
        for layer in LAYERS
    }
    streamers = {
        layer: SimpleNamespace(format=formats[layer], pinned_host_cache=SimpleNamespace(tensors=slabs[layer]))
        for layer in LAYERS
    }
    want = row_image_ram_miss_tables(
        names=SLAB_NAMES,
        image_layouts={layer: case.layout for layer in LAYERS},
        num_experts=EXPERTS,
        slabs_by_layer=slabs,
        images=gri.open_gptq_int3_row_images(case.roots, export=export, layer_ids=LAYERS),
        roots=case.roots,
        policy=StaticSplitPolicy((3.0, 1.0)),
    )
    with _engine_env(case, weights="3:1"):
        got = formats[LAYERS[0]].engine_tables(streamers)
    assert (got.paths, got.source_paths, got.parts, got.row_images) == (
        want.paths, want.source_paths, want.parts, want.row_images
    )
    for name in ("file_sizes", "extents", "starts", "segments", "slabs", "row_bytes"):
        assert torch.equal(getattr(got, name), getattr(want, name)), name
    for env, error, match in (
        (dict(reader="uring"), RuntimeError, "uring_direct"),
        (dict(reader="mmap"), ValueError, "uring_direct"),
        (dict(dirs=""), RuntimeError, "SGLANG_EXPERT_STREAM_MIRROR's dirs"),
        (dict(sha=""), ValueError, "SGLANG_EXPERT_STREAM_EXPERT_MANIFEST_SHA256"),
        (dict(sha="0" * 64), ValueError, "SHA mismatch"),
    ):
        with _engine_env(case, **env), pytest.raises(error, match=match):
            formats[LAYERS[0]].engine_tables(streamers)


@_needs_uring
def test_the_formats_default_row_source_reads_the_export_planes(tmp_path):
    """The eager path's row source is the layer's images on the configured roots: it lands the export's own planes,
    and its file bytes per expert (which put the layer in the pinned tier) are one image."""
    case, export = _built(tmp_path)
    layer = LAYERS[1]
    fmt = _int3_format(layer)
    with _engine_env(case):
        source = fmt.default_row_source(None, fmt.tensor_specs(None), "auto")
        assert fmt.file_source_bytes_per_expert(None, source) == case.layout.image_bytes
        assert fmt.file_source_bytes_per_expert(None, None) is None
        experts = [3, 0]
        out = {name: _page_aligned_rows(name, len(experts)) for name in SLAB_NAMES}
        source.read(torch.tensor(experts), out)
        for slot, expert in enumerate(experts):
            planes = export.load(layer, expert)
            assert all(_same_bytes(out[name][slot], planes[name]) for name in SLAB_NAMES), expert
        with pytest.raises(ValueError, match="no row source kind 'shards'"):
            fmt.default_row_source(None, fmt.tensor_specs(None), "shards")
    with _engine_env(case, dirs=""), pytest.raises(ValueError, match="SGLANG_EXPERT_STREAM_MIRROR's dirs"):
        fmt.default_row_source(None, fmt.tensor_specs(None), "auto")


def test_a_graph_gather_wider_than_the_decode_kernel_is_refused_before_staging():
    """The decode kernel holds GPU_MAX_TOKENS tokens: the hot-cache build's plan_graph_gather (before staging is
    reserved) and the in-graph MoE's builder refuse a wider gather instead of failing at the first replay."""
    from sglang.srt.layers.moe.gptq_int3_fused_moe import gptq_int3_fused_moe_for

    fmt = _int3_format(1)
    streamer = SimpleNamespace(layer=SimpleNamespace(top_k=8), pinned_host_cache=None)
    fmt.plan_graph_gather(streamer, 32, 32)
    with pytest.raises(ValueError, match="5 tokens of top-8, over the decode kernel's 4 tokens"):
        fmt.plan_graph_gather(streamer, 8, 40)
    with pytest.raises(ValueError, match="multiple of top_k"):
        fmt.plan_graph_gather(streamer, 12, 12)
    layer = torch.nn.Module()
    layer.top_k = 8
    with pytest.raises(ValueError, match="over the decode kernel's 4 tokens"):
        gptq_int3_fused_moe_for(layer, SimpleNamespace(hot_cache=None, graph_gather_rows=40))


def _direct_spill_build(monkeypatch, *, capacity, scratch_rows):
    """``gptq_int3_fused_moe_for`` over MiMo's verify (4 tokens of top-8, a lane per route) on a DIRECT hot cache of
    ``capacity`` slots; returns the slot count the in-graph MoE was built with (its slabs would need CUDA)."""
    from sglang.srt.layers.moe import gptq_int3_fused_moe as gfm

    built = []
    monkeypatch.setattr(gfm, "GptqInt3FusedMoE", lambda tensors, slots, **kw: built.append((slots, kw["tokens"])))
    cache = SimpleNamespace(
        capacity=capacity, scratch_rows=scratch_rows, reserves_prefetch_pull_row=False, tensors={}, device="cpu",
        device_residency=SimpleNamespace(insert_direct=True),
    )
    layer = torch.nn.Module()
    layer.top_k, layer.int3_hidden, layer.int3_inter = 8, HIDDEN, INTERMEDIATE
    streamer = SimpleNamespace(hot_cache=cache, graph_gather_rows=32, row_backend=SimpleNamespace(leased=True))
    gfm.gptq_int3_fused_moe_for(layer, streamer)
    return built


def test_direct_builds_the_in_graph_moe_with_fewer_slots_than_top_k(monkeypatch):
    """MiMo fits about 5 hot slots a layer under top-8. Under DIRECT with spill a miss with no victim is a CPU lane
    routed past the last slot, which the kernel skips, so no token needs top_k slots and the build must not refuse."""
    assert _direct_spill_build(monkeypatch, capacity=5, scratch_rows=0) == [(5, 4)]


def test_direct_refuses_scratch_rows_that_would_make_slot_dump_a_real_slot(monkeypatch):
    """Forced CPU routes remap to slot_dump = capacity. A scratch row there would be a slot column the kernel reads,
    computing the CPU's routes a second time from whatever bytes the row holds."""
    with pytest.raises(ValueError, match="without scratch rows, not 32"):
        _direct_spill_build(monkeypatch, capacity=5, scratch_rows=32)


