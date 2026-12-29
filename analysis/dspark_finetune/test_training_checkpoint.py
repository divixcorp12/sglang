import json

import pytest
import torch
from dense_cache import build_cache, open_cache
from fake_draft import fake_decode, write_draft_and_target
from training_checkpoint import (
    CheckpointError,
    check_record,
    latest_checkpoint,
    load_optimizer_state,
    open_checkpoint,
    provenance_record,
    save_checkpoint,
    write_json,
)
from weight_groups import group_names

GROUPS = ("main_proj", "shared_experts")
SCHEDULE = {"lr": 5e-5, "warmup_steps": 2, "steps": 40}


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("training_checkpoint")
    draft_dir, target_dir = write_draft_and_target(root)
    return open_cache(build_cache(draft_dir=draft_dir, target_dir=target_dir, out=root / "cache", decode=fake_decode))


def make_record(cache_sha256="c0", **changes):
    arguments = dict(
        cache_sha256=cache_sha256,
        captures=[
            {"prompts_sha256": "p0", "fit_sha256": "f0", "dev_sha256": "d0"},
            {"prompts_sha256": "p1", "fit_sha256": "f1", "dev_sha256": "d1"},
        ],
        groups=GROUPS,
        settings={"steps": 40, "lr": 5e-5, "seed": 0},
        device_type="cpu",
    )
    arguments.update(changes)
    return provenance_record(**arguments)


def make_state(cache):
    generator = torch.Generator().manual_seed(3)
    names = group_names(model=cache.model, groups=GROUPS)
    weights = {name: torch.randn(cache.tensor(name).shape, generator=generator) for name in names}
    optimizer_state = {
        name: {
            "exp_avg": torch.randn(value.shape, generator=generator),
            "exp_avg_sq": torch.rand(value.shape, generator=generator),
            "step": torch.tensor(7.0),
        }
        for name, value in weights.items()
    }
    return weights, optimizer_state


def save(run_dir, cache, *, step=7, weights=None, record=None):
    default_weights, optimizer_state = make_state(cache)
    return save_checkpoint(
        run_dir=run_dir,
        step=step,
        sampling_position=step * 4,
        weights=default_weights if weights is None else weights,
        optimizer_state=optimizer_state,
        schedule=SCHEDULE,
        record=record or make_record(cache.manifest_sha256),
    )


def assert_same_bits(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected)


def test_weights_and_optimizer_state_round_trip(tmp_path, cache):
    weights, optimizer_state = make_state(cache)

    path = save(tmp_path, cache)
    checkpoint = open_checkpoint(path, cache=cache)
    loaded_state = load_optimizer_state(path)

    assert path == tmp_path / "checkpoints" / "step-00000007"
    assert sorted(entry.name for entry in path.iterdir()) == [
        "checkpoint.json",
        "optimizer.safetensors",
        "weights.safetensors",
    ]
    assert (checkpoint.path, checkpoint.step, checkpoint.sampling_position) == (path, 7, 28)
    assert checkpoint.schedule == SCHEDULE
    assert checkpoint.record == make_record(cache.manifest_sha256)
    assert set(checkpoint.weights) == set(weights)
    for name, value in weights.items():
        assert_same_bits(checkpoint.weights[name], value)
    assert set(loaded_state) == set(optimizer_state)
    for name, moments in optimizer_state.items():
        assert set(loaded_state[name]) == {"exp_avg", "exp_avg_sq", "step"}
        for key, value in moments.items():
            assert_same_bits(loaded_state[name][key], value)


def test_a_record_survives_json_unchanged(tmp_path):
    record = make_record()

    write_json(path=tmp_path / "run.json", value=record)

    assert json.loads((tmp_path / "run.json").read_text()) == record
    assert list(tmp_path.iterdir()) == [tmp_path / "run.json"]
    check_record(recorded=json.loads((tmp_path / "run.json").read_text()), current=record)


def test_the_highest_step_wins_and_a_temporary_directory_is_never_read(tmp_path, cache):
    assert latest_checkpoint(tmp_path) is None

    save(tmp_path, cache, step=9)
    highest = save(tmp_path, cache, step=100)
    save(tmp_path, cache, step=20)
    (tmp_path / "checkpoints" / ".step-00000200.partial").mkdir()
    (tmp_path / "checkpoints" / "step-00000300.partial").mkdir()

    assert latest_checkpoint(tmp_path) == highest


def test_a_leftover_temporary_directory_is_replaced(tmp_path, cache):
    leftover = tmp_path / "checkpoints" / ".step-00000007.partial"
    leftover.mkdir(parents=True)
    (leftover / "junk").write_text("junk")

    path = save(tmp_path, cache)

    assert not leftover.exists()
    assert not (path / "junk").exists()


def test_an_existing_checkpoint_is_not_overwritten(tmp_path, cache):
    save(tmp_path, cache)

    with pytest.raises(CheckpointError, match="step-00000007"):
        save(tmp_path, cache)


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"cache_sha256": "c1"}, ("cache_sha256", "'c0'", "'c1'")),
        ({"groups": ("plain",)}, ("groups", "['main_proj', 'shared_experts']", "['plain']")),
        ({"settings": {"steps": 40, "lr": 1e-4, "seed": 0}}, ("settings.lr", "5e-05", "0.0001")),
        ({"settings": {"steps": 40, "lr": 5e-5}}, ("settings.seed", "0", "absent")),
        ({"device_type": "cuda"}, ("device_type", "'cpu'", "'cuda'")),
        (
            {
                "captures": [
                    {"prompts_sha256": "p0", "fit_sha256": "f0", "dev_sha256": "d0"},
                    {"prompts_sha256": "p1", "fit_sha256": "grown", "dev_sha256": "d1"},
                ]
            },
            ("captures[1].fit_sha256", "'f1'", "'grown'"),
        ),
        ({"captures": []}, ("captures", "'p0'", "[]")),
    ],
)
def test_check_record_names_the_differing_field_and_both_values(changes, expected):
    with pytest.raises(CheckpointError) as error:
        check_record(recorded=make_record(), current=make_record(**changes))

    for part in expected:
        assert part in str(error.value)


def test_check_record_names_only_the_first_difference():
    with pytest.raises(CheckpointError) as error:
        check_record(recorded=make_record(), current=make_record(cache_sha256="c1", device_type="cuda"))

    assert "cache_sha256" in str(error.value)
    assert "device_type" not in str(error.value)


def test_another_format_version_is_refused(tmp_path, cache):
    path = save(tmp_path, cache)
    header = json.loads((path / "checkpoint.json").read_text())
    header["format_version"] += 1
    (path / "checkpoint.json").write_text(json.dumps(header))

    with pytest.raises(CheckpointError, match="format_version"):
        open_checkpoint(path, cache=cache)


def test_a_directory_without_a_header_is_refused(tmp_path, cache):
    with pytest.raises(CheckpointError, match="checkpoint.json"):
        open_checkpoint(tmp_path, cache=cache)


def test_another_cache_is_refused(tmp_path, cache):
    path = save(tmp_path, cache, record=make_record("other"))

    with pytest.raises(CheckpointError, match="cache_sha256"):
        open_checkpoint(path, cache=cache)


def _drop(weights):
    del weights["stages.0.main_proj"]


def _add(weights):
    weights["stages.0.main_norm.weight"] = torch.zeros(1)


def _reshape(weights):
    weights["stages.0.main_proj"] = weights["stages.0.main_proj"].reshape(-1)


@pytest.mark.parametrize(
    "damage, message",
    [
        (_drop, r"missing.*stages\.0\.main_proj"),
        (_add, r"unexpected.*stages\.0\.main_norm\.weight"),
        (_reshape, r"stages\.0\.main_proj has shape"),
    ],
)
def test_tensors_that_are_not_those_of_the_groups_are_refused(tmp_path, cache, damage, message):
    weights, _ = make_state(cache)
    damage(weights)
    path = save(tmp_path, cache, weights=weights)

    with pytest.raises(CheckpointError, match=message):
        open_checkpoint(path, cache=cache)
