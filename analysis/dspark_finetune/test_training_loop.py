"""The training step on the synthetic draft: what it changes, what it leaves alone, and how it resumes."""

import pytest
import torch
import training_loop
from dense_cache import expert_file, expected_tensors, open_cache
from expert_provider import CachedExperts
from fake_capture import CaptureSession, build_training_cache, write_capture
from fake_sessions import Verify
from offline_drafter import OfflineDrafter
from training_batches import AnchorList, build_batch
from training_data import read_training_data
from training_loop import NonFiniteStep, TrainingLoop, TrainSettings, learning_rate
from weight_groups import GROUPS, group_names

SETTINGS = TrainSettings(steps=4, lr=1e-3, warmup_steps=2, position_decay=0.8)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return open_cache(build_training_cache(tmp_path_factory.mktemp("training_loop")))


@pytest.fixture(scope="module")
def batches(cache, tmp_path_factory):
    session = CaptureSession("fit-py-0", [Verify(3), Verify(0), Verify(2)])
    capture = write_capture(tmp_path_factory.mktemp("capture"), cache=cache, sessions=[session])
    anchors = AnchorList(read_training_data(capture_dirs=[capture], cache=cache, require="fit").fit)
    return [build_batch(anchors=[anchors[i] for i in rows], device="cpu") for rows in ((0, 1, 2), (3, 4, 5))]


def _loop(cache, *, groups=GROUPS, settings=SETTINGS):
    experts = CachedExperts(cache=cache, device=torch.device("cpu"), budget_bytes=1 << 30)
    drafter = OfflineDrafter(cache=cache, experts=experts, device=torch.device("cpu"))
    return TrainingLoop(drafter=drafter, groups=groups, settings=settings), drafter


def _bits(tensor):
    return tensor.detach().contiguous().view(torch.uint8).clone()


def _experts(cache, drafter):
    model = cache.model
    return {
        (stage, expert): drafter.experts.get(stage=stage, expert=expert)
        for stage in range(model.num_stages)
        for expert in range(model.num_routed_experts)
    }


def test_steps_lower_the_loss_on_a_repeated_batch(cache, batches):
    loop, _ = _loop(cache, settings=TrainSettings(steps=20, lr=1e-3, warmup_steps=0, position_decay=0.8))

    totals = [loop.run_step(batch=batches[0], step=step).total.item() for step in range(6)]

    assert totals[-1] < totals[0]


@pytest.mark.parametrize("groups", [GROUPS, ("main_proj", "shared_experts")])
def test_only_the_chosen_groups_change(cache, batches, groups):
    loop, drafter = _loop(cache, groups=groups)
    chosen = set(group_names(model=cache.model, groups=groups))
    tensors = {**drafter.trainable_tensors(), **drafter.fixed_tensors()}
    before = {name: _bits(value) for name, value in tensors.items()}
    experts_before = {key: [_bits(m) for m in matrices] for key, matrices in _experts(cache, drafter).items()}

    for step in range(2):
        loop.run_step(batch=batches[step], step=step)

    assert set(loop.weights()) == chosen
    assert set(loop.optimizer_state()) <= chosen
    optimized = [id(value) for group in loop._optimizer.param_groups for value in group["params"]]
    assert sorted(optimized) == sorted(id(tensors[name]) for name in chosen)
    assert any(not torch.equal(_bits(tensors[name]), before[name]) for name in chosen)
    for name, value in tensors.items():
        if name in chosen:
            continue
        assert torch.equal(_bits(value), before[name]), name
        assert value.grad is None and not value.requires_grad, name

    routed_files = {expert_file(stage) for stage in range(cache.model.num_stages)}
    routed_names = [name for name, spec in expected_tensors(cache.model).items() if spec.file in routed_files]
    assert routed_names and not set(routed_names) & set(loop.weights())
    for key, matrices in _experts(cache, drafter).items():
        for matrix, bits in zip(matrices, experts_before[key]):
            assert torch.equal(_bits(matrix), bits), key
            assert matrix.grad is None and not matrix.requires_grad, key


def test_a_restored_loop_continues_as_if_it_never_stopped(cache, batches):
    def run(loop, steps):
        for step in steps:
            loop.run_step(batch=batches[step % 2], step=step)

    straight, _ = _loop(cache)
    run(straight, range(4))

    stopped, _ = _loop(cache)
    run(stopped, range(2))
    weights, optimizer_state = stopped.weights(), stopped.optimizer_state()
    # What was saved must not move with the loop it came from.
    run(stopped, range(2, 3))
    resumed, _ = _loop(cache)
    resumed.restore(weights=weights, optimizer_state=optimizer_state)
    run(resumed, range(2, 4))

    for name, value in straight.weights().items():
        assert torch.equal(_bits(resumed.weights()[name]), _bits(value)), name
    expected = straight.optimizer_state()
    found = resumed.optimizer_state()
    assert set(found) == set(expected) and expected
    for name, state in expected.items():
        assert set(state) == {"exp_avg", "exp_avg_sq", "step"}
        for key, value in state.items():
            assert torch.equal(_bits(found[name][key].reshape(-1)), _bits(value.reshape(-1))), (name, key)


def test_restore_refuses_weights_of_other_groups(cache):
    loop, _ = _loop(cache, groups=("main_proj",))
    other, _ = _loop(cache, groups=("shared_experts",))

    with pytest.raises(ValueError, match="stages.0.main_proj"):
        loop.restore(weights=other.weights(), optimizer_state={})


@pytest.mark.parametrize(
    "step, expected",
    [(0, 2e-4), (1, 4e-4), (3, 8e-4), (4, 8e-4), (7, 4e-4), (9, 5.3589838e-5), (10, 0.0)],
)
def test_learning_rate_warms_up_and_decays_to_zero(step, expected):
    settings = TrainSettings(steps=10, lr=8e-4, warmup_steps=4, position_decay=0.8)

    assert learning_rate(step=step, settings=settings) == pytest.approx(expected, abs=1e-12)


def test_learning_rate_without_warm_up_starts_at_the_peak():
    settings = TrainSettings(steps=10, lr=8e-4, warmup_steps=0, position_decay=0.8)

    assert learning_rate(step=0, settings=settings) == pytest.approx(8e-4)


def test_the_gradient_norm_is_clipped(cache, batches, monkeypatch):
    assert training_loop.GRAD_CLIP == 1.0
    # Far below the synthetic draft's gradient, so that the clip has to act.
    monkeypatch.setattr(training_loop, "GRAD_CLIP", 1e-3)
    loop, drafter = _loop(cache)

    loop.run_step(batch=batches[0], step=0)

    grads = [value.grad for value in drafter.trainable_tensors().values() if value.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(grad) for grad in grads]))
    assert norm.item() == pytest.approx(1e-3, rel=1e-2)



@pytest.mark.parametrize("source", ["loss", "gradient"])
def test_a_non_finite_step_changes_no_weight(cache, batches, source):
    loop, drafter = _loop(cache)
    batch = batches[0]
    if source == "loss":
        batch = batch._replace(target_logsumexp=torch.full_like(batch.target_logsumexp, float("nan")))
    else:
        drafter.trainable_tensors()["stages.0.main_proj"].register_hook(lambda grad: grad * float("inf"))
    before = {name: _bits(value) for name, value in loop.weights().items()}

    with pytest.raises(NonFiniteStep, match=source) as error:
        loop.run_step(batch=batch, step=3)

    assert error.value.step == 3
    assert loop.optimizer_state() == {}
    for name, value in loop.weights().items():
        assert torch.equal(_bits(value), before[name]), name
