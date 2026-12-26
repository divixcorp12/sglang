import torch
from drafter_mhc import (
    HcShape,
    HcWeights,
    combine_streams,
    hc_coefficients,
    lagged_sublayer,
    rebuild_streams,
)

from sglang.kernels.ops.layernorm.mhc import _mhc_post_torch, _mhc_pre_torch

_HIDDEN = 8
_SHAPE = HcShape(mult=4, sinkhorn_iters=3, hc_eps=1e-6, rms_eps=1e-6)


def _weights(seed):
    gen = torch.Generator().manual_seed(seed)
    mult = _SHAPE.mult
    mix = (2 + mult) * mult
    return HcWeights(
        fn=torch.randn(mix, mult * _HIDDEN, generator=gen),
        scale=torch.rand(3, generator=gen) + 0.5,
        base=torch.randn(mix, generator=gen),
        norm=torch.rand(_HIDDEN, generator=gen) + 0.5,
    )


def _streams(seed=7):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(2, 3, _SHAPE.mult, _HIDDEN, generator=gen)


def _chain(*, streams, weights):
    """Three sublayers in a row; returns each one's input and the final state."""
    inputs, pre = [], None
    for index, sublayer_weights in enumerate(weights):

        def sublayer(x, index=index):
            inputs.append(x)
            return torch.tanh(x.roll(index + 1, dims=-1))

        streams, pre = lagged_sublayer(
            streams=streams,
            pre=pre,
            weights=sublayer_weights,
            shape=_SHAPE,
            sublayer=sublayer,
        )
    return inputs, streams, pre


def test_coefficients_and_rebuild_match_serving_torch_reference():
    streams, weights = _streams(), _weights(0)
    pre, post, comb = hc_coefficients(streams=streams, weights=weights, shape=_SHAPE)

    rows = streams.flatten(0, 1)
    ref_post, ref_comb, ref_input = _mhc_pre_torch(
        residual=rows,
        fn=weights.fn,
        hc_scale=weights.scale,
        hc_base=weights.base,
        rms_eps=_SHAPE.rms_eps,
        hc_pre_eps=_SHAPE.hc_eps,
        hc_sinkhorn_eps=_SHAPE.hc_eps,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=_SHAPE.sinkhorn_iters,
    )
    torch.testing.assert_close(post.flatten(0, 1), ref_post.squeeze(-1))
    torch.testing.assert_close(comb.flatten(0, 1), ref_comb)
    torch.testing.assert_close(
        combine_streams(streams=streams, pre=pre).flatten(0, 1), ref_input
    )

    output = torch.randn(2, 3, _HIDDEN, generator=torch.Generator().manual_seed(3))
    rebuilt = rebuild_streams(streams=streams, output=output, post=post, comb=comb)
    ref_rebuilt = _mhc_post_torch(
        x=output.flatten(0, 1),
        residual=rows,
        post_layer_mix=ref_post,
        comb_res_mix=ref_comb,
    )
    torch.testing.assert_close(rebuilt.flatten(0, 1), ref_rebuilt)


def test_pre_weights_act_on_the_next_sublayer_only():
    streams = _streams()
    weights = [_weights(seed) for seed in range(3)]
    inputs, _, _ = _chain(streams=streams, weights=weights)

    base = weights[1].base.clone()
    base[: _SHAPE.mult] += torch.tensor([2.0, -2.0, 1.0, -1.0])
    changed = [weights[0], weights[1]._replace(base=base), weights[2]]
    new_inputs, _, _ = _chain(streams=streams, weights=changed)

    torch.testing.assert_close(new_inputs[1], inputs[1])
    assert not torch.allclose(new_inputs[2], inputs[2])


def test_first_sublayer_reads_stream_zero_only():
    streams = _streams()
    other = streams.clone()
    other[:, :, 1:] = _streams(seed=11)[:, :, 1:]
    weights = [_weights(0)]

    inputs, _, _ = _chain(streams=streams, weights=weights)
    other_inputs, _, _ = _chain(streams=other, weights=weights)

    torch.testing.assert_close(other_inputs[0], inputs[0])
    torch.testing.assert_close(
        inputs[0],
        torch.nn.functional.rms_norm(
            streams[:, :, 0], (_HIDDEN,), weights[0].norm, _SHAPE.rms_eps
        ),
    )


def test_every_hc_weight_gets_a_gradient():
    weights = [
        HcWeights(*(tensor.requires_grad_() for tensor in _weights(seed)))
        for seed in range(3)
    ]
    _, streams, pre = _chain(streams=_streams(), weights=weights)
    target = torch.randn(2, 3, _HIDDEN, generator=torch.Generator().manual_seed(5))
    (combine_streams(streams=streams, pre=pre) * target).sum().backward()

    for sublayer_weights in weights:
        for name, tensor in sublayer_weights._asdict().items():
            assert tensor.grad is not None and tensor.grad.abs().sum() > 0, name
