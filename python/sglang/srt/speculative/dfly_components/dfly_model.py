"""DFly2 draft model for DeepSeek V4.1.

Parameter names follow the released checkpoint without its ``model.`` prefix, except
``hc_{attn,ffn}_*``, which are the ``fn``/``base``/``scale`` of ``hc_attn``/``hc_ffn``.
Computations follow the dtype of the weights and inputs; hyper-connection mixing and
routing are always FP32.
"""

from __future__ import annotations

import functools
from typing import Callable, Protocol, Sequence

import msgspec
import torch
from torch import nn

from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.rotary_embedding.yarn import (
    yarn_find_correction_range,
    yarn_linear_ramp_mask,
)


class DFlyRopeConfig(msgspec.Struct, frozen=True, kw_only=True):
    theta: float
    original_seq_len: int
    factor: float
    beta_fast: float
    beta_slow: float


class DFlyAttentionShape(msgspec.Struct, frozen=True, kw_only=True):
    hidden_size: int
    num_heads: int
    head_dim: int
    rope_dim: int
    q_lora_rank: int
    o_groups: int
    o_lora_rank: int
    rms_eps: float
    rope: DFlyRopeConfig


class DFlyRoutedExperts(Protocol):
    def apply(
        self, x: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """``x`` [tokens, hidden], ``expert_ids``/``weights`` [tokens, top_k] ->
        the weighted sum of the selected experts, [tokens, hidden]."""

    def can_capture(self, x: torch.Tensor, *, num_selected: int) -> bool:
        """Whether ``apply`` of ``x`` can be recorded in a CUDA graph."""
        ...


class DFlySampleFn(Protocol):
    def __call__(self, *, logits: torch.Tensor, slot: int) -> torch.Tensor:
        """``logits`` [batch, vocab] of block slot ``slot`` (1..block_size-1) ->
        the draft tokens [batch]."""


def _linear(in_features: int, out_features: int) -> nn.Linear:
    return nn.Linear(in_features, out_features, bias=False)


def _fp32_parameter(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=False)


class DFlyFusion(nn.Module):
    def __init__(self, *, hidden_size: int, rms_eps: float):
        super().__init__()
        self.enorm = nn.RMSNorm(hidden_size, eps=rms_eps)
        self.hnorm = nn.RMSNorm(hidden_size, eps=rms_eps)
        self.gate = nn.Parameter(torch.empty(hidden_size), requires_grad=False)
        self.eh_proj = _linear(2 * hidden_size, hidden_size)

    def fuse(self, *, embed: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        """[batch, hidden] each -> slot 0's block input, [batch, hidden]."""
        joined = torch.cat((self.enorm(embed), self.hnorm(target_hidden)), dim=-1)
        return embed + self.gate.to(embed.dtype) * self.eh_proj(joined)


class DFlyHyperConnection(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        hc_eps: float,
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.sinkhorn_iters = sinkhorn_iters
        self.rms_eps = rms_eps
        self.hc_eps = hc_eps
        num_mixes = hc_mult * (2 + hc_mult)
        self.fn = _fp32_parameter(num_mixes, hc_mult * hidden_size)
        self.base = _fp32_parameter(num_mixes)
        self.scale = _fp32_parameter(3)

    def coefficients(
        self, streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``streams`` [..., hc_mult, hidden] -> FP32 ``pre`` [..., hc_mult],
        ``post`` [..., hc_mult] and ``comb`` [..., hc_mult (to), hc_mult (from)]."""
        flat = streams.flatten(-2).float()
        rms_scale = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.rms_eps)
        mixes = nn.functional.linear(flat, self.fn.float()) * rms_scale
        n = self.hc_mult
        pre_mixes, post_mixes, comb_mixes = mixes.split((n, n, n * n), dim=-1)
        pre_base, post_base, comb_base = self.base.float().split((n, n, n * n))
        pre_scale, post_scale, comb_scale = self.scale.float().unbind()
        pre = torch.sigmoid(pre_base + pre_mixes * pre_scale) + self.hc_eps
        post = 2 * torch.sigmoid(post_base + post_mixes * post_scale)
        comb_logits = comb_base + comb_mixes * comb_scale
        return pre, post, self._sinkhorn(comb_logits.unflatten(-1, (n, n)))

    def _sinkhorn(self, logits: torch.Tensor) -> torch.Tensor:
        comb = torch.softmax(logits, dim=-1) + self.hc_eps
        comb = comb / (comb.sum(-2, keepdim=True) + self.hc_eps)
        for _ in range(self.sinkhorn_iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(-2, keepdim=True) + self.hc_eps)
        return comb

    def collapse(self, *, streams: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        """-> [..., hidden] in the dtype of ``streams``, summed in FP32."""
        weighted = streams.float() * pre.float().unsqueeze(-1)
        return weighted.sum(-2).to(streams.dtype)

    def expand(
        self,
        *,
        out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        """``out`` [..., hidden], ``residual`` [..., hc_mult, hidden] -> new streams
        in the dtype of ``residual``, mixed in FP32."""
        added = post.float().unsqueeze(-1) * out.float().unsqueeze(-2)
        mixed = added + comb.float() @ residual.float()
        return mixed.to(residual.dtype)


def _rotate(
    *,
    shape: DFlyAttentionShape,
    x: torch.Tensor,
    positions: torch.Tensor,
    inverse: bool,
) -> torch.Tensor:
    rope_dim = shape.rope_dim
    head, tail = x[..., :-rope_dim], x[..., -rope_dim:].float()
    positions = positions.reshape(positions.shape + (1,) * (x.dim() - positions.dim()))
    angle = positions.float() * DFlyAttention._frequencies(
        shape.rope, rope_dim, x.device
    )
    cos, sin = angle.cos(), angle.sin()
    if inverse:
        sin = -sin
    real, imag = tail[..., 0::2], tail[..., 1::2]
    turned = torch.stack(
        (real * cos - imag * sin, real * sin + imag * cos), dim=-1
    ).flatten(-2)
    return torch.cat((head, turned.to(x.dtype)), dim=-1)


def _sunk_softmax(scores: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """``sink`` [num_heads] matches the second-to-last dim of ``scores``."""
    # The sink's value is zero, so it only enlarges the softmax denominator.
    column = sink.float()[:, None].expand(*scores.shape[:-1], 1)
    return torch.softmax(torch.cat((scores, column), dim=-1), dim=-1)[..., :-1]


def _context_read(
    *,
    query: torch.Tensor,
    keys: torch.Tensor,
    mask: torch.Tensor,
    sink: torch.Tensor,
) -> torch.Tensor:
    """``query`` [batch, slots, num_heads, head_dim]; see ``DFlyAttention.attend``."""
    values = keys.float()
    scores = torch.einsum("bshd,bkd->bshk", query.float(), values)
    scores = scores * query.shape[-1] ** -0.5
    scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
    probs = _sunk_softmax(scores, sink)
    return torch.einsum("bshk,bkd->bshd", probs, values).to(query.dtype)


def _project_grouped(
    *, o: torch.Tensor, wo_a: nn.Linear, wo_b: nn.Linear, groups: int
) -> torch.Tensor:
    """[batch, slots, num_heads, head_dim] -> [batch, slots, hidden]."""
    grouped = o.flatten(-2).unflatten(-1, (groups, -1))
    weight = wo_a.weight.unflatten(0, (groups, -1))
    latent = torch.einsum("bsgd,grd->bsgr", grouped, weight)
    return wo_b(latent.flatten(-2))


class DFlyAttention(nn.Module):
    def __init__(self, *, shape: DFlyAttentionShape):
        super().__init__()
        self.shape = shape
        query_dim = shape.num_heads * shape.head_dim
        self.wq_a = _linear(shape.hidden_size, shape.q_lora_rank)
        self.q_norm = nn.RMSNorm(shape.q_lora_rank, eps=shape.rms_eps)
        self.wq_b = _linear(shape.q_lora_rank, query_dim)
        self.wkv = _linear(shape.hidden_size, shape.head_dim)
        self.kv_norm = nn.RMSNorm(shape.head_dim, eps=shape.rms_eps)
        self.wo_a = _linear(
            query_dim // shape.o_groups, shape.o_groups * shape.o_lora_rank
        )
        self.wo_b = _linear(shape.o_groups * shape.o_lora_rank, shape.hidden_size)
        self.attn_sink = _fp32_parameter(shape.num_heads)

    @staticmethod
    @functools.cache
    def _frequencies(
        rope: DFlyRopeConfig, rope_dim: int, device: torch.device
    ) -> torch.Tensor:
        low, high = yarn_find_correction_range(
            rope.beta_fast,  # pyright: ignore[reportArgumentType]
            rope.beta_slow,  # pyright: ignore[reportArgumentType]
            rope_dim,
            rope.theta,
            rope.original_seq_len,
        )
        ramp = yarn_linear_ramp_mask(low, high, rope_dim // 2, torch.float32, device)
        exponent = torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device)
        freqs = rope.theta ** (-exponent / rope_dim)
        return freqs * (1 - ramp) + freqs / rope.factor * ramp

    def rotate(
        self, *, x: torch.Tensor, positions: torch.Tensor, inverse: bool = False
    ) -> torch.Tensor:
        """RoPE on the last ``rope_dim`` channels of ``x``; ``positions``
        [batch, slots] matches the leading dims of ``x``, the rest broadcast."""
        return _rotate(shape=self.shape, x=x, positions=positions, inverse=inverse)

    def query(self, *, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """[batch, slots, hidden] -> rotated [batch, slots, num_heads, head_dim]."""
        query = self.wq_b(self.q_norm(self.wq_a(x)))
        query = query.unflatten(-1, (self.shape.num_heads, self.shape.head_dim))
        return self.rotate(x=query, positions=positions)

    def block_keys(self, *, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """[batch, slots, hidden] -> rotated [batch, slots, head_dim]."""
        return self.rotate(x=self.kv_norm(self.wkv(x)), positions=positions)

    def attend(
        self, *, query: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """``keys`` [batch, keys, head_dim] are key and value for every head;
        ``mask`` [batch, keys] is True where valid -> [batch, slots, num_heads, head_dim]."""
        return _context_read(query=query, keys=keys, mask=mask, sink=self.attn_sink)

    def project_output(self, o: torch.Tensor) -> torch.Tensor:
        """[batch, slots, num_heads, head_dim] -> [batch, slots, hidden]."""
        return _project_grouped(
            o=o, wo_a=self.wo_a, wo_b=self.wo_b, groups=self.shape.o_groups
        )

    def forward(
        self,
        *,
        x: torch.Tensor,
        positions: torch.Tensor,
        context_keys: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Every slot attends all context keys and all block keys. ``context_keys``
        [batch, keys, head_dim] are already rotated."""
        block_keys = self.block_keys(x=x, positions=positions)
        keys = torch.cat((context_keys.to(block_keys.dtype), block_keys), dim=1)
        mask = torch.cat(
            (context_mask, context_mask.new_ones(block_keys.shape[:2])), dim=1
        )
        query = self.query(x=x, positions=positions)
        o = self.attend(query=query, keys=keys, mask=mask)
        return self.project_output(
            self.rotate(x=o, positions=positions, inverse=True)
        )


class DFlyMoE(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        routed_scaling_factor: float,
        swiglu_limit: float,
        routed_experts: DFlyRoutedExperts,
    ):
        super().__init__()
        self.top_k = top_k
        self.routed_scaling_factor = routed_scaling_factor
        self.swiglu_limit = swiglu_limit
        self.routed_experts = routed_experts
        # gate.bias is a selection bias: it ranks experts and never enters the weights.
        self.gate = nn.Linear(hidden_size, num_experts, bias=True)
        self.shared_experts = nn.ModuleDict(
            {
                "w1": _linear(hidden_size, intermediate_size),
                "w3": _linear(hidden_size, intermediate_size),
                "w2": _linear(intermediate_size, hidden_size),
            }
        )

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` [tokens, hidden] -> ``expert_ids`` and FP32 ``weights``
        [tokens, top_k]."""
        logits = nn.functional.linear(x.float(), self.gate.weight.float())
        scores = nn.functional.softplus(logits).sqrt()
        biased = scores + self.gate.bias.float()
        expert_ids = torch.topk(biased, self.top_k, dim=-1).indices
        selected = scores.gather(-1, expert_ids)
        normalized = selected / selected.sum(-1, keepdim=True)
        return expert_ids, normalized * self.routed_scaling_factor

    def shared(self, x: torch.Tensor) -> torch.Tensor:
        up = self.shared_experts["w1"](x).float().clamp(max=self.swiglu_limit)
        gate = self.shared_experts["w3"](x).float()
        gate = gate.clamp(-self.swiglu_limit, self.swiglu_limit)
        activated = nn.functional.silu(up) * gate
        return self.shared_experts["w2"](activated.to(x.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[..., hidden] -> shared plus routed experts, same shape."""
        flat = x.reshape(-1, x.shape[-1])
        expert_ids, weights = self.route(flat)
        routed = self.routed_experts.apply(flat, expert_ids, weights)
        return (self.shared(flat) + routed).reshape(x.shape)

    def can_capture(self, *, num_tokens: int) -> bool:
        probe = self.shared_experts["w1"].weight.new_empty(
            num_tokens, self.gate.in_features
        )
        return self.routed_experts.can_capture(probe, num_selected=self.top_k)


class DFlyLayer(nn.Module):
    def __init__(
        self,
        *,
        shape: DFlyAttentionShape,
        hc_mult: int,
        sinkhorn_iters: int,
        hc_eps: float,
        moe: DFlyMoE,
    ):
        super().__init__()
        self.attn = DFlyAttention(shape=shape)
        self.attn_norm = nn.RMSNorm(shape.hidden_size, eps=shape.rms_eps)
        self.ffn_norm = nn.RMSNorm(shape.hidden_size, eps=shape.rms_eps)
        self.hc_attn, self.hc_ffn = (
            DFlyHyperConnection(
                hidden_size=shape.hidden_size,
                hc_mult=hc_mult,
                sinkhorn_iters=sinkhorn_iters,
                rms_eps=shape.rms_eps,
                hc_eps=hc_eps,
            )
            for _ in range(2)
        )
        self.ffn = moe

    def forward(
        self,
        *,
        streams: torch.Tensor,
        pre_mix: torch.Tensor,
        positions: torch.Tensor,
        context_keys: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One delayed-collapse layer: ``streams`` [batch, slots, hc_mult, hidden] and
        the carried ``pre_mix`` [batch, slots, hc_mult] -> both for the next layer."""
        attn_pre, post, comb = self.hc_attn.coefficients(streams)
        x = self.attn_norm(self.hc_attn.collapse(streams=streams, pre=pre_mix))
        out = self.attn(
            x=x,
            positions=positions,
            context_keys=context_keys,
            context_mask=context_mask,
        )
        streams = self.hc_attn.expand(out=out, residual=streams, post=post, comb=comb)
        ffn_pre, post, comb = self.hc_ffn.coefficients(streams)
        x = self.ffn_norm(self.hc_ffn.collapse(streams=streams, pre=attn_pre))
        out = self.ffn(x)
        streams = self.hc_ffn.expand(out=out, residual=streams, post=post, comb=comb)
        return streams, ffn_pre


class DFlyAttentiveCorrection(nn.Module):
    def __init__(self, *, shape: DFlyAttentionShape, max_block_slots: int):
        super().__init__()
        self.shape = shape
        query_dim = shape.num_heads * shape.head_dim
        self.q_in = _linear(2 * shape.hidden_size, shape.q_lora_rank)
        self.q_norm = nn.RMSNorm(shape.q_lora_rank, eps=shape.rms_eps)
        self.wq_b = _linear(shape.q_lora_rank, query_dim)
        self.kv_in = _linear(2 * shape.hidden_size, shape.head_dim)
        self.kv_norm = nn.RMSNorm(shape.head_dim, eps=shape.rms_eps)
        self.wo_a = _linear(
            query_dim // shape.o_groups, shape.o_groups * shape.o_lora_rank
        )
        self.wo_b = _linear(shape.o_groups * shape.o_lora_rank, shape.hidden_size)
        self.attn_sink = _fp32_parameter(shape.num_heads)
        self.block_sink = _fp32_parameter(shape.num_heads)
        self.block_rel_bias = _fp32_parameter(shape.num_heads, max_block_slots)
        self.block_gate_bias = _fp32_parameter(shape.num_heads, max_block_slots)
        self.block_gate = _linear(2 * shape.hidden_size, shape.num_heads)

    def query(self, *, inputs: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """[batch, 2 * hidden] at ``positions`` [batch] -> rotated
        [batch, num_heads, head_dim]."""
        query = self.wq_b(self.q_norm(self.q_in(inputs)))
        query = query.unflatten(-1, (self.shape.num_heads, self.shape.head_dim))
        return _rotate(shape=self.shape, x=query, positions=positions, inverse=False)

    def block_key(
        self, *, inputs: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """[batch, 2 * hidden] -> rotated [batch, head_dim]."""
        key = self.kv_norm(self.kv_in(inputs))
        return _rotate(shape=self.shape, x=key, positions=positions, inverse=False)

    def context_read(
        self,
        *,
        query: torch.Tensor,
        context_keys: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        """-> [batch, num_heads, head_dim], still rotated."""
        return _context_read(
            query=query.unsqueeze(1),
            keys=context_keys,
            mask=context_mask,
            sink=self.attn_sink,
        ).squeeze(1)

    def block_read(
        self, *, query: torch.Tensor, prefix_keys: torch.Tensor, inputs: torch.Tensor
    ) -> torch.Tensor:
        """Gated read of ``prefix_keys`` [batch, s + 1, head_dim], the keys of slots
        0..s where s is the slot being corrected -> [batch, num_heads, head_dim]."""
        keys = prefix_keys.float()
        slot = keys.shape[1] - 1
        scores = torch.einsum("bhd,btd->bht", query.float(), keys)
        distance = slot - torch.arange(slot + 1, device=keys.device)
        scores = scores * self.shape.head_dim**-0.5
        scores = scores + self.block_rel_bias.float()[:, distance]
        probs = _sunk_softmax(scores, self.block_sink)
        read = torch.einsum("bht,btd->bhd", probs, keys)
        gate = torch.tanh(
            self.block_gate(inputs).float() + self.block_gate_bias.float()[:, slot]
        )
        return (read * gate.unsqueeze(-1)).to(query.dtype)

    def forward(
        self,
        *,
        inputs: torch.Tensor,
        positions: torch.Tensor,
        prefix_keys: torch.Tensor,
        context_keys: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attentive delta [batch, hidden] of slot ``prefix_keys.shape[1] - 1``."""
        query = self.query(inputs=inputs, positions=positions)
        o = self.context_read(
            query=query, context_keys=context_keys, context_mask=context_mask
        ) + self.block_read(query=query, prefix_keys=prefix_keys, inputs=inputs)
        o = _rotate(shape=self.shape, x=o, positions=positions, inverse=True)
        return _project_grouped(
            o=o.unsqueeze(1),
            wo_a=self.wo_a,
            wo_b=self.wo_b,
            groups=self.shape.o_groups,
        ).squeeze(1)


class DFlyHiddenCorrection(nn.Module):
    def __init__(
        self,
        *,
        shape: DFlyAttentionShape,
        intermediate_size: int,
        max_block_slots: int,
    ):
        super().__init__()
        self.hidden_norm = nn.RMSNorm(shape.hidden_size, eps=shape.rms_eps)
        self.embed_norm = nn.RMSNorm(shape.hidden_size, eps=shape.rms_eps)
        self.gate_proj = _linear(2 * shape.hidden_size, intermediate_size)
        self.up_proj = _linear(2 * shape.hidden_size, intermediate_size)
        self.down_proj = _linear(intermediate_size, shape.hidden_size)
        self.attention = DFlyAttentiveCorrection(
            shape=shape, max_block_slots=max_block_slots
        )

    def correction_inputs(
        self, *, hidden: torch.Tensor, previous_embedding: torch.Tensor
    ) -> torch.Tensor:
        """[batch, hidden] each -> [batch, 2 * hidden]."""
        return torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(previous_embedding)), dim=-1
        )

    def mlp(self, inputs: torch.Tensor) -> torch.Tensor:
        gate = nn.functional.silu(self.gate_proj(inputs))
        return self.down_proj(gate * self.up_proj(inputs))

    def forward(
        self,
        *,
        hidden: torch.Tensor,
        previous_embedding: torch.Tensor,
        positions: torch.Tensor,
        prefix_keys: torch.Tensor,
        context_keys: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Correct one slot. ``prefix_keys`` [batch, s, head_dim] are the earlier
        slots' keys -> (corrected [batch, hidden], prefix keys [batch, s + 1, head_dim])."""
        inputs = self.correction_inputs(
            hidden=hidden, previous_embedding=previous_embedding
        )
        key = self.attention.block_key(inputs=inputs, positions=positions)
        prefix_keys = torch.cat((prefix_keys, key.unsqueeze(1)), dim=1)
        delta = self.mlp(inputs) + self.attention(
            inputs=inputs,
            positions=positions,
            prefix_keys=prefix_keys,
            context_keys=context_keys,
            context_mask=context_mask,
        )
        return hidden + delta, prefix_keys


class DFlyDraftModel(nn.Module):
    def __init__(
        self,
        *,
        shape: DFlyAttentionShape,
        hc_mult: int,
        sinkhorn_iters: int,
        hc_eps: float,
        num_experts: int,
        expert_top_k: int,
        expert_intermediate_size: int,
        routed_scaling_factor: float,
        swiglu_limit: float,
        correction_intermediate_size: int,
        max_block_slots: int,
        block_size: int,
        mask_token_id: int,
        routed_experts: Sequence[DFlyRoutedExperts],
    ):
        super().__init__()
        self.hc_mult = hc_mult
        self.block_size = block_size
        self.mask_token_id = mask_token_id
        # A tuple keeps the target's modules out of this module's parameters and state.
        self._shared_modules: tuple[nn.Module, nn.Module] | None = None
        self.mtp_fusion = DFlyFusion(
            hidden_size=shape.hidden_size, rms_eps=shape.rms_eps
        )
        self.layers = nn.ModuleList(
            DFlyLayer(
                shape=shape,
                hc_mult=hc_mult,
                sinkhorn_iters=sinkhorn_iters,
                hc_eps=hc_eps,
                moe=DFlyMoE(
                    hidden_size=shape.hidden_size,
                    num_experts=num_experts,
                    top_k=expert_top_k,
                    intermediate_size=expert_intermediate_size,
                    routed_scaling_factor=routed_scaling_factor,
                    swiglu_limit=swiglu_limit,
                    routed_experts=experts,
                ),
            )
            for experts in routed_experts
        )
        self.final_norm = nn.RMSNorm(shape.hidden_size, eps=shape.rms_eps)
        self.hidden_correction = DFlyHiddenCorrection(
            shape=shape,
            intermediate_size=correction_intermediate_size,
            max_block_slots=max_block_slots,
        )

    def attach_shared_modules(
        self, embed_tokens: nn.Module, lm_head: nn.Module
    ) -> None:
        """Hold the target's embedding and LM head by reference."""
        from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
            check_dspark_shared_lm_head_usable,
        )

        check_dspark_shared_lm_head_usable(lm_head)
        if embed_tokens is None:
            raise RuntimeError("DFLY requires the target model's `embed_tokens`.")
        self._shared_modules = (embed_tokens, lm_head)

    def backbone(
        self,
        block_embeds: torch.Tensor,
        positions: torch.Tensor,
        context_keys: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``block_embeds`` [batch, block_size, hidden], ``positions``
        [batch, block_size], ``context_keys`` [batch, num_layers, keys, head_dim] and
        ``context_mask`` [batch, num_layers, keys] -> [batch, block_size, hidden]."""
        streams = block_embeds.unsqueeze(-2).repeat_interleave(self.hc_mult, dim=-2)
        pre_mix = streams.new_zeros(streams.shape[:-1], dtype=torch.float32)
        pre_mix[..., 0] = 1.0
        for index, layer in enumerate(self.layers):
            keys, mask = context_keys[:, index], context_mask[:, index]
            streams, pre_mix = layer(
                streams=streams,
                pre_mix=pre_mix,
                positions=positions,
                context_keys=keys,
                context_mask=mask,
            )
        collapse = self.layers[-1].hc_ffn.collapse
        return self.final_norm(collapse(streams=streams, pre=pre_mix))

    def draft_block(
        self,
        bonus_tokens: torch.Tensor,
        target_hidden: torch.Tensor,
        anchors: torch.Tensor,
        context_keys: torch.Tensor,
        context_mask: torch.Tensor,
        sample_fn: Callable[..., torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``sample_fn`` is a ``DFlySampleFn``. ``bonus_tokens`` and ``anchors`` [batch],
        ``target_hidden`` [batch, hidden] -> ``draft_tokens`` [batch, block_size - 1]
        and ``corrected_logits`` [batch, block_size - 1, vocab]."""
        previous = self.embed_tokens(bonus_tokens)
        block = self._block_input(previous=previous, target_hidden=target_hidden)
        offsets = torch.arange(self.block_size, device=anchors.device)
        positions = anchors[:, None] + offsets
        hidden = self.backbone(block, positions, context_keys, context_mask)
        return self._draft_slots(
            hidden=hidden,
            previous=previous,
            positions=positions,
            context_keys=context_keys[:, -1],
            context_mask=context_mask[:, -1],
            sample_fn=sample_fn,
        )

    def can_capture(self, *, bs: int) -> bool:
        """Whether ``draft_block`` of ``bs`` requests can be recorded in a CUDA graph."""
        return all(
            layer.ffn.can_capture(num_tokens=bs * self.block_size)
            for layer in self.layers
        )

    @property
    def embed_tokens(self) -> nn.Module:
        return self._shared()[0]

    @property
    def lm_head(self) -> nn.Module:
        return self._shared()[1]

    def _shared(self) -> tuple[nn.Module, nn.Module]:
        if self._shared_modules is None:
            raise RuntimeError("call attach_shared_modules before drafting")
        return self._shared_modules

    def _block_input(
        self, *, previous: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Slot 0 is the fused bonus token, the other slots embed the mask token."""
        fused = self.mtp_fusion.fuse(
            embed=previous, target_hidden=target_hidden.to(previous.dtype)
        )
        mask_tokens = torch.full(
            (previous.shape[0], self.block_size - 1),
            self.mask_token_id,
            device=previous.device,
        )
        masks = self.embed_tokens(mask_tokens)
        return torch.cat((fused.unsqueeze(1), masks), dim=1)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        lm_head = self.lm_head
        quant_method = getattr(lm_head, "quant_method", None)
        if should_apply_lm_head_quant_method(lm_head, quant_method):
            return quant_method.apply(lm_head, hidden, None)  # pyright: ignore
        weight = lm_head.weight
        return torch.matmul(hidden.to(weight.dtype), weight.T)

    def _draft_slots(
        self,
        *,
        hidden: torch.Tensor,
        previous: torch.Tensor,
        positions: torch.Tensor,
        context_keys: torch.Tensor,
        context_mask: torch.Tensor,
        sample_fn: Callable[..., torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Correct and sample slot by slot; ``context_keys`` are the last layer's."""
        head_dim = self.hidden_correction.attention.shape.head_dim
        prefix_keys = hidden.new_zeros(hidden.shape[0], 0, head_dim)
        tokens, logits = [], []
        for slot in range(self.block_size):
            corrected, prefix_keys = self.hidden_correction(
                hidden=hidden[:, slot],
                previous_embedding=previous,
                positions=positions[:, slot],
                prefix_keys=prefix_keys,
                context_keys=context_keys,
                context_mask=context_mask,
            )
            # Slot 0 holds the bonus token: it only contributes its block key.
            if slot == 0:
                continue
            slot_logits = self._project_logits(corrected)
            token = sample_fn(logits=slot_logits, slot=slot)
            previous = self.embed_tokens(token)
            tokens.append(token)
            logits.append(slot_logits)
        return torch.stack(tokens, dim=1), torch.stack(logits, dim=1)

