"""The DSPARK drafter as one torch module, built from a dense cache.

Its tensors are fp32 under their cache names and keep the cache's layouts (DenseCache.layout).
"""

from functools import partial
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
from dense_cache import SHARED_FILE, DenseCache, expected_tensors, expert_file
from drafter_attention import AttentionShape, AttentionWeights, draft_attention
from drafter_mhc import HcShape, HcWeights, combine_streams, lagged_sublayer
from drafter_moe import MoeShape, MoeWeights, draft_moe
from torch import nn

from sglang.kernels.ops.attention.deepseek_v4_rope import precompute_freqs_cis
from sglang.srt.models.deepseek_v4_dspark import fit_fp16_rows


class DrafterOutput(NamedTuple):
    step_logits: torch.Tensor
    confidence: torch.Tensor
    # The confidence head's output before the STS temperatures and the sigmoid.
    raw_confidence: torch.Tensor


class OfflineDrafter(nn.Module):
    def __init__(self, *, cache: DenseCache, experts, device: torch.device, fp8_key_store: bool = False):
        super().__init__()
        self.model = cache.model
        # The routed experts' provider: read-only, never a parameter or a buffer.
        self.experts = experts
        self._trainable_names = []
        self._fixed_names = []
        # Matrices cached as [out, in], which the forward transposes.
        self._stored_names = set()

        routed_files = {expert_file(stage) for stage in range(cache.model.num_stages)}
        for name, spec in expected_tensors(cache.model).items():
            if spec.file in routed_files:
                continue
            # A copy even from fp32: the cache tensor is a view of its file.
            value = cache.tensor(name).to(device=device, dtype=torch.float32, copy=True)
            owner, leaf = self._owner(name)
            if cache.layout(name) == "stored":
                self._stored_names.add(name)
            # The router's correction bias only picks experts, so no gradient exists for it.
            if spec.file == SHARED_FILE or name.endswith(".e_score_correction_bias"):
                owner.register_buffer(name=leaf, tensor=value)
                self._fixed_names.append(name)
            else:
                owner.register_parameter(name=leaf, param=nn.Parameter(value))
                self._trainable_names.append(name)

        model = cache.model
        self._attention_shape = AttentionShape(
            num_heads=model.num_heads,
            head_dim=model.head_dim,
            rope_head_dim=model.rope_dim,
            eps=model.rms_norm_eps,
            q_head_norm=model.q_head_norm,
            fp8_key_store=fp8_key_store,
        )
        self._hc_shape = HcShape(
            mult=model.hc_mult,
            sinkhorn_iters=model.hc_sinkhorn_iters,
            hc_eps=model.hc_eps,
            rms_eps=model.rms_norm_eps,
        )
        self._moe_shape = MoeShape(
            top_k=model.num_experts_per_tok,
            renormalize=model.norm_topk_prob,
            routed_scale=model.routed_scaling_factor,
            swiglu_limit=model.swiglu_limit,
        )
        # The unscaled table DSparkAttention builds: original_seq_len 0, whatever the config scales.
        scaling = model.rope_scaling or {}
        freqs_cis = precompute_freqs_cis(
            dim=model.rope_dim,
            seqlen=model.max_position_embeddings,
            original_seq_len=0,
            base=model.rope_theta,
            factor=scaling.get("factor", 1.0),
            beta_fast=scaling.get("beta_fast", 32),
            beta_slow=scaling.get("beta_slow", 1),
        )
        self.register_buffer(name="_freqs_cis", tensor=freqs_cis.to(device), persistent=False)

    def forward(
        self,
        *,
        features: torch.Tensor,
        feature_positions: torch.Tensor,
        feature_valid: torch.Tensor,
        anchor_tokens: torch.Tensor,
        anchor_positions: torch.Tensor,
        proposed_tokens: torch.Tensor,
        sts_temperatures: torch.Tensor,
        fp8_key_store: Optional[bool] = None,
    ) -> DrafterOutput:
        """Corrected step logits [b, B, vocab] and confidence [b, B] of b verifies, teacher-forced on proposed_tokens.

        features are BF16 [b, W, values]; only valid rows at positions [anchor - window, anchor - 1] are attended.
        fp8_key_store overrides the constructor's setting for this call.
        """
        attention_shape = self._attention_shape
        if fp8_key_store is not None:
            attention_shape = attention_shape._replace(fp8_key_store=fp8_key_store)
        age = anchor_positions[:, None] - feature_positions
        context_valid = feature_valid & (age >= 1) & (age <= self.model.window)
        block_offsets = torch.arange(self.model.block_size, device=anchor_positions.device)
        x = self._draft_stages(
            streams=self._block_streams(anchor_tokens=anchor_tokens),
            positions=anchor_positions[:, None] + block_offsets,
            context=self._project_features(features=features, valid=context_valid),
            context_positions=feature_positions,
            context_valid=context_valid,
            attention_shape=attention_shape,
        )
        prev_tokens = torch.cat([anchor_tokens[:, None], proposed_tokens[:, :-1]], dim=1)
        prev_emb = F.embedding(prev_tokens, self.get_parameter("markov_head.markov_w1.weight"))
        raw_confidence = self._raw_confidence(x=x, prev_emb=prev_emb)
        return DrafterOutput(
            step_logits=self._step_logits(x=x, prev_emb=prev_emb),
            confidence=torch.sigmoid(raw_confidence / sts_temperatures.float()),
            raw_confidence=raw_confidence,
        )

    def _project_features(self, *, features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # Padding rows are zeroed, so whatever they hold cannot turn the attention sums into NaN.
        rows = features.float().masked_fill(~valid[..., None], 0.0)
        projected = fit_fp16_rows(rows) @ self._matrix("stages.0.main_proj")
        return self._rms_norm(x=projected, name="stages.0.main_norm.weight")

    def _block_streams(self, *, anchor_tokens: torch.Tensor) -> torch.Tensor:
        """[anchor, mask x (block_size - 1)] embedded and repeated over the streams: [b, B, mult, h]."""
        masks = anchor_tokens.new_full((anchor_tokens.shape[0], self.model.block_size - 1), self.model.mask_token_id)
        tokens = torch.cat([anchor_tokens[:, None], masks], dim=1)
        table = self._in_out(name="embed_tokens", value=self.get_buffer("embed_tokens")).T
        return F.embedding(tokens, table).unsqueeze(-2).expand(-1, -1, self.model.hc_mult, -1)

    def _draft_stages(
        self,
        *,
        streams: torch.Tensor,
        positions: torch.Tensor,
        context: torch.Tensor,
        context_positions: torch.Tensor,
        context_valid: torch.Tensor,
        attention_shape: AttentionShape,
    ) -> torch.Tensor:
        """The stages' sublayers in order, then the last pre's mix of the streams: [b, B, h]."""
        pre: Optional[torch.Tensor] = None
        for stage in range(self.model.num_stages):
            prefix = f"stages.{stage}."
            attention = partial(
                draft_attention,
                positions=positions,
                context=context,
                context_positions=context_positions,
                context_valid=context_valid,
                weights=self._attention_weights(prefix),
                shape=attention_shape,
                freqs_cis=self.get_buffer("_freqs_cis"),
            )
            moe = partial(
                draft_moe,
                stage=stage,
                weights=self._moe_weights(prefix),
                shape=self._moe_shape,
                experts=self.experts,
            )
            for part, norm, sublayer in (
                ("attn", "input_layernorm", attention),
                ("ffn", "post_attention_layernorm", moe),
            ):
                streams, pre = lagged_sublayer(
                    streams=streams,
                    pre=pre,
                    weights=self._hc_weights(prefix=prefix, part=part, norm=norm),
                    shape=self._hc_shape,
                    sublayer=lambda x, run=sublayer: run(x=x),
                )
        return combine_streams(streams=streams, pre=pre)

    def _attention_weights(self, prefix: str) -> AttentionWeights:
        attn = prefix + "self_attn."
        return AttentionWeights(
            wkv=self._matrix(attn + "wkv"),
            wq_a=self._matrix(attn + "wq_a"),
            wq_b=self._matrix(attn + "wq_b"),
            wo_a=tuple(self._matrix(f"{attn}wo_a.slice.{group}") for group in range(self.model.o_groups)),
            wo_b=self._matrix(attn + "wo_b"),
            q_norm=self.get_parameter(attn + "q_norm.weight"),
            kv_norm=self.get_parameter(attn + "kv_norm.weight"),
            attn_sink=self.get_parameter(attn + "attn_sink"),
        )

    def _hc_weights(self, *, prefix: str, part: str, norm: str) -> HcWeights:
        return HcWeights(
            fn=self.get_parameter(f"{prefix}hc_{part}_fn"),
            scale=self.get_parameter(f"{prefix}hc_{part}_scale"),
            base=self.get_parameter(f"{prefix}hc_{part}_base"),
            norm=self.get_parameter(f"{prefix}{norm}.weight"),
        )

    def _moe_weights(self, prefix: str) -> MoeWeights:
        shared = prefix + "mlp.shared_experts."
        return MoeWeights(
            gate=self.get_parameter(prefix + "mlp.gate.weight"),
            correction_bias=self.get_buffer(prefix + "mlp.gate.e_score_correction_bias"),
            shared_gate=self._matrix(shared + "gate_proj"),
            shared_down=self._matrix(shared + "down_proj"),
            shared_up=self._matrix(shared + "up_proj"),
        )

    def _step_logits(self, *, x: torch.Tensor, prev_emb: torch.Tensor) -> torch.Tensor:
        normed = self._rms_norm(x=x, name=f"stages.{self.model.num_stages - 1}.norm.weight")
        base = normed @ self._in_out(name="lm_head", value=self.get_buffer("lm_head"))
        return base + prev_emb @ self._matrix("markov_head.markov_w2.weight")

    def _raw_confidence(self, *, x: torch.Tensor, prev_emb: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([x, prev_emb], dim=-1) if self.model.confidence_with_markov else x
        return F.linear(inputs, self.get_parameter("confidence_head.proj.weight")).squeeze(-1)

    def _rms_norm(self, *, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.rms_norm(x, (self.model.hidden_size,), self.get_parameter(name), self.model.rms_norm_eps)

    def _in_out(self, *, name: str, value: torch.Tensor) -> torch.Tensor:
        """The matrix as [in, out]."""
        return value.T if name in self._stored_names else value

    def _matrix(self, name: str) -> torch.Tensor:
        return self._in_out(name=name, value=self.get_parameter(name))


    def _owner(self, name: str) -> tuple[nn.Module, str]:
        """The submodule that holds a dotted cache name, made on demand, and the name's last part."""
        *path, leaf = name.split(".")
        module = self
        for part in path:
            if part not in module._modules:
                module.add_module(name=part, module=nn.Module())
            module = module._modules[part]
        return module, leaf

    def trainable_tensors(self) -> dict[str, nn.Parameter]:
        return {name: self.get_parameter(name) for name in self._trainable_names}

    def fixed_tensors(self) -> dict[str, torch.Tensor]:
        """The drafter's non-routed tensors that training leaves alone, the target's two included."""
        return {name: self.get_buffer(name) for name in self._fixed_names}
