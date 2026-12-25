"""Pure-torch DFly2 reference written from the published formulas, plus the random
checkpoint it shares with the model under test. Projections and norms round to the
dtype of their input; mixing, routing, rotation and attention are computed in FP32.
"""

import math

import torch
import torch.nn.functional as F

from sglang.srt.speculative.dfly_components.dfly_model import (
    DFlyAttentionShape,
    DFlyDraftModel,
    DFlyRopeConfig,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu", disabled="helper module, no tests")

# (atol, rtol), fixed before the model was implemented.
FP32_TOL = (1e-5, 1e-4)
COMPOSED_TOL = (1e-4, 1e-4)
BF16_TOL = (2.0**-6, 2.0**-7)

HIDDEN = 16
HC_MULT = 4
SINKHORN_ITERS = 20
RMS_EPS = 1e-20
HC_EPS = 1e-6
HEADS = 4
HEAD_DIM = 12
ROPE_DIM = 8
Q_LORA = 6
O_GROUPS = 2
O_LORA = 3
NUM_LAYERS = 3
NUM_EXPERTS = 8
TOP_K = 3
EXPERT_DIM = 5
ROUTED_SCALE = 1.5
SWIGLU_LIMIT = 10.0
CORRECTION_DIM = 10
MAX_SLOTS = 16
BLOCK = 6
VOCAB = 23
MASK_TOKEN = VOCAB - 1
ROPE = dict(
    theta=160000.0, original_seq_len=65536, factor=16.0, beta_fast=32.0, beta_slow=1.0
)

FP32_PARAMETERS = (
    "attn_sink",
    "block_sink",
    "block_rel_bias",
    "block_gate_bias",
    ".fn",
    ".base",
    ".scale",
    ".ffn.gate.weight",
    ".ffn.gate.bias",
)


def assert_close(case, component, actual, expected, tol):
    atol, rtol = tol
    case.assertEqual(actual.shape, expected.shape, component)
    case.assertEqual(actual.dtype, expected.dtype, component)
    error = (actual.double() - expected.double()).abs()
    max_error = error.max().item()
    print(f"dfly-numerics component={component} max_abs_err={max_error:.3e}")
    allowed = atol + rtol * expected.double().abs()
    case.assertTrue(
        bool((error <= allowed).all()),
        f"{component}: max abs error {max_error:.3e}, atol={atol} rtol={rtol}",
    )


def _weight_shapes():
    query_dim = HEADS * HEAD_DIM
    projections = {
        "wq_b": (query_dim, Q_LORA),
        "q_norm": (Q_LORA,),
        "kv_norm": (HEAD_DIM,),
        "wo_a": (O_GROUPS * O_LORA, query_dim // O_GROUPS),
        "wo_b": (HIDDEN, O_GROUPS * O_LORA),
    }
    shapes = {
        "mtp_fusion.enorm.weight": (HIDDEN,),
        "mtp_fusion.hnorm.weight": (HIDDEN,),
        "mtp_fusion.gate": (HIDDEN,),
        "mtp_fusion.eh_proj.weight": (HIDDEN, 2 * HIDDEN),
        "final_norm.weight": (HIDDEN,),
    }
    mixes = HC_MULT * (2 + HC_MULT)
    for i in range(NUM_LAYERS):
        layer = f"layers.{i}"
        attn = dict(projections, wq_a=(Q_LORA, HIDDEN), wkv=(HEAD_DIM, HIDDEN))
        for name, shape in attn.items():
            shapes[f"{layer}.attn.{name}.weight"] = shape
        shapes[f"{layer}.attn.attn_sink"] = (HEADS,)
        shapes[f"{layer}.attn_norm.weight"] = (HIDDEN,)
        shapes[f"{layer}.ffn_norm.weight"] = (HIDDEN,)
        for hc in ("hc_attn", "hc_ffn"):
            shapes[f"{layer}.{hc}.fn"] = (mixes, HC_MULT * HIDDEN)
            shapes[f"{layer}.{hc}.base"] = (mixes,)
            shapes[f"{layer}.{hc}.scale"] = (3,)
        shapes[f"{layer}.ffn.gate.weight"] = (NUM_EXPERTS, HIDDEN)
        shapes[f"{layer}.ffn.gate.bias"] = (NUM_EXPERTS,)
        shapes[f"{layer}.ffn.shared_experts.w1.weight"] = (EXPERT_DIM, HIDDEN)
        shapes[f"{layer}.ffn.shared_experts.w3.weight"] = (EXPERT_DIM, HIDDEN)
        shapes[f"{layer}.ffn.shared_experts.w2.weight"] = (HIDDEN, EXPERT_DIM)
    correction = "hidden_correction"
    for name, shape in {
        "hidden_norm": (HIDDEN,),
        "embed_norm": (HIDDEN,),
        "gate_proj": (CORRECTION_DIM, 2 * HIDDEN),
        "up_proj": (CORRECTION_DIM, 2 * HIDDEN),
        "down_proj": (HIDDEN, CORRECTION_DIM),
    }.items():
        shapes[f"{correction}.{name}.weight"] = shape
    attentive = f"{correction}.attention"
    for name, shape in dict(
        projections,
        q_in=(Q_LORA, 2 * HIDDEN),
        kv_in=(HEAD_DIM, 2 * HIDDEN),
        block_gate=(HEADS, 2 * HIDDEN),
    ).items():
        shapes[f"{attentive}.{name}.weight"] = shape
    for name in ("attn_sink", "block_sink"):
        shapes[f"{attentive}.{name}"] = (HEADS,)
    for name in ("block_rel_bias", "block_gate_bias"):
        shapes[f"{attentive}.{name}"] = (HEADS, MAX_SLOTS)
    return shapes


def _random_weights(generator):
    weights = {}
    for name, shape in _weight_shapes().items():
        noise = torch.randn(shape, generator=generator)
        if "norm.weight" in name:
            weights[name] = 1.0 + 0.1 * noise
        elif name.endswith(".fn"):
            weights[name] = 0.2 * noise
        elif name.endswith(".scale"):
            weights[name] = 1.0 + 0.3 * noise
        elif len(shape) == 2 and name.endswith(".weight"):
            weights[name] = noise * (2.0 / math.sqrt(shape[1]))
        else:
            weights[name] = 0.5 * noise
    return weights


class DenseExperts:
    """One layer's routed experts as dense matrices, applied token by token."""

    def __init__(self, generator):
        def draw(*shape):
            return torch.randn(shape, generator=generator) * (2.0 / math.sqrt(shape[-1]))

        self.w1 = draw(NUM_EXPERTS, EXPERT_DIM, HIDDEN)
        self.w3 = draw(NUM_EXPERTS, EXPERT_DIM, HIDDEN)
        self.w2 = draw(NUM_EXPERTS, HIDDEN, EXPERT_DIM)

    def apply(self, x, expert_ids, weights):
        out = torch.zeros(x.shape, dtype=torch.float32)
        for token in range(x.shape[0]):
            for rank in range(expert_ids.shape[1]):
                expert = int(expert_ids[token, rank])
                value = swiglu(
                    x[token].float(), self.w1[expert], self.w3[expert], self.w2[expert]
                )
                out[token] += weights[token, rank].float() * value
        return out.to(x.dtype)


def build_model(seed=0):
    generator = torch.Generator().manual_seed(seed)
    weights = _random_weights(generator)
    experts = [DenseExperts(generator) for _ in range(NUM_LAYERS)]
    model = DFlyDraftModel(
        shape=DFlyAttentionShape(
            hidden_size=HIDDEN,
            num_heads=HEADS,
            head_dim=HEAD_DIM,
            rope_dim=ROPE_DIM,
            q_lora_rank=Q_LORA,
            o_groups=O_GROUPS,
            o_lora_rank=O_LORA,
            rms_eps=RMS_EPS,
            rope=DFlyRopeConfig(**ROPE),
        ),
        hc_mult=HC_MULT,
        sinkhorn_iters=SINKHORN_ITERS,
        hc_eps=HC_EPS,
        num_experts=NUM_EXPERTS,
        expert_top_k=TOP_K,
        expert_intermediate_size=EXPERT_DIM,
        routed_scaling_factor=ROUTED_SCALE,
        swiglu_limit=SWIGLU_LIMIT,
        correction_intermediate_size=CORRECTION_DIM,
        max_block_slots=MAX_SLOTS,
        block_size=BLOCK,
        mask_token_id=MASK_TOKEN,
        routed_experts=experts,
    )
    model.load_state_dict(weights, strict=True)
    return model, weights, experts


def cast_dense_to_bf16(model, weights):
    """The checkpoint's split: dense weights BF16, the FP32 parameters as stored."""
    cast = {
        name: value
        if name.endswith(FP32_PARAMETERS)
        else value.to(torch.bfloat16)
        for name, value in weights.items()
    }
    for name, parameter in model.named_parameters():
        parameter.data = cast[name].clone()
    return cast


def linear(x, weight):
    return (x.float() @ weight.float().T).to(x.dtype)


def rms_norm(x, weight):
    value = x.float()
    scale = torch.rsqrt(value.square().mean(-1, keepdim=True) + RMS_EPS)
    return (value * scale * weight.float()).to(x.dtype)


def rope_frequencies():
    theta = ROPE["theta"]

    def correction_dim(rotations):
        turns = ROPE["original_seq_len"] / (rotations * 2 * math.pi)
        return ROPE_DIM * math.log(turns) / (2 * math.log(theta))

    low = max(math.floor(correction_dim(ROPE["beta_fast"])), 0)
    high = min(math.ceil(correction_dim(ROPE["beta_slow"])), ROPE_DIM - 1)
    high = high + 0.001 if high == low else high
    index = torch.arange(ROPE_DIM // 2, dtype=torch.float32)
    freqs = theta ** (-2 * index / ROPE_DIM)
    ramp = ((index - low) / (high - low)).clamp(0, 1)
    return freqs * (1 - ramp) + freqs / ROPE["factor"] * ramp


def rotate(x, positions, inverse=False):
    head, tail = x[..., :-ROPE_DIM].float(), x[..., -ROPE_DIM:].float()
    positions = positions.reshape(positions.shape + (1,) * (x.dim() - positions.dim()))
    angle = positions.float() * rope_frequencies()
    cos, sin = angle.cos(), -angle.sin() if inverse else angle.sin()
    real, imag = tail[..., 0::2], tail[..., 1::2]
    turned = torch.stack(
        (real * cos - imag * sin, real * sin + imag * cos), dim=-1
    ).flatten(-2)
    return torch.cat((head, turned), dim=-1).to(x.dtype)


def sunk_softmax(scores, sink):
    """The sink joins the denominator only; its value is zero."""
    column = sink.float()[..., None].expand(scores.shape[:-1] + (1,))
    return torch.softmax(torch.cat((scores, column), dim=-1), dim=-1)[..., :-1]


def context_read(query, keys, mask, sink):
    """``query`` [batch, slots, heads, dim], ``keys`` [batch, keys, dim]."""
    scores = torch.einsum("bshd,bkd->bshk", query.float(), keys.float())
    scores = scores * HEAD_DIM**-0.5
    scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
    probs = sunk_softmax(scores, sink)
    return torch.einsum("bshk,bkd->bshd", probs, keys.float()).to(query.dtype)


def project_output(o, wo_a, wo_b):
    grouped = o.reshape(o.shape[:-2] + (O_GROUPS, HEADS * HEAD_DIM // O_GROUPS))
    parts = [
        linear(grouped[..., g, :], wo_a[g * O_LORA : (g + 1) * O_LORA])
        for g in range(O_GROUPS)
    ]
    return linear(torch.cat(parts, dim=-1), wo_b)


def attention_query(w, prefix, x, positions):
    latent = rms_norm(linear(x, w[f"{prefix}.wq_a.weight"]), w[f"{prefix}.q_norm.weight"])
    query = linear(latent, w[f"{prefix}.wq_b.weight"])
    query = query.reshape(query.shape[:-1] + (HEADS, HEAD_DIM))
    return rotate(query, positions)


def attention_block_keys(w, prefix, x, positions):
    keys = rms_norm(linear(x, w[f"{prefix}.wkv.weight"]), w[f"{prefix}.kv_norm.weight"])
    return rotate(keys, positions)


def attention(w, prefix, x, positions, context_keys, context_mask):
    block_keys = attention_block_keys(w, prefix, x, positions)
    keys = torch.cat((context_keys.to(block_keys.dtype), block_keys), dim=1)
    mask = torch.cat((context_mask, torch.ones(x.shape[:2], dtype=torch.bool)), dim=1)
    query = attention_query(w, prefix, x, positions)
    o = context_read(query, keys, mask, w[f"{prefix}.attn_sink"])
    return project_output(
        rotate(o, positions, inverse=True),
        w[f"{prefix}.wo_a.weight"],
        w[f"{prefix}.wo_b.weight"],
    )


def sinkhorn(logits):
    comb = torch.softmax(logits, dim=-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return comb


def hc_coefficients(w, prefix, streams):
    flat = streams.flatten(-2).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_EPS)
    mixes = (flat @ w[f"{prefix}.fn"].T) * rsqrt
    base, scale = w[f"{prefix}.base"], w[f"{prefix}.scale"]
    n = HC_MULT
    pre = torch.sigmoid(mixes[..., :n] * scale[0] + base[:n]) + HC_EPS
    post = 2 * torch.sigmoid(mixes[..., n : 2 * n] * scale[1] + base[n : 2 * n])
    comb = mixes[..., 2 * n :] * scale[2] + base[2 * n :]
    return pre, post, sinkhorn(comb.reshape(comb.shape[:-1] + (n, n)))


def collapse(streams, pre):
    return (streams.float() * pre[..., None]).sum(-2).to(streams.dtype)


def expand(out, residual, post, comb):
    mixed = post[..., None] * out.float()[..., None, :] + comb @ residual.float()
    return mixed.to(residual.dtype)


def swiglu(x, w1, w3, w2):
    up = (w1.float() @ x.float()[..., None])[..., 0].clamp(max=SWIGLU_LIMIT)
    gate = (w3.float() @ x.float()[..., None])[..., 0].clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    return (w2.float() @ (F.silu(up) * gate)[..., None])[..., 0]


def route(w, prefix, x):
    logits = x.float() @ w[f"{prefix}.gate.weight"].float().T
    scores = F.softplus(logits).sqrt()
    ids = torch.topk(scores + w[f"{prefix}.gate.bias"], TOP_K, dim=-1).indices
    selected = scores.gather(-1, ids)
    return ids, selected / selected.sum(-1, keepdim=True) * ROUTED_SCALE


def shared_expert(w, prefix, x):
    up = linear(x, w[f"{prefix}.shared_experts.w1.weight"]).float()
    gate = linear(x, w[f"{prefix}.shared_experts.w3.weight"]).float()
    activated = F.silu(up.clamp(max=SWIGLU_LIMIT)) * gate.clamp(
        -SWIGLU_LIMIT, SWIGLU_LIMIT
    )
    return linear(activated.to(x.dtype), w[f"{prefix}.shared_experts.w2.weight"])


def moe(w, prefix, experts, x):
    flat = x.reshape(-1, HIDDEN)
    ids, weights = route(w, prefix, flat)
    out = shared_expert(w, prefix, flat) + experts.apply(flat, ids, weights)
    return out.reshape(x.shape)


def layer(w, i, experts, streams, pre_mix, positions, context_keys, context_mask):
    prefix = f"layers.{i}"
    attn_pre, post, comb = hc_coefficients(w, f"{prefix}.hc_attn", streams)
    x = rms_norm(collapse(streams, pre_mix), w[f"{prefix}.attn_norm.weight"])
    out = attention(w, f"{prefix}.attn", x, positions, context_keys, context_mask)
    streams = expand(out, streams, post, comb)
    ffn_pre, post, comb = hc_coefficients(w, f"{prefix}.hc_ffn", streams)
    x = rms_norm(collapse(streams, attn_pre), w[f"{prefix}.ffn_norm.weight"])
    out = moe(w, f"{prefix}.ffn", experts, x)
    return expand(out, streams, post, comb), ffn_pre


def backbone(w, experts, block_embeds, positions, context_keys, context_mask):
    streams = torch.stack([block_embeds] * HC_MULT, dim=-2)
    pre_mix = torch.zeros(block_embeds.shape[:-1] + (HC_MULT,))
    pre_mix[..., 0] = 1.0
    for i in range(NUM_LAYERS):
        streams, pre_mix = layer(
            w,
            i,
            experts[i],
            streams,
            pre_mix,
            positions,
            context_keys[:, i],
            context_mask[:, i],
        )
    return rms_norm(collapse(streams, pre_mix), w["final_norm.weight"])


def fuse(w, embed, target_hidden):
    joined = torch.cat(
        (
            rms_norm(embed, w["mtp_fusion.enorm.weight"]),
            rms_norm(target_hidden, w["mtp_fusion.hnorm.weight"]),
        ),
        dim=-1,
    )
    gate = w["mtp_fusion.gate"].to(embed.dtype)
    return embed + gate * linear(joined, w["mtp_fusion.eh_proj.weight"])


def correction_inputs(w, hidden, previous_embedding):
    return torch.cat(
        (
            rms_norm(hidden, w["hidden_correction.hidden_norm.weight"]),
            rms_norm(previous_embedding, w["hidden_correction.embed_norm.weight"]),
        ),
        dim=-1,
    )


def correction_mlp(w, inputs):
    gate = F.silu(linear(inputs, w["hidden_correction.gate_proj.weight"]))
    up = linear(inputs, w["hidden_correction.up_proj.weight"])
    return linear(gate * up, w["hidden_correction.down_proj.weight"])


_ATTENTIVE = "hidden_correction.attention"


def correction_query(w, inputs, positions):
    latent = rms_norm(
        linear(inputs, w[f"{_ATTENTIVE}.q_in.weight"]),
        w[f"{_ATTENTIVE}.q_norm.weight"],
    )
    query = linear(latent, w[f"{_ATTENTIVE}.wq_b.weight"])
    return rotate(query.reshape(-1, HEADS, HEAD_DIM), positions)


def correction_block_key(w, inputs, positions):
    key = rms_norm(
        linear(inputs, w[f"{_ATTENTIVE}.kv_in.weight"]),
        w[f"{_ATTENTIVE}.kv_norm.weight"],
    )
    return rotate(key, positions)


def correction_context_read(w, query, context_keys, context_mask):
    sink = w[f"{_ATTENTIVE}.attn_sink"]
    return context_read(query[:, None], context_keys, context_mask, sink)[:, 0]


def correction_block_read(w, query, prefix_keys, inputs):
    slot = prefix_keys.shape[1] - 1
    scores = torch.einsum("bhd,btd->bht", query.float(), prefix_keys.float())
    scores = scores * HEAD_DIM**-0.5
    distance = slot - torch.arange(slot + 1)
    scores = scores + w[f"{_ATTENTIVE}.block_rel_bias"][:, distance]
    probs = sunk_softmax(scores, w[f"{_ATTENTIVE}.block_sink"])
    read = torch.einsum("bht,btd->bhd", probs, prefix_keys.float())
    gate_logits = linear(inputs, w[f"{_ATTENTIVE}.block_gate.weight"]).float()
    gate = torch.tanh(gate_logits + w[f"{_ATTENTIVE}.block_gate_bias"][:, slot])
    return (read * gate[..., None]).to(query.dtype)


def attentive_correction(
    w, inputs, positions, prefix_keys, context_keys, context_mask
):
    query = correction_query(w, inputs, positions)
    o = correction_context_read(w, query, context_keys, context_mask)
    o = o + correction_block_read(w, query, prefix_keys, inputs)
    return project_output(
        rotate(o, positions, inverse=True),
        w[f"{_ATTENTIVE}.wo_a.weight"],
        w[f"{_ATTENTIVE}.wo_b.weight"],
    )


def correct_slot(
    w, hidden, previous_embedding, positions, prefix_keys, context_keys, context_mask
):
    inputs = correction_inputs(w, hidden, previous_embedding)
    key = correction_block_key(w, inputs, positions)
    prefix_keys = torch.cat((prefix_keys, key[:, None]), dim=1)
    delta = correction_mlp(w, inputs) + attentive_correction(
        w, inputs, positions, prefix_keys, context_keys, context_mask
    )
    return hidden + delta, prefix_keys


def draft_block(
    w,
    experts,
    *,
    embeddings,
    lm_head,
    bonus_tokens,
    target_hidden,
    anchors,
    context_keys,
    context_mask,
    sample_fn,
):
    previous = embeddings[bonus_tokens]
    masks = embeddings[MASK_TOKEN].expand(len(bonus_tokens), BLOCK - 1, HIDDEN)
    block = torch.cat((fuse(w, previous, target_hidden)[:, None], masks), dim=1)
    positions = anchors[:, None] + torch.arange(BLOCK)
    hidden = backbone(w, experts, block, positions, context_keys, context_mask)
    prefix_keys = hidden.new_zeros(len(bonus_tokens), 0, HEAD_DIM)
    tokens, logits = [], []
    for slot in range(BLOCK):
        corrected, prefix_keys = correct_slot(
            w,
            hidden[:, slot],
            previous,
            positions[:, slot],
            prefix_keys,
            context_keys[:, -1],
            context_mask[:, -1],
        )
        if slot == 0:
            continue
        slot_logits = linear(corrected, lm_head)
        token = sample_fn(logits=slot_logits, slot=slot)
        previous = embeddings[token]
        tokens.append(token)
        logits.append(slot_logits)
    return torch.stack(tokens, dim=1), torch.stack(logits, dim=1)


def random_context(generator, batch, keys=7):
    """Context keys and a mask with holes, [batch, layers, keys, ...]."""
    context_keys = torch.randn(batch, NUM_LAYERS, keys, HEAD_DIM, generator=generator)
    context_mask = torch.ones(batch, NUM_LAYERS, keys, dtype=torch.bool)
    context_mask[:, :, 1] = False
    context_mask[-1, :, -3:] = False
    return context_keys, context_mask
