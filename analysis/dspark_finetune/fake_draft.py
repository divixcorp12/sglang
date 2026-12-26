"""Write a small synthetic DSPARK draft and target directory, and decode its EXL3 groups without exllamav3."""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

# The draft's dspark_* expert counts differ from the text_config ones, as in the real export.
TOP_CONFIG = {
    "model_type": "deepseek_v41",
    "dspark_block_size": 5,
    "dspark_markov_rank": 16,
    "dspark_noise_token_id": 63,
    "dspark_target_layer_ids": [1, 2, 3],
    "dspark_n_routed_experts": 4,
    "dspark_num_experts_per_tok": 2,
}
TEXT_CONFIG = {
    "hidden_size": 32,
    "vocab_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "qk_rope_head_dim": 8,
    "q_lora_rank": 32,
    "o_lora_rank": 16,
    "o_groups": 2,
    "rms_norm_eps": 1e-6,
    "hc_mult": 2,
    "hc_eps": 1e-6,
    "hc_sinkhorn_iters": 4,
    "rope_theta": 10000,
    "max_position_embeddings": 256,
    "window_size": 8,
    "moe_intermediate_size": 32,
    "n_routed_experts": 8,
    "num_experts_per_tok": 3,
    "n_shared_experts": 1,
    "routed_scaling_factor": 1.5,
    "swiglu_limit": 10.0,
}


def fake_decode(*, trellis, suh, svh, mul1) -> torch.Tensor:
    """A deterministic stand-in for exl3_dense_weight: fp16 [in, out] from the group's tensors."""
    rows, cols, depth = trellis.shape
    cells = trellis[:, :, torch.arange(256) % depth].reshape(rows, cols, 16, 16)
    dense = cells.permute(0, 2, 1, 3).reshape(rows * 16, cols * 16).float()
    return (dense * suh.float()[:, None] * svh.float()[None, :]).half()


class _Writer:
    def __init__(self, seed: int):
        self.generator = torch.Generator().manual_seed(seed)
        self.tensors = {}

    def dense(self, name, *shape, dtype=torch.bfloat16):
        self.tensors[name] = (torch.randn(shape, generator=self.generator) * 0.1).to(dtype)

    def exl3(self, base, *, in_features, out_features):
        self.tensors[base + ".trellis"] = torch.randint(
            -8, 9, (in_features // 16, out_features // 16, 80), generator=self.generator, dtype=torch.int16
        )
        for suffix, size in (("suh", in_features), ("svh", out_features)):
            self.tensors[f"{base}.{suffix}"] = (torch.rand(size, generator=self.generator) * 0.1 + 0.2).half()
        self.tensors[base + ".mul1"] = torch.tensor(1, dtype=torch.int32)

    def save(self, directory: Path, config: dict):
        directory.mkdir(parents=True)
        save_file(self.tensors, directory / "model.safetensors")
        index = {"weight_map": {name: "model.safetensors" for name in sorted(self.tensors)}}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index))
        (directory / "config.json").write_text(json.dumps(config))


def write_draft_and_target(root, **config_overrides):
    """Write root/draft and root/target; an override replaces a config key, and None removes it."""
    top, text = dict(TOP_CONFIG), dict(TEXT_CONFIG)
    for key, value in config_overrides.items():
        section = text if key in text else top
        section[key] = value
        if value is None:
            del section[key]
    hidden, vocab = text["hidden_size"], text["vocab_size"]
    intermediate = text["moe_intermediate_size"]
    heads_dim = text["num_attention_heads"] * text["head_dim"]
    group_dim, o_rank = heads_dim // text["o_groups"], text["o_lora_rank"]
    experts = top.get("dspark_n_routed_experts") or text["n_routed_experts"]
    markov_rank = top.get("dspark_markov_rank") or 16
    stages = len(top.get("dspark_target_layer_ids") or TOP_CONFIG["dspark_target_layer_ids"])
    mix = (2 + text["hc_mult"]) * text["hc_mult"]

    draft = _Writer(seed=1)
    draft.exl3("mtp.0.main_proj", in_features=hidden * stages, out_features=hidden)
    draft.dense("mtp.0.main_norm.weight", hidden)
    for stage in range(stages):
        mtp = f"mtp.{stage}."
        draft.dense(mtp + "attn.attn_sink", text["num_attention_heads"], dtype=torch.float32)
        draft.dense(mtp + "attn.q_norm.weight", text["q_lora_rank"])
        draft.dense(mtp + "attn.kv_norm.weight", text["head_dim"])
        draft.exl3(mtp + "attn.wkv", in_features=hidden, out_features=text["head_dim"])
        draft.exl3(mtp + "attn.wq_a", in_features=hidden, out_features=text["q_lora_rank"])
        draft.exl3(mtp + "attn.wq_b", in_features=text["q_lora_rank"], out_features=heads_dim)
        for group in range(text["o_groups"]):
            draft.exl3(f"{mtp}attn.wo_a.slice.{group}", in_features=group_dim, out_features=o_rank)
        draft.exl3(mtp + "attn.wo_b", in_features=text["o_groups"] * o_rank, out_features=hidden)
        draft.dense(mtp + "attn_norm.weight", hidden)
        draft.dense(mtp + "ffn_norm.weight", hidden)
        draft.dense(mtp + "ffn.gate.weight", experts, hidden, dtype=torch.float16)
        draft.dense(mtp + "ffn.gate.bias", experts, dtype=torch.float16)
        draft.dense(mtp + "ffn.gate.bias_vl", experts, dtype=torch.float32)
        for part in ("attn", "ffn"):
            draft.dense(f"{mtp}hc_{part}_fn", mix, text["hc_mult"] * hidden, dtype=torch.float32)
            draft.dense(f"{mtp}hc_{part}_base", mix, dtype=torch.float32)
            draft.dense(f"{mtp}hc_{part}_scale", 3, dtype=torch.float32)
        for block in [f"experts.{e}" for e in range(experts)] + ["shared_experts"]:
            prefix = f"{mtp}ffn.{block}."
            draft.exl3(prefix + "w1", in_features=hidden, out_features=intermediate)
            draft.exl3(prefix + "w2", in_features=intermediate, out_features=hidden)
            draft.exl3(prefix + "w3", in_features=hidden, out_features=intermediate)
    last = f"mtp.{stages - 1}."
    draft.dense(last + "norm.weight", hidden)
    draft.dense(last + "markov_head.embed.weight", vocab, markov_rank)
    draft.dense(last + "markov_head.head.weight", vocab, markov_rank)
    confidence_in = hidden + (markov_rank if top.get("confidence_head_with_markov", True) else 0)
    draft.dense(last + "confidence_head.proj.weight", 1, confidence_in, dtype=torch.float32)

    target = _Writer(seed=2)
    target.dense("embed.weight", vocab, hidden)
    target.exl3("head", in_features=hidden, out_features=vocab)
    target.dense("norm.weight", hidden)

    draft_dir, target_dir = Path(root) / "draft", Path(root) / "target"
    draft.save(directory=draft_dir, config={**top, "text_config": text})
    target.save(directory=target_dir, config={"model_type": top.get("model_type"), "text_config": text})
    return draft_dir, target_dir
