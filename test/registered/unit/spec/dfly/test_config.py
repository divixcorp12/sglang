"""DFly2 draft checkpoint geometry parsing and target-fit refusals."""

import copy
import unittest
from types import SimpleNamespace

from sglang.srt.speculative.dfly_components.dfly_config import (
    DFlySpec,
    check_against_target,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_TARGET_LAYERS = 40
NUM_DRAFT_LAYERS = 3

# The 1214 text_config: note the 384 / 6 expert counts, which are the target's.
TARGET_TEXT_CONFIG = {
    "num_hidden_layers": NUM_TARGET_LAYERS,
    "hidden_size": 5120,
    "num_attention_heads": 64,
    "head_dim": 512,
    "v_head_dim": 512,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 448,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_groups": 8,
    "o_lora_rank": 1024,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-6,
    "rms_norm_eps": 1e-20,
    "vocab_size": 129280,
    "moe_intermediate_size": 2304,
    "swiglu_limit": 10.0,
    "n_routed_experts": 384,
    "num_experts_per_tok": 6,
    "routed_scaling_factor": 1.5,
    "sliding_window": 128,
    "index_topk": 512,
    "compress_ratios": [1] * NUM_TARGET_LAYERS,
    "kv_source_layer_ids": [20],
    "index_source_layer_ids": [20, 24, 28, 32, 36],
}

RELEASED_CONFIG = {
    "architectures": ["DFlyDeepseekV41DraftModel"],
    "dfly_config": {
        "block_size": 6,
        "causal_block": False,
        "target_kv_layers": [28, 32, 36],
        "target_index_layers": [28, 32, 36],
        "index_topk": 512,
        "mask_token_id": 128799,
        "rope": {
            "theta": 160000,
            "original_seq_len": 65536,
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
        },
        "mtp_fusion": "slot0",
        "hidden_correction": {"intermediate_size": 5120},
        "attentive_correction": {
            "source_layer": -1,
            "block_keys": True,
            "block_mode": "gated",
            "block_kv_in": "hidden_embed",
            "max_block_slots": 16,
        },
        "dense_dtype": "bfloat16",
    },
    "text_config": {
        **TARGET_TEXT_CONFIG,
        "compress_ratios": [1] * (NUM_TARGET_LAYERS + NUM_DRAFT_LAYERS),
        "num_nextn_predict_layers": NUM_DRAFT_LAYERS,
    },
}


def _config(**dfly_overrides):
    config = copy.deepcopy(RELEASED_CONFIG)
    config["dfly_config"].update(dfly_overrides)
    return config


def _target(**overrides):
    return SimpleNamespace(**{**copy.deepcopy(TARGET_TEXT_CONFIG), **overrides})


def _check(config, target):
    check_against_target(DFlySpec.from_config(config), target)


class TestDFlySpecParsing(CustomTestCase):
    def test_released_config_takes_draft_routing_over_target_text_config(self):
        spec = DFlySpec.from_config(_config())

        self.assertEqual(
            (spec.num_experts, spec.num_experts_per_tok, spec.num_layers), (128, 3, 3)
        )
        self.assertEqual(spec.routed_scaling_factor, 1.5)
        self.assertEqual(spec.swiglu_limit, 10.0)
        self.assertEqual(spec.block_size, 6)
        self.assertEqual(spec.target_index_layers, (28, 32, 36))
        self.assertEqual(
            (spec.index_topk, spec.window_size, spec.mask_token_id), (512, 128, 128799)
        )
        self.assertEqual(
            (
                spec.rope_theta,
                spec.rope_original_seq_len,
                spec.rope_factor,
                spec.rope_beta_fast,
                spec.rope_beta_slow,
            ),
            (160000, 65536, 16, 32, 1),
        )

    def test_released_config_fits_the_target(self):
        _check(_config(), _target())

    def test_block_size_bounds_are_inclusive(self):
        for block_size in (2, 16):
            with self.subTest(block_size=block_size):
                _check(_config(block_size=block_size), _target())

    def test_missing_required_entries_are_named(self):
        for path in (
            ("dfly_config",),
            ("text_config",),
            ("dfly_config", "block_size"),
            ("dfly_config", "target_index_layers"),
            ("dfly_config", "rope"),
            ("dfly_config", "attentive_correction"),
            ("text_config", "hidden_size"),
        ):
            with self.subTest(path=path):
                config = _config()
                parent = config
                for key in path[:-1]:
                    parent = parent[key]
                del parent[path[-1]]
                with self.assertRaisesRegex(ValueError, path[-1]):
                    DFlySpec.from_config(config)


class TestDFlyTargetRefusals(CustomTestCase):
    def test_unsupported_draft_modes_are_named(self):
        cases = (
            ({"causal_block": True}, "causal_block"),
            ({"mtp_fusion": "gate"}, "mtp_fusion"),
            ({"block_size": 1}, "block_size"),
            ({"block_size": 17}, "block_size"),
            (
                {"target_kv_layers": [28, 32, 35]},
                "target_kv_layers|target_index_layers",
            ),
        )
        for overrides, field in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, field):
                    _check(_config(**overrides), _target())

    def test_geometry_mismatch_names_the_field(self):
        for field in (
            "hidden_size",
            "num_attention_heads",
            "qk_rope_head_dim",
            "q_lora_rank",
            "o_groups",
            "o_lora_rank",
            "hc_mult",
            "vocab_size",
            "moe_intermediate_size",
        ):
            with self.subTest(field=field):
                target = _target(**{field: TARGET_TEXT_CONFIG[field] * 2})
                with self.assertRaisesRegex(ValueError, field):
                    _check(_config(), target)

    def test_paired_layer_without_ratio_one_is_refused(self):
        ratios = [1] * NUM_TARGET_LAYERS
        ratios[32] = 2
        with self.assertRaisesRegex(ValueError, "compress_ratios|target_index_layers"):
            _check(_config(), _target(compress_ratios=ratios))

    def test_paired_layer_that_is_not_an_index_source_is_refused(self):
        target = _target(index_source_layer_ids=[20, 24, 28, 36])
        with self.assertRaisesRegex(
            ValueError, "index_source_layer_ids|target_index_layers"
        ):
            _check(_config(), target)

    def test_paired_layer_beyond_the_target_is_refused(self):
        layers = [28, 32, NUM_TARGET_LAYERS]
        with self.assertRaisesRegex(
            ValueError, "target_kv_layers|target_index_layers"
        ):
            _check(
                _config(target_kv_layers=layers, target_index_layers=layers),
                _target(),
            )


if __name__ == "__main__":
    unittest.main()
