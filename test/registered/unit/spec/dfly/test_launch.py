"""DFLY launch admission: the production-shaped launch and each refusal."""

import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups import (
    deepseek_v4_hook,
    expert_stream_requirements_exl3,
    kv_cache_hook,
    speculative_hook,
)
from sglang.srt.arg_groups.boundary_reduction import resolve_boundary_reduction
from sglang.srt.arg_groups.expert_stream_requirements import (
    expert_stream_requirements_for,
)
from sglang.srt.arg_groups.hicache_hook import resolve_hicache_dcp_compatibility
from sglang.srt.arg_groups.lora_hook import check_lora_speculative_compatibility
from sglang.srt.arg_groups.overrides import (
    resolution_result,
    resolved_view,
    run_post_process_pass,
)
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.environ import envs
from sglang.srt.layer_major.gate import launch_refusal
from sglang.srt.layers.moe.cpu_experts.draft_resident import write_resident_set
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dfly_components.dfly_expert_dir import (
    DFlyExpertDirSpec,
    write_expert_dir_spec,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# The production pool pin (arm_env.PROD_DSPARK_MAX_TOTAL_TOKENS).
KV_PIN_TOKENS = 409_600
NUM_TARGET_LAYERS = 40
NUM_DRAFT_LAYERS = 3

# The 1214 text_config: the 384 / 6 expert counts are the target's.
TARGET_TEXT_CONFIG = {
    "model_type": "deepseek_v41",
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


def draft_config(*, block_size: int = 6) -> dict:
    return {
        "architectures": ["DFlyDeepseekV41DraftModel"],
        "dfly_config": {
            "block_size": block_size,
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


def write_config(directory: str, config: dict) -> str:
    with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as stream:
        json.dump(config, stream)
    return directory


class DraftDirTestCase(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.draft_path = write_config(directory.name, draft_config())

    def launch_args(self, *, model_type: str = "deepseek_v41", **overrides):
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            speculative_algorithm="DFLY",
            speculative_draft_model_path=self.draft_path,
            max_running_requests=8,
            max_total_tokens=KV_PIN_TOKENS,
        )
        text = SimpleNamespace(**{**TARGET_TEXT_CONFIG, "model_type": model_type})
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type=model_type,
                architectures=["DeepseekV4ForCausalLM"],
                get_text_config=lambda: text,
            ),
            hf_text_config=text,
        )
        for name, value in overrides.items():
            setattr(args, name, value)
        return args


class TestDflyLaunch(DraftDirTestCase):
    def assert_accepted(self, args):
        try:
            handle_speculative_decoding(args)
        except ValueError as error:
            self.fail(f"the DFLY launch was refused: {error}")

    def assert_refused(self, args, cause: str):
        with self.assertRaises(ValueError) as caught:
            handle_speculative_decoding(args)
        message = str(caught.exception)
        self.assertNotIn("Unknown speculative algorithm", message)
        self.assertRegex(message, cause)

    def test_production_launch_keeps_the_kv_pin_and_overlap(self):
        args = self.launch_args()
        self.assert_accepted(args)
        self.assertEqual(resolution_result(args, "max_total_tokens"), KV_PIN_TOKENS)
        self.assertEqual(
            resolution_result(args, "mem_fraction_static"), args.mem_fraction_static
        )
        self.assertFalse(resolution_result(args, "disable_overlap_schedule"))

    def test_verify_width_is_the_drafters_block_size(self):
        for block_size in (6, 8):
            with self.subTest(block_size=block_size):
                write_config(self.draft_path, draft_config(block_size=block_size))
                args = self.launch_args()
                self.assert_accepted(args)
                self.assertEqual(
                    resolution_result(args, "speculative_num_draft_tokens"),
                    block_size,
                )

    def test_refusals_name_their_cause(self):
        cases = [
            (
                "no draft path",
                {"speculative_draft_model_path": None},
                r"speculative-draft-model-path",
            ),
            ("cpu", {"device": "cpu"}, r"(?i)cuda"),
            ("npu", {"device": "npu"}, r"(?i)cuda"),
            (
                "dp attention",
                {"enable_dp_attention": True, "attn_dp_size": 2},
                r"(?i)dp[ _-]attention|data.parallel attention|attn_dp",
            ),
            ("tp", {"tp_size": 2}, r"(?i)\btp\b|tp[ _-]size|tensor.parallel"),
            ("pp", {"pp_size": 2}, r"(?i)\bpp\b|pp[ _-]size|pipeline"),
            (
                "attention cp",
                {"attn_cp_size": 2},
                r"(?i)context.parallel|attn[ _-]cp|\bcp\b",
            ),
            (
                "prefill cp",
                {"enable_prefill_cp": True},
                r"(?i)context.parallel|prefill[ _-]cp|\bcp\b",
            ),
            (
                "pd prefill",
                {"disaggregation_mode": "prefill"},
                r"(?i)disaggregat|\bpd\b",
            ),
            (
                "pd decode",
                {"disaggregation_mode": "decode"},
                r"(?i)disaggregat|\bpd\b",
            ),
            ("lora", {"enable_lora": True, "lora_paths": ["adapter"]}, r"(?i)lora"),
            ("hisparse", {"enable_hisparse": True}, r"(?i)hisparse"),
            (
                "dspark block size",
                {"speculative_dspark_block_size": 5},
                r"(?i)dspark",
            ),
            (
                "dspark sts",
                {"speculative_dspark_confidence_sts_path": "sts.json"},
                r"(?i)dspark",
            ),
            (
                "dspark sps table",
                {"speculative_dspark_sps_table_path": "sps.json"},
                r"(?i)dspark",
            ),
            (
                "block verification",
                {"speculative_use_block_verification": True},
                r"(?i)block.verification",
            ),
        ]
        for label, overrides, cause in cases:
            with self.subTest(label):
                self.assert_refused(self.launch_args(**overrides), cause)

    def test_refuses_a_target_that_is_not_dsv41(self):
        self.assert_refused(
            self.launch_args(model_type="llama"), r"(?i)deepseek.?v4|dsv4"
        )

    def test_refuses_draft_cpu_experts(self):
        with envs.SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS.override(True):
            self.assert_refused(self.launch_args(), r"DRAFT_CPU_EXPERTS")

    def test_refuses_a_drafter_that_does_not_fit_the_target(self):
        config = draft_config()
        config["text_config"]["hidden_size"] = 4096
        write_config(self.draft_path, config)
        self.assert_refused(self.launch_args(), r"hidden_size")

    def expert_dir(self, *, num_layers: int = NUM_DRAFT_LAYERS) -> str:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        spec = DFlyExpertDirSpec(num_layers=num_layers, num_experts=128, bits=4)
        write_expert_dir_spec(directory.name, spec, source={})
        return directory.name

    def test_admits_a_converted_expert_directory_that_fits_the_drafter(self):
        self.assert_accepted(
            self.launch_args(speculative_dfly_expert_path=self.expert_dir())
        )

    def test_refuses_an_expert_directory_it_cannot_serve(self):
        for label, path, cause in (
            ("not converted", self.draft_path, r"not a converted DFly expert"),
            ("other drafter", self.expert_dir(num_layers=2), r"num_layers"),
        ):
            with self.subTest(label):
                self.assert_refused(
                    self.launch_args(speculative_dfly_expert_path=path), cause
                )

    def test_the_expert_directory_is_dflys_alone(self):
        for algorithm in (None, "DSPARK"):
            with self.subTest(algorithm=algorithm):
                self.assert_refused(
                    self.launch_args(
                        speculative_algorithm=algorithm,
                        speculative_draft_model_path=None,
                        speculative_dfly_expert_path=self.expert_dir(),
                    ),
                    r"speculative-dfly-expert-path",
                )

    def tiered(self, stages: dict[int, list[int]] | None, *, cpu_experts: bool = True):
        """The launch's draft CPU-expert settings, with a resident file of ``stages``."""
        path = ""
        if stages is not None:
            path = os.path.join(self.draft_path, "resident.json")
            write_resident_set(path, stages, n=128, source="")
        settings = ExitStack()
        settings.enter_context(
            envs.SGLANG_EXPERT_STREAM_ENABLE_DRAFT_CPU_EXPERTS.override(cpu_experts)
        )
        settings.enter_context(
            envs.SGLANG_EXPERT_STREAM_DRAFT_RESIDENT_PATH.override(path)
        )
        return settings

    def test_admits_cpu_experts_with_a_directory_and_a_resident_set(self):
        args = self.launch_args(speculative_dfly_expert_path=self.expert_dir())
        with self.tiered({0: [0, 127], 1: [3], 2: [5]}):
            self.assert_accepted(args)

    def test_refuses_a_resident_set_that_does_not_fit_the_drafter(self):
        for label, stages, cause in (
            ("no file", None, r"DRAFT_RESIDENT_PATH"),
            ("a layer short", {0: [1], 1: [1]}, r"layers \[0, 1\]"),
            ("a layer too many", {k: [1] for k in range(4)}, r"layers \[0, 1, 2, 3\]"),
            ("a layer with none", {0: [1], 1: [], 2: [1]}, r"layer 1"),
            ("no such expert", {0: [1], 1: [1], 2: [128]}, r"layer 2.*128"),
        ):
            with self.subTest(label), self.tiered(stages):
                self.assert_refused(
                    self.launch_args(speculative_dfly_expert_path=self.expert_dir()),
                    cause,
                )

    def test_a_resident_set_needs_the_directory_and_cpu_experts(self):
        stages = {0: [1], 1: [1], 2: [1]}
        for label, expert_path, cpu_experts in (
            ("no directory", None, False),
            ("no CPU experts", self.expert_dir(), False),
        ):
            with self.subTest(label), self.tiered(stages, cpu_experts=cpu_experts):
                self.assert_refused(
                    self.launch_args(speculative_dfly_expert_path=expert_path),
                    r"DRAFT_RESIDENT_PATH",
                )


    def test_refuses_hip_behind_the_cuda_device_string(self):
        platform = SimpleNamespace(is_hip=True)
        with mock.patch.object(speculative_hook, "get_platform", lambda: platform):
            self.assert_refused(self.launch_args(), "HIP")

    def test_boundary_reduction_does_not_read_the_drafter_as_an_hf_config(self):
        # A non-dummy target path: the dummy one never reads the draft config.
        args = self.launch_args(model_path="/models/dsv41-target")
        handle_speculative_decoding(args)
        run_post_process_pass(args, resolve_boundary_reduction)
        view = resolved_view(args)
        self.assertEqual(
            view.speculative_boundary_reduction, view.boundary_reduction
        )


class TestDflyTargetAdmission(CustomTestCase):
    def test_dsv41_feature_gate_admits_dfly(self):
        cfg = SimpleNamespace(
            enable_encoder_swa_bounded_replay=False,
            speculative_algorithm="DFLY",
            enable_hisparse=False,
            dsv4_attn_backend="fa3",
            enable_two_batch_overlap=False,
            pp_size=1,
            disaggregation_mode="null",
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend="disabled"),
                prefill=PhaseConfig(backend="disabled"),
            ),
            enable_decoder_swa_bounded_replay=True,
            enable_dp_attention=False,
            attn_cp_size=1,
            max_running_requests=1,
            enable_prefill_cp=False,
            cp_strategy=None,
            tp_size=1,
            attn_dp_size=1,
            dcp_size=1,
            ep_join_mode=None,
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )
        hook = deepseek_v4_hook
        with mock.patch.object(hook, "resolving_view", lambda server_args: server_args):
            with mock.patch.object(hook, "model_config_of", lambda _: model_config):
                try:
                    hook.validate_deepseek_v41_features(cfg)
                except (AssertionError, ValueError) as error:
                    self.fail(f"the DSV4.1 gate refused DFLY: {error}")

    def test_dsv4_defaults_admit_dfly(self):
        cfg = SimpleNamespace(
            dsv4_attn_backend="fa3",
            max_running_requests=8,
            speculative_algorithm="DFLY",
        )
        hook = deepseek_v4_hook
        platform = SimpleNamespace(is_hip=False)
        with (
            mock.patch.object(hook, "resolving_view", lambda _: cfg),
            mock.patch.object(hook, "run_post_process_pass"),
            mock.patch.object(hook, "get_platform", lambda: platform),
        ):
            try:
                hook.apply_deepseek_v4_defaults(cfg, "DeepseekV4ForCausalLM")
            except (AssertionError, ValueError) as error:
                self.fail(f"the DSV4 defaults refused DFLY: {error}")

    def test_layer_major_prefill_admits_dfly_behind_the_spec_switch(self):
        launch = dict(
            max_running_requests=1,
            speculative_algorithm="DFLY",
            enable_dp_attention=False,
            attn_cp_size=1,
            enable_two_batch_overlap=False,
        )
        with envs.SGLANG_ENABLE_LAYER_MAJOR_PREFILL_DSPARK.override(True):
            self.assertIsNone(launch_refusal(**launch))
        with envs.SGLANG_ENABLE_LAYER_MAJOR_PREFILL_DSPARK.override(False):
            self.assertIn("speculative decoding", launch_refusal(**launch))


class TestDflyExl3Gate(CustomTestCase):
    """The graphed-verify rules of the EXL3 gate, with DSPARK as the control for
    each environment."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model_path = write_config(
            directory.name,
            {
                "quantization_config": {"quant_method": "exl3"},
                "num_experts_per_tok": 6,
            },
        )
        self.env = ExitStack()
        self.addCleanup(self.env.close)

    def override(self, **values):
        for name, value in values.items():
            self.env.enter_context(getattr(envs, name).override(value))

    def graphed_verify_env(self):
        self.override(
            SGLANG_EXPERT_STREAM_ENABLE_GRAPH_GATHER=True,
            SGLANG_EXPERT_STREAM_ENABLE_GPU_RESIDENCY_UPDATE=True,
            SGLANG_EXPERT_STREAM_HOT_INSERT_ON_MISS_STAGE=2,
            SGLANG_RAGGED_VERIFY_MODE="static",
        )

    def cfg(self, algorithm: str):
        return SimpleNamespace(
            speculative_algorithm=algorithm,
            speculative_num_draft_tokens=6,
            model_path=self.model_path,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.BREAKABLE, max_bs=1),
                prefill=PhaseConfig(backend=Backend.DISABLED),
            ),
        )

    def assert_passes(self, check, algorithm: str):
        try:
            check(self.cfg(algorithm))
        except ValueError as error:
            self.fail(f"the EXL3 gate refused {algorithm}: {error}")

    def test_the_launch_resolves_to_exl3_requirements(self):
        cfg = self.cfg("DFLY")
        self.assertEqual(expert_stream_requirements_for(cfg, cfg).label, "EXL3")

    def test_admits_the_graphed_dfly_verify(self):
        self.graphed_verify_env()
        self.override(SGLANG_EXPERT_STREAM_GRAPH_GATHER_MISS_LANES=16)
        check = expert_stream_requirements_exl3._check_graphed_verify
        for algorithm in ("DSPARK", "DFLY"):
            with self.subTest(algorithm=algorithm):
                self.assert_passes(check, algorithm)

    def test_victim_lanes_are_bounded_by_the_dfly_verify_routes(self):
        self.graphed_verify_env()
        self.override(SGLANG_EXPERT_STREAM_ENABLE_CPU_EXPERTS=True)
        check = expert_stream_requirements_exl3._check_victim_lanes
        with envs.SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES.override(8):
            for algorithm in ("DSPARK", "DFLY"):
                with self.subTest(algorithm=algorithm):
                    self.assert_passes(check, algorithm)
        # 6 verify rows x top-6 routes.
        with envs.SGLANG_EXPERT_STREAM_GRAPH_GATHER_VICTIM_LANES.override(36):
            with self.assertRaisesRegex(ValueError, "36 routes"):
                check(self.cfg("DFLY"))


class TestDflyUnsupportedStores(CustomTestCase):
    """Allowlists DFLY stays out of."""

    def test_lora_is_refused(self):
        cfg = SimpleNamespace(speculative_algorithm="DFLY")
        with mock.patch(
            "sglang.srt.arg_groups.lora_hook.resolving_view", lambda _: cfg
        ):
            with self.assertRaisesRegex(ValueError, "DFLY"):
                check_lora_speculative_compatibility(cfg)

    def test_sm100_native_nvfp4_kv_is_refused(self):
        cfg = SimpleNamespace(
            kv_cache_dtype="nvfp4",
            enable_unified_memory=False,
            speculative_algorithm="DFLY",
        )
        view = SimpleNamespace(attention_backend="trtllm_mha")
        platform = SimpleNamespace(is_cuda=True, is_sm100=True, is_sm120=False)
        with (
            mock.patch.object(kv_cache_hook, "resolving_view", lambda _: cfg),
            mock.patch.object(kv_cache_hook, "resolved_view", lambda _: view),
            mock.patch.object(kv_cache_hook, "use_mla_backend", lambda _: True),
            mock.patch.object(
                kv_cache_hook,
                "attention_backends_of",
                lambda _: ("trtllm_mha", "trtllm_mha"),
            ),
            mock.patch.object(kv_cache_hook, "get_platform", lambda: platform),
        ):
            with self.assertRaisesRegex(ValueError, "not yet support DFLY"):
                kv_cache_hook.handle_kv4_compatibility(cfg)

    def test_hicache_with_sharded_kv_is_refused(self):
        cfg = SimpleNamespace(
            dcp_size=2,
            enable_hierarchical_cache=True,
            hicache_storage_backend=None,
            speculative_algorithm="DFLY",
        )
        with mock.patch(
            "sglang.srt.arg_groups.hicache_hook.resolving_view", lambda _: cfg
        ):
            with self.assertRaisesRegex(NotImplementedError, "speculative"):
                resolve_hicache_dcp_compatibility(cfg)


if __name__ == "__main__":
    unittest.main()
