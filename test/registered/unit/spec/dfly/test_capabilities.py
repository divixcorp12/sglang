"""Capability answers per speculative algorithm, and the DFLY source-site ledger.

The tables are written out so that adding DFLY cannot move an older algorithm's
answer unnoticed.
"""

import ast
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import spec_info, spec_utils
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo
from sglang.srt.speculative.spec_sampling_mask import (
    validate_spec_sampling_mask_request,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

REPO_ROOT = Path(__file__).resolve().parents[5]
LEDGER_PATH = REPO_ROOT / "benchmarks/dsv41_baseline/dfly/capability-sites.json"
WORKER_MODULE = "sglang.srt.speculative.dfly_components.dfly_worker"

EXISTING = (
    "DFLASH",
    "UNO",
    "DSPARK",
    "EAGLE",
    "EAGLE3",
    "FROZEN_KV_MTP",
    "STANDALONE",
    "NGRAM",
    "NONE",
)
EAGLES = {"EAGLE", "EAGLE3", "FROZEN_KV_MTP"}
# capability -> the existing algorithms that answer True; every other one is False.
EXISTING_ANSWERS = {
    "is_some": set(EXISTING) - {"NONE"},
    "is_none": {"NONE"},
    "is_speculative": set(EXISTING) - {"NONE"},
    "is_eagle": EAGLES,
    "is_eagle3": {"EAGLE3"},
    "is_frozen_kv_mtp": {"FROZEN_KV_MTP"},
    "is_dflash": {"DFLASH"},
    "is_uno": {"UNO"},
    "is_dspark": {"DSPARK"},
    "is_dflash_family": {"DFLASH", "DSPARK"},
    "is_standalone": {"STANDALONE"},
    "is_ngram": {"NGRAM"},
    "supports_target_verify_for_draft": {"DFLASH", "DSPARK"},
    "supports_prefill_shared_read_done": {"NONE", "DFLASH", "DSPARK"},
    "supports_mixed_chunk": {"EAGLE", "EAGLE3", "DFLASH", "DSPARK"},
    "supports_ragged_verify": {"DSPARK"},
    "supports_grammar_overlap": EAGLES | {"STANDALONE", "DFLASH", "DSPARK"},
    "has_draft_kv": set(EXISTING) - {"NGRAM"},
    "carries_draft_hidden_states": EAGLES,
    "need_topk": EAGLES | {"STANDALONE"},
}
NEW_ANSWERS = {
    "is_dfly": set(),
    "is_linear_chain_target_verify": {"DSPARK"},
}
DFLY_TRUE = {
    "is_some",
    "is_speculative",
    "is_dfly",
    "is_linear_chain_target_verify",
}
DFLY_FALSE = {
    "is_none",
    "is_eagle",
    "is_eagle3",
    "is_frozen_kv_mtp",
    "is_dflash",
    "is_uno",
    "is_dspark",
    "is_dflash_family",
    "is_standalone",
    "is_ngram",
    "supports_target_verify_for_draft",
    "supports_prefill_shared_read_done",
    "supports_ragged_verify",
    "supports_grammar_overlap",
    "has_draft_kv",
    "carries_draft_hidden_states",
    "need_topk",
}
PLUGIN_METHODS_TRUE = {"is_some", "is_speculative", "has_draft_kv"}


def answer(algorithm, capability):
    """The capability's answer, or None when the method does not exist yet."""
    method = getattr(algorithm, capability, None)
    return None if method is None else method()


class TestExistingAlgorithms(CustomTestCase):
    def test_existing_answers_are_unchanged(self):
        for capability, true_names in EXISTING_ANSWERS.items():
            for name in EXISTING:
                with self.subTest(capability=capability, algorithm=name):
                    self.assertIs(
                        answer(SpeculativeAlgorithm[name], capability),
                        name in true_names,
                    )

    def test_new_predicates_on_existing_algorithms(self):
        for capability, true_names in NEW_ANSWERS.items():
            for name in EXISTING:
                with self.subTest(capability=capability, algorithm=name):
                    self.assertIs(
                        answer(SpeculativeAlgorithm[name], capability),
                        name in true_names,
                    )

    def test_plugin_defaults(self):
        plugin = CustomSpecAlgo("PLUGIN", lambda server_args: object)
        capabilities = set(EXISTING_ANSWERS) | set(NEW_ANSWERS)
        # CustomSpecAlgo does not implement these two.
        capabilities -= {"carries_draft_hidden_states", "need_topk"}
        for capability in sorted(capabilities):
            with self.subTest(capability=capability):
                self.assertIs(
                    answer(plugin, capability), capability in PLUGIN_METHODS_TRUE
                )


class DFlyTestCase(CustomTestCase):
    def dfly(self) -> SpeculativeAlgorithm:
        self.assertIn("DFLY", SpeculativeAlgorithm.__members__)
        return SpeculativeAlgorithm.from_string("dfly")


class TestDflyIdentity(DFlyTestCase):
    def test_capability_answers(self):
        algorithm = self.dfly()
        for capability in sorted(DFLY_TRUE | DFLY_FALSE):
            with self.subTest(capability=capability):
                self.assertIs(answer(algorithm, capability), capability in DFLY_TRUE)

    def test_target_verify_rows_and_no_disaggregated_draft_input(self):
        algorithm = self.dfly()
        self.assertEqual(
            algorithm.get_num_tokens_per_req_for_target_verify(
                6, is_draft_worker=False
            ),
            6,
        )
        self.assertIsNone(algorithm.build_disagg_draft_input(None, None, None))

    def test_creates_the_dfly_worker(self):
        algorithm = self.dfly()
        worker_module = SimpleNamespace(DFlyWorker=type("DFlyWorker", (), {}))
        with mock.patch.dict(sys.modules, {WORKER_MODULE: worker_module}):
            worker = algorithm.create_worker(ServerArgs(model_path="dummy"))
        self.assertIs(worker, worker_module.DFlyWorker)

    def test_server_args_are_handled_by_its_own_hook(self):
        algorithm = self.dfly()
        server_args = ServerArgs(model_path="dummy")
        hook = "sglang.srt.arg_groups.speculative_hook."
        with mock.patch(hook + "_handle_dfly", create=True) as handle_dfly:
            with mock.patch(hook + "_handle_dspark") as handle_dspark:
                algorithm.handle_server_args(server_args)
        handle_dfly.assert_called_once_with(server_args)
        handle_dspark.assert_not_called()


class TestDflyTargetConsumers(DFlyTestCase):
    """Shared sites that must treat DFLY's target like a linear-chain verify."""

    def test_dummy_verify_input_captures_target_hidden(self):
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput

        algorithm = self.dfly()
        spec = SimpleNamespace(speculative_num_draft_tokens=6)
        with mock.patch.object(spec_info, "get_spec_config", lambda: spec):
            verify_input = spec_info.create_dummy_verify_input(
                algorithm, None, 6, is_draft_worker=False
            )
        self.assertIsInstance(verify_input, DFlashVerifyInput)
        self.assertEqual(verify_input.draft_token_num, 6)
        self.assertEqual(verify_input.capture_hidden_mode, CaptureHiddenMode.FULL)

    def test_decode_preparation_reserves_the_verify_block(self):
        algorithm = self.dfly()
        batch = mock.MagicMock()
        batch.spec_algorithm = algorithm
        no_lazy_mamba = SimpleNamespace(
            mamba=SimpleNamespace(enable_mamba_extra_buffer_lazy=False)
        )
        with mock.patch.object(spec_utils, "get_exec", lambda: no_lazy_mamba):
            spec_utils.spec_prepare_for_decode(batch)
        batch.spec_info.prepare_for_decode.assert_called_once_with(batch)

    def test_hidden_states_are_not_relayed_through_the_future_map(self):
        self.dfly()
        spec = SimpleNamespace(
            speculative_algorithm="DFLY", enable_multi_layer_eagle=False
        )
        with mock.patch.object(spec_utils, "get_spec", lambda: spec):
            self.assertFalse(spec_utils.spec_need_hidden_states())

    def test_sampling_mask_follows_the_eager_accept(self):
        algorithm = self.dfly()
        req = SimpleNamespace(sampling_params=SimpleNamespace(min_p=0.0, top_k=5))
        self.assertIsNone(validate_spec_sampling_mask_request(req, algorithm))
        req.sampling_params.min_p = 0.1
        self.assertIn("min_p", validate_spec_sampling_mask_request(req, algorithm))


def defined_names(path: Path) -> set:
    """Dotted names of the classes and functions a source file defines."""
    names = set()

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(
                child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                names.add(prefix + child.name)
                visit(child, prefix + child.name + ".")
            else:
                visit(child, prefix)

    visit(ast.parse(path.read_text(encoding="utf-8")), "")
    return names


class TestSourceSiteLedger(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        cls.entries = cls.ledger["sites"] + cls.ledger["allowlists"]

    def test_every_entry_has_one_decision_that_matches_its_category(self):
        identities = set()
        for entry in self.entries:
            identity = (
                entry["path"],
                entry["symbol"],
                entry["occurrence"],
                entry["expression"],
            )
            with self.subTest(site=identity):
                self.assertNotIn(identity, identities)
                identities.add(identity)
                self.assertIn(entry["category"], self.ledger["categories"])
                self.assertIn(entry["covering_test"], self.ledger["tests"])
                self.assertTrue(entry["reason"])
                changed = not entry["new_condition"].startswith("no_change")
                self.assertEqual(
                    changed, entry["category"] == "shared_target_verification"
                )
                if changed:
                    self.assertTrue(entry["owner"])

    def test_every_category_is_used(self):
        used = {entry["category"] for entry in self.entries}
        self.assertEqual(used, set(self.ledger["categories"]))

    def test_broadened_sites_still_exist(self):
        for entry in self.entries:
            if entry["category"] != "shared_target_verification":
                continue
            with self.subTest(path=entry["path"], symbol=entry["symbol"]):
                self.assertIn(
                    entry["symbol"], defined_names(REPO_ROOT / entry["path"])
                )


if __name__ == "__main__":
    unittest.main()
