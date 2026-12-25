"""Unit tests for srt/speculative/dfly_components/dfly_routes.py"""

import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.cpu_experts.draft_resident import top_n_resident_set
from sglang.srt.speculative.dfly_components.dfly_routes import (
    draft_input_rows,
    read_draft_inputs,
    record_draft_inputs,
    record_draft_routes,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NUM_LAYERS = 3


class DoublingExperts:
    def apply(self, x, expert_ids, weights):
        return x * 2


def make_draft() -> SimpleNamespace:
    return SimpleNamespace(
        layers=[
            SimpleNamespace(ffn=SimpleNamespace(routed_experts=DoublingExperts()))
            for _ in range(NUM_LAYERS)
        ]
    )


class TestRecordDraftRoutes(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = os.path.join(directory.name, "routes.jsonl")
        self.draft = make_draft()
        record_draft_routes(self.draft, self.path)

    def apply(self, layer: int, expert_ids: list[list[int]]) -> torch.Tensor:
        ids = torch.tensor(expert_ids)
        x = torch.ones((len(expert_ids), 4))
        experts = self.draft.layers[layer].ffn.routed_experts
        return experts.apply(x, ids, torch.ones(ids.shape))

    def recorded(self) -> list[dict]:
        with open(self.path) as lines:
            return [json.loads(line) for line in lines]

    def test_each_call_appends_its_layer_and_expert_ids(self):
        self.apply(0, [[5, 1, 7], [1, 5, 2]])
        self.apply(2, [[9, 8, 7]])
        self.apply(0, [[3, 3, 3]])

        self.assertEqual(
            self.recorded(),
            [
                {"layer": 0, "ids": [[5, 1, 7], [1, 5, 2]]},
                {"layer": 2, "ids": [[9, 8, 7]]},
                {"layer": 0, "ids": [[3, 3, 3]]},
            ],
        )

    def test_a_recorded_call_returns_what_the_experts_return(self):
        out = self.apply(1, [[5, 1, 7], [1, 5, 2]])

        self.assertTrue(torch.equal(out, torch.full((2, 4), 2.0)))

    def test_the_resident_set_reader_ranks_a_recorded_file(self):
        self.apply(0, [[5, 1, 7], [1, 5, 2]])
        self.apply(0, [[5, 9, 9]])
        self.apply(1, [[4, 4, 6]])

        with open(self.path) as lines:
            stages = top_n_resident_set(lines, 2)

        self.assertEqual(stages, {0: [5, 1], 1: [4, 6]})


class TestRecordDraftInputs(CustomTestCase):
    HIDDEN = 8

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = os.path.join(directory.name, "inputs")
        self.draft = make_draft()
        record_draft_inputs(self.draft, self.directory)

    def apply(self, layer: int, x: torch.Tensor, expert_ids: list[list[int]]) -> torch.Tensor:
        ids = torch.tensor(expert_ids)
        experts = self.draft.layers[layer].ffn.routed_experts
        return experts.apply(x, ids, torch.ones(ids.shape))

    def rows(self, count: int, start: float) -> torch.Tensor:
        values = torch.arange(count * self.HIDDEN, dtype=torch.float32) * 0.25 + start
        return values.reshape(count, self.HIDDEN).to(torch.bfloat16)

    def test_a_layer_reads_back_its_calls_rows_and_ids_in_order(self):
        first, second = self.rows(2, 1.0), self.rows(1, -3.0)
        self.apply(1, first, [[5, 1, 7], [1, 5, 2]])
        self.apply(0, self.rows(1, 9.0), [[0, 0, 0]])
        self.apply(1, second, [[9, 8, 7]])

        rows, ids = read_draft_inputs(self.directory, 1)

        self.assertEqual(rows.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(rows, torch.cat([first, second])))
        self.assertEqual(ids.tolist(), [[5, 1, 7], [1, 5, 2], [9, 8, 7]])

    def test_a_layer_that_was_never_called_reads_back_empty(self):
        self.apply(0, self.rows(1, 0.0), [[1, 2, 3]])

        rows, ids = read_draft_inputs(self.directory, 2)

        self.assertEqual((tuple(rows.shape), tuple(ids.shape)), ((0, self.HIDDEN), (0, 3)))

    def test_a_recorded_call_returns_what_the_experts_return(self):
        x = self.rows(2, 1.0)

        out = self.apply(1, x, [[5, 1, 7], [1, 5, 2]])

        self.assertTrue(torch.equal(out, x * 2))

    def test_the_row_count_is_read_without_loading_the_rows(self):
        self.assertEqual(draft_input_rows(self.directory, 1), 0)

        self.apply(1, self.rows(2, 1.0), [[5, 1, 7], [1, 5, 2]])
        self.apply(1, self.rows(1, 1.0), [[5, 1, 7]])

        self.assertEqual((draft_input_rows(self.directory, 1), draft_input_rows(self.directory, 0)), (3, 0))

    def test_reading_a_directory_nothing_was_recorded_in_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no draft inputs"):
            read_draft_inputs(self.directory, 0)



if __name__ == "__main__":
    unittest.main()
