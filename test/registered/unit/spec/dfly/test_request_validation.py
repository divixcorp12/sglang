"""Which requests a DFLY server refuses."""

import sys
import unittest
from types import SimpleNamespace

from sglang.srt.speculative.dfly_components.dfly_validation import (
    validate_dfly_request,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GRAMMAR_FIELDS = ("json_schema", "regex", "ebnf", "structural_tag")


def _request(*, grammar=None, capture=False, **sampling):
    params = {field: None for field in GRAMMAR_FIELDS} | {"min_p": 0.0} | sampling
    return SimpleNamespace(
        grammar=grammar,
        sampling_params=SimpleNamespace(**params),
        return_hidden_states_mode=SimpleNamespace(need_capture=lambda: capture),
    )


class TestDFlyRequestValidation(CustomTestCase):
    def test_plain_request_is_admitted(self):
        self.assertIsNone(validate_dfly_request(_request()))

    def test_every_grammar_form_is_refused(self):
        requests = {field: _request(**{field: "x"}) for field in GRAMMAR_FIELDS}
        requests["compiled"] = _request(grammar=object())
        for name, req in requests.items():
            with self.subTest(name):
                self.assertIn("grammar", validate_dfly_request(req))

    def test_min_p_is_refused(self):
        self.assertIn("min_p", validate_dfly_request(_request(min_p=0.05)))

    def test_hidden_state_return_is_refused(self):
        self.assertIn(
            "return_hidden_states", validate_dfly_request(_request(capture=True))
        )


if __name__ == "__main__":
    sys.exit(unittest.main())
