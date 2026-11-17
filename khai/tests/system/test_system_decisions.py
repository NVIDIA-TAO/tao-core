# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every decision point is a contract with a coded default across all gears (needs every rules
package)."""
import unittest

from khai.harness.cv.runner.gears.data_gear.decisions import ITERATION_SETTINGS

from khai.core.cv.schema import DECISION_POINTS
from khai.core.cv.vocab import DecisionPoint
from khai.harness.cv.runner import gears


class DecisionContractTests(unittest.TestCase):
    def test_every_decision_point_is_a_contract_with_a_coded_default(self):
        self.assertEqual(set(DECISION_POINTS), set(DecisionPoint))
        # every khai.core point, plus the harness's own iteration settings
        self.assertEqual(set(gears.defaults()), set(DecisionPoint) | {ITERATION_SETTINGS})
        DECISION_POINTS["pareto_pick"].check(
            {"schema_version": 1, "chosen": "good", "rationale": "fastest that holds"}
        )
        with self.assertRaises(ValueError):
            DECISION_POINTS["students"].check({"schema_version": 1, "students": []})
