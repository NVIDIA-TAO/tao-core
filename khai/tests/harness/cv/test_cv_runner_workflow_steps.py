# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow configuration checks that need no gear package or op stack: configs are validated when
loaded, and mining is the run's methods, not a workflow setting."""

import unittest

from khai.harness.cv.registries.workflows import load_workflow
from khai.harness.cv.runner import default_workflows


class WorkflowDefinitionTests(unittest.TestCase):

    def test_configs_are_checked_when_loaded(self):
        base = (
            "id: x\nversion: 1\ntitle: X\ndescription: x\nsettings: {epochs: {type: integer}}\n"
            "baseline: [{step: evaluate, id: baseline}]\nrounds: 1\n"
        )
        for rounds, message in [
            ("round: [{step: distill}]", "distill"),
            ("round: [{step: train, data: training, lr: 0.1}]", "unknown options"),
            ("round: [{step: train, data: training, epochs: {$setting: steps}}]", "undeclared setting"),
            (
                "round: [{step: mine}]",
                "no earlier step gives",
            ),
            ("round: [{step: predict}, {step: predict}]", "used twice"),
        ]:
            with self.subTest(rounds=rounds), self.assertRaisesRegex(ValueError, message):
                load_workflow(base + rounds)
        self.assertEqual(
            load_workflow(
                base + "round: [{step: train, data: training}, {step: evaluate, of: candidate}]"
            ).dataset_roles,
            ("proxy", "training"),
        )

    def test_mining_is_not_a_workflow_setting(self):
        for workflow in ("deft", "deft_mining"):
            self.assertNotIn("selection_policy", default_workflows().get(workflow).settings)


if __name__ == "__main__":
    unittest.main()
