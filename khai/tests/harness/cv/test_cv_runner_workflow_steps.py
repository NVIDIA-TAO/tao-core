# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow configuration checks that need no gear package or op stack: configs are validated when
loaded and the selection-policy setting is the mining components' own schema."""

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
                "round: [{step: mine, policy: {embedding_space: e, top_k: 1, max_samples: 1, "
                "similarity_threshold: 0.5}}]",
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

    def test_the_selection_policy_schema_is_the_mining_components_own(self):
        self.assertEqual(
            default_workflows().get("deft").settings["selection_policy"]["$type"], "selection_policy"
        )


if __name__ == "__main__":
    unittest.main()
