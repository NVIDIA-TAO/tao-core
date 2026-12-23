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

    def test_a_round_only_step_is_refused_outside_a_round(self):
        """``route`` and ``mine`` declare ``sections: [round]`` — the settings Job their layouts emit
        needs the iteration's ``round`` (minimum 1), which a gate, baseline or final step never has."""
        head = "id: x\nversion: 1\ntitle: X\ndescription: x\nbaseline: []\nround: []\nfinal: []\nrounds: 0\n"
        for step, part in (("route", "final"), ("route", "baseline"), ("mine", "final")):
            with self.subTest(step=step, part=part), self.assertRaisesRegex(
                    ValueError, rf"{step} belongs in \['round'\], not {part}"):
                load_workflow(head + f"{part}: [{{step: {step}}}]")

    def test_a_composed_round_holds_the_mining_chain(self):
        """A one-round workflow's ``round`` resolves predict → analyze → route → mine (the step types'
        ``needs`` chain) with the described gears installed."""
        workflow = load_workflow(
            "id: x\nversion: 1\ntitle: X\ndescription: x\nbaseline: []\nfinal: []\n"
            "round: [{step: predict}, {step: analyze}, {step: route}, {step: mine}]\nrounds: 1\n"
        )
        self.assertEqual(workflow.id, "x")

    def test_mining_methods_are_not_a_workflow_selection_policy_setting(self):
        workflow = default_workflows().get("deft")
        self.assertNotIn("selection_policy", workflow.settings)
        self.assertIn("embedding_space", workflow.settings)


if __name__ == "__main__":
    unittest.main()
