# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow presets and the registry: presets are data with roles, settings and operation bounds;
role names accept the aliases other documents use; a taken id or alias is refused. The runner loop
itself is a system-tier test (``tests/system``)."""

import unittest

from harness_cv_support import MINING_DEFT, mining_workflows

from khai.core.cv.schema import canonical_role
from khai.core.cv.vocab import ROLE_ALIASES, Answerer, Slot
from khai.harness.cv.registries.workflows import (
    WorkflowRegistry,
    default_workflows,
    load_workflow,
)
from khai.harness.cv.runner.gears import StepPlan


class WorkflowPresetTests(unittest.TestCase):
    def test_presets_are_data_with_roles_settings_and_operation_bounds(self):
        workflows = default_workflows()
        self.assertEqual(
            workflows.ids(), ["compress", "deft", "deft_mining", "evaluate", "hpo", "quantize", "train"]
        )
        self.assertEqual(workflows.get("evaluation").id, "evaluate")
        # Derived from its steps
        self.assertEqual(workflows.get("train").dataset_roles, ("proxy", "training"))
        # baseline evaluate once; per round augment, generate, auto_label, verify, train, evaluate
        # (a round analyzes the kept checkpoint's evaluation: no predict)
        self.assertEqual(workflows.get("deft").model_operations({"iterations": 2}), 13)
        self.assertEqual(
            mining_workflows().get(MINING_DEFT["id"]).model_operations({"iterations": 2}), 7
        )
        compress = workflows.get("compress")  # one loop: gate, baseline, rounds and final, no stages
        self.assertEqual([s["step"] for s in compress.gate], ["fit"])
        self.assertEqual(
            [s["step"] for s in compress.final], ["distill", "fit", "export", "compile", "student_eval"]
        )
        self.assertEqual(workflows.get("train").model_operations({}), 3)

    def test_every_deft_round_trains_the_starting_weights_not_the_kept_checkpoint(self):
        """Each round re-trains the revision's starting weights (the ``start`` slot, which no step replaces)
        on every sample selected so far; the kept checkpoint still feeds the gap analysis and mining."""
        for workflow in (default_workflows().get("deft"), default_workflows().get("deft_mining")):
            train = [step for step in workflow.round if step["step"] == "train"]
            self.assertEqual([step.get("of") for step in train], ["start"], workflow.id)
            self.assertEqual(train[0]["data"], "selection", workflow.id)
        plan = StepPlan(None, None, checkpoint={"id": "base"}, datasets={}, kpi=None, scoring=None,
                        snapshots={}, answerer=Answerer.POLICY, defaults=None, part="round")
        plan.give(Slot.CHECKPOINT, "i1_best", "checkpoint")
        self.assertEqual(plan.slots[Slot.START], {"id": "base"})
        self.assertNotEqual(plan.slots[Slot.CHECKPOINT], {"id": "base"})

    def test_roles_accept_the_names_other_documents_use(self):
        self.assertEqual(canonical_role("validation"), "proxy")
        self.assertEqual(canonical_role("proxy_kpi"), "proxy")
        self.assertEqual(canonical_role("test"), "benchmark")
        self.assertEqual(canonical_role("mining"), "mining_pool")
        self.assertEqual(canonical_role("calib"), "calibration")
        self.assertTrue(
            set(ROLE_ALIASES.values()) <= {"proxy", "mining_pool", "benchmark", "training", "calibration"}
        )
        with self.assertRaises(ValueError):
            canonical_role("holdout")


class WorkflowRegistryTests(unittest.TestCase):
    CONFIG = (
        "id: {id}\nversion: 1\ntitle: T\ndescription: D\naliases: [{alias}]\n"
        "baseline: [{{step: evaluate, id: baseline, stop_at_kpi: false}}]\n"
        "round: [{{step: evaluate, id: again, stop_at_kpi: false}}]\nrounds: 1\n"
    )

    def workflow(self, key, alias):
        return load_workflow(self.CONFIG.format(id=key, alias=alias))

    def test_a_taken_id_or_alias_is_refused_and_nothing_is_added(self):
        registry = WorkflowRegistry([self.workflow("first", "again")])
        for key, alias in (("second", "again"), ("second", "first"), ("again", "other")):
            with self.assertRaises(ValueError):
                registry.register(self.workflow(key, alias))
        self.assertEqual((registry.ids(), registry.get("again").id), (["first"], "first"))


if __name__ == "__main__":
    unittest.main()
