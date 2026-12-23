# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow presets and the registry: presets are data with roles, settings and operation bounds;
role names accept the aliases other documents use; a taken id or alias is refused; a workflow is
listed only when every step type it uses is offered, and says which gears it needs. The runner
loop itself is a system-tier test (``tests/system``)."""

import unittest

from describe_fixtures import documents as fixture_documents

from khai.core.cv.schema import canonical_role
from khai.core.cv.vocab import ROLE_ALIASES, Answerer, Slot
from khai.core.cv.workflows.declarations import installed
from khai.core.cv.workflows.definitions import incomplete_workflows, workflow_names
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.registries.workflows import (
    WorkflowRegistry,
    default_workflows,
    load_workflow,
)
from khai.harness.cv.runner.steps.plan import StepPlan


class WorkflowPresetTests(unittest.TestCase):
    def test_presets_are_data_with_roles_settings_and_operation_bounds(self):
        workflows = default_workflows()
        self.assertEqual(
            workflows.ids(), ["compress", "deft", "deft_mining", "evaluate", "hpo", "quantize", "train"]
        )
        self.assertEqual(workflows.get("evaluation").id, "evaluate")
        # Derived from its steps
        self.assertEqual(workflows.get("train").dataset_roles, ("proxy", "training"))
        compress = workflows.get("compress")  # one loop: gate, baseline, rounds and final, no stages
        self.assertEqual([s["step"] for s in compress.gate], ["fit"])
        self.assertEqual(
            [s["step"] for s in compress.final], ["distill", "fit", "export", "compile", "student_eval"]
        )

    def test_every_deft_round_trains_the_starting_weights_not_the_kept_checkpoint(self):
        """Each round re-trains the revision's starting weights (the ``start`` slot, which no step replaces)
        on every sample selected so far; the kept checkpoint still feeds the gap analysis and mining."""
        for workflow in (default_workflows().get("deft"), default_workflows().get("deft_mining")):
            train = [step for step in workflow.round if step["step"] == "train"]
            self.assertEqual([step.get("of") for step in train], ["start"], workflow.id)
            self.assertEqual(train[0]["data"], "selection", workflow.id)
        plan = StepPlan(
            None, None, checkpoint={"id": "base"}, datasets={}, kpi=None, scoring=None,
            snapshots={}, answerer=Answerer.POLICY, defaults=None, part="round",
        )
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


class WorkflowAvailabilityTests(unittest.TestCase):
    """``default_workflows(offers)``: a predefined workflow one of whose steps spends an operation
    no configured image offers is not listed, and the registry's ``unavailable`` records the
    reason. While a configured image lacks its describe document every workflow stays listed —
    planning then refuses the request with ``undescribed_image``."""

    @staticmethod
    def _offers(*operations, keys=("img",)):
        documents = {
            key: {
                "operations": dict.fromkeys((*operations, "probe", "snapshot", "check_disjoint"), 1)
            }
            for key in keys
        }
        return Offers.from_documents(documents, ImageRouting(keys[0], tuple(keys), {}))

    def test_a_workflow_with_a_missing_step_is_not_listed_and_the_reason_is(self):
        registry = default_workflows(self._offers("evaluate", "train", "predict"))
        self.assertEqual(registry.ids(), ["deft_mining", "evaluate", "hpo", "train"])
        self.assertEqual(sorted(registry.unavailable()), ["compress", "deft", "quantize"])
        self.assertEqual(
            registry.unavailable()["deft"],
            "Workflow deft needs augment (augment), auto_label (pseudo_label), generate (generate),"
            " verify (verify), which no configured image offers",
        )
        self.assertIn("export (export)", registry.unavailable()["quantize"])

    def test_the_operations_of_every_image_count(self):
        offers = self._offers("evaluate", "train")
        self.assertEqual(
            default_workflows(offers).ids(), ["deft_mining", "evaluate", "hpo", "train"]
        )
        split = Offers.from_documents(
            {
                "a": {
                    "operations": dict.fromkeys(
                        ("evaluate", "train", "probe", "snapshot", "check_disjoint"), 1
                    )
                },
                "b": {"operations": {"predict": 1}},
            },
            ImageRouting("a", ("a", "b"), {}),
        )
        registry = default_workflows(split)
        self.assertIn("deft_mining", registry.ids())
        self.assertNotIn("deft_mining", registry.unavailable())

    def test_an_undescribed_image_keeps_every_workflow_listed(self):
        offers = Offers.from_documents(
            {"img": {"operations": {"evaluate": 1}}}, ImageRouting("img", ("img", "other"), {})
        )
        registry = default_workflows(offers)
        self.assertEqual(
            registry.ids(),
            ["compress", "deft", "deft_mining", "evaluate", "hpo", "quantize", "train"],
        )
        self.assertEqual(registry.unavailable(), {})


ALL_IMAGES = ("pytorch", "data_services", "deploy", "automl")
UNDECLARED = "a step type no image declares"


class WorkflowGearsTests(unittest.TestCase):
    """A workflow may use step types of other repos. With the shipped images' real describe
    documents: ``deft_mining`` (the data gear's steps and the model's base steps, which are part
    of no gear) and ``compress`` (the model gear's steps, declared by two images) are listed only
    when every step type they use is offered, and each says which gears it needs."""

    @staticmethod
    def _offers(*images):
        documents = {image: fixture_documents()[image] for image in images}
        return Offers.from_documents(documents, ImageRouting(images[0], tuple(images), {}))

    def _registry(self, *images):
        """The workflow registry of a site configured with ``images`` only (its declarations
        installed as ``load_site`` installs them)."""
        offers = self._offers(*images)
        with installed(offers.declarations()):
            return default_workflows(offers)

    def _owners(self, workflow):
        """``(gear, image)`` of every step type ``workflow`` uses, from the four documents."""
        declared = self._offers(*ALL_IMAGES).step_types()
        used = {step["step"] for step in default_workflows().get(workflow).steps()}
        return {(declared[name]["gear"], declared[name]["image"]) for name in used}

    def test_locations_require_all_staging_services_even_when_model_steps_are_offered(self):
        registry = self._registry("pytorch")
        for name in ("evaluate", "train"):
            self.assertNotIn(name, registry.ids())
            reason = registry.unavailable()[name]
            for service in ("probe", "snapshot", "check_disjoint"):
                self.assertIn(service, reason)
        self.assertIn("train", self._registry("pytorch", "data_services").ids())

    def test_a_workflow_names_the_gears_of_its_step_types_base_steps_excluded(self):
        registry = default_workflows()  # the four documents' declarations, no image filter
        gears = {key: registry.describe(key)["gears"] for key in registry.ids()}
        self.assertEqual(
            gears,
            {"compress": ["model_gear"], "deft": ["data_gear"], "deft_mining": ["data_gear"],
             "evaluate": [], "hpo": ["hpo_gear"], "quantize": ["model_gear"], "train": []},
        )

    def test_deft_mining_needs_the_data_gear_and_the_models_base_steps(self):
        self.assertEqual(self._owners("deft_mining"),
                         {("data_gear", "data_services"), (None, "pytorch")})
        self.assertIn("deft_mining", self._registry(*ALL_IMAGES).ids())
        without_pytorch = self._registry("data_services", "deploy")
        self.assertEqual(without_pytorch.ids(), [])
        self.assertEqual(
            without_pytorch.unavailable()["deft_mining"],
            f"Workflow deft_mining needs evaluate ({UNDECLARED}), keep_best ({UNDECLARED}),"
            f" train ({UNDECLARED}), which no configured image offers",
        )

    def test_compress_needs_both_images_of_the_model_gear(self):
        # the model gear's steps of its two images, and the model's base step export
        self.assertEqual(self._owners("compress"),
                         {("model_gear", "pytorch"), ("model_gear", "deploy"), (None, "pytorch")})
        without_deploy = self._registry("pytorch", "data_services")
        self.assertEqual(without_deploy.ids(), ["deft_mining", "evaluate", "quantize", "train"])
        self.assertEqual(
            without_deploy.unavailable()["compress"],
            f"Workflow compress needs compile ({UNDECLARED}), measure_students ({UNDECLARED}),"
            f" student_eval ({UNDECLARED}), which no configured image offers",
        )

    def test_with_both_images_every_step_type_of_compress_is_declared(self):
        offers = self._offers("pytorch", "deploy")
        with installed(offers.declarations()):
            self.assertEqual(incomplete_workflows(), {})
            unavailable = default_workflows(offers).unavailable()
            self.assertIn("search_student (nas)", unavailable["compress"])
            self.assertIn("dataset staging (check_disjoint, probe, snapshot)", unavailable["compress"])

    def test_a_workflow_with_an_undeclared_step_type_is_not_a_request_name(self):
        offers = self._offers("pytorch", "data_services")
        with installed(offers.declarations()):
            self.assertEqual(incomplete_workflows(),
                             {"compress": ("compile", "measure_students", "student_eval")})
            self.assertNotIn("compress", workflow_names())
            self.assertIn("deft_mining", workflow_names())

    def test_an_undeclared_step_type_is_missing_for_the_offers(self):
        offers = self._offers("pytorch", "data_services")
        gear = fixture_documents()["pytorch"]["capabilities"]["gears"]["model_gear"]
        with installed(offers.declarations()):
            self.assertEqual(
                tuple(offers.unoffered(gear["workflows"]["compress"])),
                ("compile", "measure_students", "search_student", "student_eval"),
            )


if __name__ == "__main__":
    unittest.main()
