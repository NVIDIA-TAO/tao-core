# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A draft refuses a workflow whose resolved step methods no configured image offers as built
(``method_not_built``, ``PlanCompiler._refuse_unbuilt`` through ``Offers.unbuilt_methods``):
compress's ``search_student`` resolves ``nas.catalog_variant`` and its ``distill`` steps
``distill.logit_kd``, both registered skeletons (``built: false``). Their Jobs could never
be routed — ``image_for`` takes no image whose method is a skeleton — so the plan fails at
draft or proposal time instead of mid-run."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from harness_session_support import METRIC, ScriptedSite, data, stage_request

from khai.core.errors import ValidationError
from khai.harness.cv.runner.steps.layout import method_defaults
from khai.harness.cv.task import PlanCompiler, PlanHeader

DEPLOYMENT = {"device": "local", "runtime": "ort"}
KPI = {
    "objectives": [{"metric": METRIC, "target": 0.3}],
    "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
}
UNBUILT = {"distill": "distill.logit_kd", "search_student": "nas.catalog_variant"}


def compress() -> dict:
    """A compress TaskSpec with every required field filled (draftable but for its methods)."""
    return stage_request(
        "compress",
        compress={"deployment": DEPLOYMENT},
        deployment=DEPLOYMENT,
        data=data("proxy", "mining_pool"),
        kpi=KPI,
    )


class UnbuiltMethodsTests(unittest.TestCase):
    def setUp(self):
        self._root = tempfile.TemporaryDirectory()
        self.context = ScriptedSite(Path(self._root.name)).context
        self.compiler = PlanCompiler(self.context)

    def tearDown(self):
        self._root.cleanup()

    def _resolved(self) -> dict:
        """The methods table ``method_defaults`` resolves for the bound teacher (what the run's
        Jobs name: the request's choice, the site's, the manifest's, ``default_for``, the
        declaring gear's, ``module_default``)."""
        offers = self.context.planning_offers()
        return method_defaults(
            SimpleNamespace(
                defaults=self.context.defaults,
                choices={},
                binding=self.context.host("pas").binding,
                methods=offers.methods(),
            )
        )

    def test_the_compress_draft_refuses_the_skeleton_methods_it_resolves(self):
        with self.assertRaises(ValidationError) as caught:
            self.compiler.draft(compress())
        error = caught.exception
        self.assertEqual(error.code, "method_not_built")
        self.assertIn("search_student", str(error))
        self.assertIn("nas.catalog_variant", str(error))
        self.assertEqual(dict(error.info.details["steps"]), UNBUILT)

    def test_the_proposal_refuses_the_same(self):
        header = PlanHeader(plan_id="p1", compiled_at="2026-01-01T00:00:00Z")
        with self.assertRaises(ValidationError) as caught:
            self.compiler.compile(compress(), None, header)
        self.assertEqual(caught.exception.code, "method_not_built")
        self.assertEqual(dict(caught.exception.info.details["steps"]), UNBUILT)

    def test_unbuilt_methods_names_each_step_and_method(self):
        """``Offers.unbuilt_methods``: the compress steps whose operation a skeleton serves."""
        offers = self.context.planning_offers()
        workflow = self.context.workflows.get("compress")
        self.assertEqual(offers.unbuilt_methods(workflow.config, self._resolved()), UNBUILT)

    def test_a_workflow_of_built_methods_still_drafts(self):
        offers = self.context.planning_offers()
        workflow = self.context.workflows.get("deft_mining")
        self.assertEqual(offers.unbuilt_methods(workflow.config, self._resolved()), {})
        drafted = self.compiler.draft(
            stage_request(
                "deft_mining",
                data=data("proxy", "mining_pool", "benchmark", "calibration"),
                kpi={"objectives": [{"metric": METRIC, "target": 0.3}]},
                deployment=DEPLOYMENT,
            )
        )
        self.assertTrue(drafted["digest"])


if __name__ == "__main__":
    unittest.main()
