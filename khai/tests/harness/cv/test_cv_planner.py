# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The planner's loop ports (``khai.harness.cv.planner``): the model catalog over the site's bindings,
input determination with the filled values listed, and teacher selection with its checks."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from harness_cv_support import (
    BINDING,
    MODEL,
    binding_config,
    fake_mgd_datasets,
    mgd_fixture,
    pas_request,
)

from khai.core.cv.request import normalize
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError, NotFoundError
from khai.harness.cv.context import CvContext
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.planner.model_selection import TeacherSelection
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.runner import default_models

TASK = "segmentation.referring.v1"


class PortsCase(unittest.TestCase):
    """The site's PAS binding (the fake MGD pack) with its starting checkpoint; the request names data
    under root."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.fixture, binding, inputs = mgd_fixture(root, datasets=fake_mgd_datasets)
        config = binding_config(
            binding, id=BINDING, name="PAS fixture", simulation=True, checkpoint=inputs["checkpoint"]
        )
        self.context = CvContext(BindingCatalog(default_models(), [config]))
        self.partial = pas_request(root)["payload"]
        self.request = normalize(self.partial)

    def tearDown(self):
        self.fixture.close()
        self.temporary.cleanup()

    def codes(self, issues):
        return [(issue["code"], issue.get("path")) for issue in issues]


class CatalogTests(PortsCase):
    def test_the_catalog_is_the_sites_bindings_with_their_task_metrics(self):
        catalog = CvModelCatalog(self.context)
        self.assertTrue(catalog.has(BINDING))
        self.assertEqual(catalog.get(BINDING).binding.model, MODEL)
        self.assertEqual([host.id for host in catalog.for_profile(TASK)], [BINDING])
        self.assertEqual([row["id"] for row in catalog.summaries(TASK)], [BINDING])
        self.assertEqual(catalog.summaries("segmentation.semantic.v1"), [])
        self.assertEqual(catalog.metrics(TASK)["mean_expression_iou"], "maximize")
        self.assertIsNone(catalog.metrics("no.such.task"))
        with self.assertRaises(NotFoundError) as raised:
            catalog.get("unknown")
        self.assertEqual(raised.exception.code, ErrorCode.UNKNOWN_MODEL)


class InputDeterminationTests(PortsCase):
    def test_a_partial_request_is_completed_and_every_filled_value_is_listed(self):
        completion = RequestInputDetermination(self.context).complete(self.partial)
        self.assertEqual(completion.request["kpi"]["objectives"][0]["direction"], "maximize")
        filled = {line.split(" = ")[0] for line in completion.applied}
        self.assertTrue(all(line.endswith("(default)") for line in completion.applied))
        self.assertIn("kpi.objectives[0].direction", filled)  # from the task profile
        self.assertFalse({path.split(".")[0] for path in filled} & {"workflow", "model", "budget"})
        self.assertFalse([path for path in filled if path.startswith("data.")])  # given as locations

    def test_a_request_that_cannot_be_planned_names_its_issues(self):
        partial = {**self.partial, "deft_mining": {"iterations": 3}}  # no selection_policy
        with self.assertRaises(KhaiError) as raised:
            RequestInputDetermination(self.context).complete(partial)
        issues = raised.exception.info.details["issues"]
        self.assertEqual([issue["code"] for issue in issues], [ErrorCode.INVALID_SETTINGS])


class TeacherSelectionTests(PortsCase):
    def test_the_first_teacher_is_the_best_serving_binding(self):
        selection = TeacherSelection(self.context)
        self.assertEqual(selection.first_teacher(self.request), BINDING)
        self.assertEqual(
            (selection.teacher_issues(BINDING, self.request), selection.task_issues(self.request)),
            ([], []),
        )
        other = {**self.request, "task": ["segmentation.semantic.v1"]}
        with self.assertRaises(NotFoundError):
            selection.first_teacher(other)
        self.assertEqual(
            self.codes(selection.task_issues(other)), [(ErrorCode.UNKNOWN_MODEL, ["model"])]
        )

    def test_a_teacher_without_a_checkpoint_or_for_another_task_cannot_start(self):
        selection = TeacherSelection(self.context)
        host = self.context.host(BINDING)
        bare = replace(host.binding, spec=replace(host.binding.spec, sources={}))  # no catalog checkpoint
        self.context.bindings._bindings[BINDING] = replace(host, binding=bare, checkpoint=None)
        self.assertEqual(
            self.codes(selection.teacher_issues(BINDING, self.request)),
            [(ErrorCode.INVALID_CHECKPOINT, ["model", "candidates"])],
        )
        other = {**self.request, "task": ["segmentation.semantic.v1"]}
        self.assertIn(
            (ErrorCode.INCOMPATIBLE_OBJECTIVE, ["task"]),
            self.codes(selection.teacher_issues(BINDING, other)),
        )
        self.assertEqual(
            self.codes(selection.teacher_issues("unknown", self.request)),
            [(ErrorCode.UNKNOWN_MODEL, ["model"])],
        )

    def test_a_request_naming_its_own_checkpoint_is_not_supported_yet(self):
        request = {**self.request, "model": {**self.request["model"], "checkpoint": "hf://nvidia/x"}}
        self.assertEqual(
            self.codes(TeacherSelection(self.context).task_issues(request)),
            [(ErrorCode.NOT_IMPLEMENTED, ["model", "checkpoint"])],
        )


if __name__ == "__main__":
    unittest.main()
