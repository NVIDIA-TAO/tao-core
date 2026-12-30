# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The planner's loop ports (``khai.harness.cv.planner``): the model catalog over the site's bindings,
input determination with the filled values listed, and teacher selection with its checks."""

import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from cv_plan_support import default_models
from harness_support import checkpoint, dataset_folder

from khai.core.cv.request import normalize
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError, NotFoundError
from khai.harness.cv.context import CvContext
from khai.harness.cv.planner.feasibility import checkpoint_issues, request_checkpoint
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.planner.model_selection import TeacherSelection
from khai.harness.cv.registries.bindings import BindingCatalog

TASK = "segmentation.referring.v1"
MODEL, BINDING = "mask-grounding-dino", "pas-cpu"


def pas_request(root):
    """The CV request as a user writes it: folders with prepared data and the referring task."""
    return {
        "schema_version": 1,
        "workflow": "deft_mining",
        "deft_mining": {"iterations": 3},
        "methods": {"mining": {"name": "knn_embedding", "params": {"top_k": 4, "max_samples": 1}}},
        "task": TASK,
        "model": {"candidates": [MODEL]},
        "data": {role: dataset_folder(root / "data", role) for role in ("proxy", "mining_pool", "benchmark")},
        "kpi": {"objectives": [{"metric": "mean_expression_iou", "target": 0.99}]},
        "budget": {"gpu_hours": 4, "wall_clock_s": 3600},
    }


class PortsCase(unittest.TestCase):
    """A site with one model that has a checkpoint to start from; the request names data under root."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        binding = {"id": BINDING, "model": MODEL, "checkpoint": checkpoint("m")}
        self.context = CvContext(BindingCatalog(default_models(), [binding]))
        self.partial = pas_request(root)
        self.request = normalize(self.partial)

    def tearDown(self):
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
        partial = {**self.partial, "methods": {"mining": {"name": "no_such_method"}}}
        with self.assertRaises(KhaiError) as raised:
            RequestInputDetermination(self.context).complete(partial)
        issues = raised.exception.info.details["issues"]
        self.assertEqual([issue["code"] for issue in issues], [ErrorCode.UNKNOWN_METHOD])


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

    def with_checkpoint(self, location):
        return {**self.request, "model": {**self.request["model"], "checkpoint": location}}

    def test_a_request_checkpoint_from_a_model_source_is_not_supported_yet(self):
        for location in ("hf://nvidia/x", "ngc://nvidia/x:1", "s3://bucket/model.pth"):
            with self.subTest(location=location):
                self.assertEqual(
                    self.codes(TeacherSelection(self.context).task_issues(self.with_checkpoint(location))),
                    [(ErrorCode.NOT_IMPLEMENTED, ["model", "checkpoint"])],
                )

    def test_a_request_may_start_from_its_own_checkpoint_file(self):
        own = Path(self.temporary.name) / "trained.model"
        own.write_bytes(b"trained weights")
        for location in (str(own), own.as_uri()):
            with self.subTest(location=location):
                request = self.with_checkpoint(location)
                self.assertEqual(TeacherSelection(self.context).task_issues(request), [])

    def test_a_request_checkpoint_must_be_a_nonempty_file_at_an_absolute_path(self):
        root = Path(self.temporary.name)
        (root / "empty.model").touch()
        for location in (
            "trained.model",  # relative
            "file://host/trained.model",  # a file URI on another machine
            str(root / "missing.model"),
            str(root / "empty.model"),
            str(root),  # a folder
        ):
            with self.subTest(location=location):
                self.assertEqual(
                    self.codes(TeacherSelection(self.context).task_issues(self.with_checkpoint(location))),
                    [(ErrorCode.INVALID_CHECKPOINT, ["model", "checkpoint"])],
                )

    def test_a_checkpoint_is_one_models_so_a_request_several_models_serve_cannot_name_one(self):
        own = Path(self.temporary.name) / "trained.model"
        own.write_bytes(b"trained weights")
        host = self.context.host(BINDING)

        self.assertEqual(checkpoint_issues(str(own), [host]), [])
        self.assertEqual(
            self.codes(checkpoint_issues(str(own), [host, host])),
            [(ErrorCode.INVALID_CHECKPOINT, ["model", "checkpoint"])],
        )

    def test_the_request_checkpoint_is_pinned_by_its_sha256(self):
        own = Path(self.temporary.name) / "trained.model"
        own.write_bytes(b"trained weights")
        expected = {
            "uri": own.as_uri(),
            "sha256": hashlib.sha256(b"trained weights").hexdigest(),
            "schema": "model-checkpoint",
        }

        self.assertEqual(request_checkpoint(self.with_checkpoint(str(own))), expected)
        self.assertEqual(request_checkpoint(self.with_checkpoint(own.as_uri())), expected)
        self.assertIsNone(request_checkpoint(self.request))
        own.write_bytes(b"retrained weights")  # a changed file is hashed again
        self.assertEqual(
            request_checkpoint(self.with_checkpoint(str(own)))["sha256"],
            hashlib.sha256(b"retrained weights").hexdigest(),
        )
        with self.assertRaises(KhaiError) as missing:
            request_checkpoint(self.with_checkpoint(str(own.with_name("missing.model"))))
        self.assertEqual(missing.exception.code, ErrorCode.INVALID_CHECKPOINT)


if __name__ == "__main__":
    unittest.main()
