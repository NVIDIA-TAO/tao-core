# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The planner's loop ports (``khai.harness.cv.planner``): the model catalog over the site's bindings,
input determination with the filled values listed, and teacher selection with its checks."""

import copy
import hashlib
import tempfile
import unittest
from unittest import mock
from dataclasses import replace
from pathlib import Path

from harness_cv_support import (
    BINDING,
    MODEL,
    binding_config,
    described_offers,
    fake_mgd_datasets,
    mgd_fixture,
    pas_request,
)

from khai.core.cv.request import normalize
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import KhaiError, NotFoundError
from khai.harness.cv.context import CvContext
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.planner.input_determination import RequestInputDetermination
from khai.harness.cv.planner.model_catalog import CvModelCatalog
from khai.harness.cv.planner.model_selection import TeacherSelection
from khai.harness.cv.planner.requests import validate_request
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
        self.context = CvContext(BindingCatalog(default_models(), [config]), offers=described_offers())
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
        self.assertEqual([row["id"] for row in catalog.summaries(TASK)], [BINDING])
        self.assertEqual(catalog.summaries("segmentation.semantic.v1"), [])
        self.assertEqual(catalog.metrics(TASK)["mean_expression_iou"], "maximize")
        self.assertIsNone(catalog.metrics("no.such.task"))
        with self.assertRaises(NotFoundError) as raised:
            catalog.get("unknown")
        self.assertEqual(raised.exception.code, ErrorCode.UNKNOWN_MODEL)


    def test_a_bindings_default_operations_are_its_models_and_an_unknown_model_is_refused(self):
        """What a binding permits by default is what its model's manifest offers; no list of
        tao-khai stands in for a model no catalog offers: binding it fails ``unknown_model``."""
        host = self.context.bindings[BINDING]
        self.assertEqual(set(host.operations), set(host.binding.spec.operations))
        with self.assertRaises(KhaiError) as raised:
            BindingCatalog(default_models(), [{"id": "other", "model": "no-such-model"}])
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
        partial = {**self.partial, "deft_mining": {"iterations": 0}}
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


class SingleStepOfferTests(unittest.TestCase):
    """``validate_request`` refuses a single-step workflow with a step no configured image offers
    (``Offers.missing`` → ``no_image_for_operation``), before any Job."""

    TASK = "embedding.retrieval.v1"

    @staticmethod
    def document(operations):
        return {
            "operations": {operation: 1 for operation in operations},
            "capabilities": {"models": [], "stacks": {}},
        }

    @staticmethod
    def request(step):
        return {
            "schema_version": 1,
            "workflow": {"step": step, "options": {}},
            "task": SingleStepOfferTests.TASK,
            "model": {"id": "siglip2-pas"},
            "data": {"proxy": "data/proxy"},
            "kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.5}]},
        }

    def context(self, offers):
        return CvContext(BindingCatalog(default_models(), []), offers=offers)

    def test_a_step_no_image_offers_is_an_issue(self):
        offers = Offers.from_documents(
            {"img": self.document(("predict", "train", "evaluate"))},
            ImageRouting("img", ("img",), {}),
        )
        result = validate_request(self.request("export"), self.context(offers))
        self.assertFalse(result["valid"])
        self.assertEqual(result["workflow"], "step_export")
        issue = next(i for i in result["issues"] if i["code"] == "no_image_for_operation")
        self.assertIn("export", issue["message"])

    def test_a_step_an_image_offers_passes_the_check(self):
        offers = Offers.from_documents(
            {"img": self.document(("predict", "train", "evaluate", "export", "infer"))},
            ImageRouting("img", ("img",), {}),
        )
        result = validate_request(self.request("export"), self.context(offers))
        self.assertFalse(
            [i for i in result["issues"] if i["code"] == "no_image_for_operation"]
        )

    def test_no_describe_store_means_no_offer_check(self):
        result = validate_request(self.request("export"), self.context(None))
        self.assertFalse(
            [i for i in result["issues"] if i["code"] == "no_image_for_operation"]
        )

    def test_an_override_of_a_slot_the_models_stack_does_not_publish_is_an_issue(self):
        """A train step's ``overrides`` name only the pack slots the bound model's stack publishes
        (``capabilities.slots``, joined over the images listing the model); every other name is
        ``unknown_slot``, and a published name is not."""
        with tempfile.TemporaryDirectory() as root:
            fixture, binding, inputs = mgd_fixture(root, datasets=fake_mgd_datasets)
            self.addCleanup(fixture.close)
            config = binding_config(
                binding,
                id=BINDING,
                name="PAS fixture",
                simulation=True,
                checkpoint=inputs["checkpoint"],
            )
            context = CvContext(
                BindingCatalog(default_models(), [config]), offers=described_offers()
            )
            override = {"bundle": "a" * 64, "class": "patch:Patch"}
            request = self.request("train")
            request["workflow"]["options"] = {
                "data": "training",
                "of": "checkpoint",
                "overrides": {"trainer": dict(override), "loss_fn": dict(override)},
            }
            request["task"] = "segmentation.referring.v1"
            request["model"] = {"candidates": [MODEL]}
            request["data"] = {"training": "data/training", "proxy": "data/proxy"}
            result = validate_request(request, context)
            found = [i for i in result["issues"] if i["code"] == "unknown_slot"]
            self.assertEqual(
                [i["path"] for i in found], [["train", "overrides", "loss_fn"]]
            )


class RunInputTests(unittest.TestCase):
    """A request's ``inputs`` (design §3.2): artifacts staged into named slots before the first
    step. The planner counts them as given for the workflow's needs check and refuses a slot the
    engine fills, one no step needs, a kind that is not the site's, a missing dataset role and a
    model-pack workflow with no model.
    """

    DEPLOYMENT = {"device": "orin", "runtime": "trt"}
    TASK = "embedding.retrieval.v1"

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.file = Path(self.temporary.name) / "exported.onnx"
        self.file.write_bytes(b"fixture export")
        self.exported = {
            "kind": "khai/model-export@1",
            "uri": self.file.as_uri(),
            "sha256": hashlib.sha256(b"fixture export").hexdigest(),
        }
        self.context = CvContext(BindingCatalog(default_models(), []), offers=described_offers())

    def request(self, workflow, **extra):
        return {"schema_version": 1, "task": self.TASK, "workflow": workflow, **extra}

    def compile_step(self, **extra):
        return self.request(
            {"step": "compile", "options": {"deployment": self.DEPLOYMENT}}, **extra
        )

    @staticmethod
    def codes(result):
        return {issue["code"] for issue in result["issues"]}

    def test_an_input_counts_as_given_for_the_needs_check(self):
        """``compile`` needs the ``exported`` slot no earlier step gave; ``inputs.exported``
        fills it, so the model-free request plans."""
        result = validate_request(
            self.compile_step(inputs={"exported": self.exported}), self.context
        )
        self.assertTrue(result["valid"], result["issues"])

    def test_an_input_the_engine_owns_is_refused(self):
        inputs = {
            "exported": self.exported,
            "checkpoint": {"kind": "khai/checkpoint@1", "uri": self.exported["uri"]},
        }
        result = validate_request(self.compile_step(inputs=inputs), self.context)
        issue = next(
            i for i in result["issues"] if i["code"] == ErrorCode.INPUT_SLOT_ENGINE_OWNED
        )
        self.assertEqual(issue["slot"], "checkpoint")

    def test_an_input_no_step_of_the_workflow_needs_is_refused(self):
        inputs = {
            "exported": self.exported,
            "selection": {"kind": "khai/selection@1", "uri": self.exported["uri"]},
        }
        result = validate_request(self.compile_step(inputs=inputs), self.context)
        issue = next(i for i in result["issues"] if i["code"] == ErrorCode.INPUT_SLOT_UNUSED)
        self.assertEqual(issue["slot"], "selection")

    def test_an_input_of_the_wrong_kind_is_refused(self):
        artifact = {**self.exported, "kind": "khai/checkpoint@1"}
        result = validate_request(
            self.compile_step(inputs={"exported": artifact}), self.context
        )
        self.assertIn(ErrorCode.INPUT_KIND_MISMATCH, self.codes(result))

    def test_an_input_of_a_kind_with_no_stager_is_refused(self):
        """``check_deployment`` needs the ``engine`` slot; its kind ``tao-deploy/engine@1`` is
        real but the runner has no stager for it (stageable: ``kinds.STAGEABLE_INPUTS``)."""
        request = self.request(
            {"step": "check_deployment", "options": {"deployment": self.DEPLOYMENT}},
            inputs={
                "engine": {"kind": "tao-deploy/engine@1", "uri": self.exported["uri"]}
            },
        )
        result = validate_request(request, self.context)
        issue = next(
            i for i in result["issues"] if i["code"] == ErrorCode.INPUT_KIND_NOT_STAGEABLE
        )
        self.assertEqual(issue["slot"], "engine")
        self.assertIn("khai/model-export@1", issue["details"]["stageable"])

    def test_a_workflow_role_with_no_dataset_refuses_dataset_required(self):
        result = validate_request(
            self.request("evaluate", model={"id": MODEL}), self.context
        )
        self.assertIn(ErrorCode.DATASET_REQUIRED, self.codes(result))

    def test_a_model_pack_step_without_a_model_refuses_model_required(self):
        """``export`` runs the bound model pack (a ``bound`` component, ``compile`` is the
        deploy image's and is not bound) — a request with no model is refused."""
        result = validate_request(self.request({"step": "export", "options": {}}), self.context)
        self.assertIn(ErrorCode.MODEL_REQUIRED, self.codes(result))

    def test_an_export_request_with_no_data_plans(self):
        result = validate_request(
            self.request({"step": "export", "options": {}}, model={"id": MODEL}), self.context
        )
        self.assertNotIn(ErrorCode.DATASET_REQUIRED, self.codes(result))
        self.assertNotIn(ErrorCode.MODEL_REQUIRED, self.codes(result))


class UndescribedOfferTests(unittest.TestCase):
    """Planning on a site whose describe store lacks a configured image's document (a fresh
    install: no worker check has run): ``validate_request`` reads the offers the site fetched
    (``CvContext.fetch_offers``), and fails ``undescribed_image`` when nothing can fetch them."""

    def setUp(self):
        document = SingleStepOfferTests.document(("predict", "train", "evaluate"))
        routing = ImageRouting("img", ("img", "ghost"), {})
        self.undescribed = Offers.from_documents({"img": document}, routing)
        self.described = Offers.from_documents({"img": document, "ghost": document}, routing)
        self.fetches = []

    def fetch(self):
        self.fetches.append("fetch")
        return self.described

    def context(self, offers, fetch_offers=None):
        return CvContext(BindingCatalog(default_models(), []), offers=offers, fetch_offers=fetch_offers)

    def test_missing_documents_are_fetched_before_the_offers_are_read(self):
        context = self.context(self.undescribed, self.fetch)
        result = validate_request(SingleStepOfferTests.request("export"), context)
        self.assertEqual(self.fetches, ["fetch"])
        issue = next(i for i in result["issues"] if i["code"] == "no_image_for_operation")
        self.assertIn("export", issue["message"])

    def test_a_store_that_describes_every_image_fetches_nothing(self):
        validate_request(SingleStepOfferTests.request("export"), self.context(self.described, self.fetch))
        self.assertEqual(self.fetches, [])

    def test_an_image_the_fetch_left_undescribed_is_named_with_how_to_fetch_it(self):
        self.described = self.undescribed  # the describe Job left no document
        for fetch_offers in (self.fetch, None):  # the fetch failed; the service has no compute
            with self.subTest(fetch_offers=fetch_offers), self.assertRaises(KhaiError) as raised:
                validate_request(
                    SingleStepOfferTests.request("export"), self.context(self.undescribed, fetch_offers)
                )
            self.assertEqual(raised.exception.code, "undescribed_image")
            self.assertEqual(list(raised.exception.detail["images"]), ["ghost"])
            self.assertIn("ghost", raised.exception.message)
            self.assertIn("khai-op describe --output", raised.exception.message)


class PrecisionResolutionTests(PortsCase):
    """``deployment.precision`` against the precision the export carries (the checkpoint's own: fp32
    for the unquantized fixture binding). fp32 → fp16 is the conversion compile.tensorrt declares
    (``converts``: ``strict_precision`` false), applied with the ``precision_resolution`` note; a
    quantized deployment needs a step that sets the precision, else ``precision_unreachable``.
    """

    WORKFLOW = {
        "id": "export_deploy",
        "version": 1,
        "title": "export for the deployment",
        "description": "export the bound checkpoint and compile it for the deployment",
        "settings": {"deployment": {"$type": "deployment"}},
        "baseline": [],
        "round": [],
        "rounds": 0,
        "final": [
            {"step": "export", "id": "export"},
            {"step": "compile", "id": "compile"},
        ],
    }
    DEPLOYMENT = {"device": "orin", "runtime": "trt"}

    def payload(self, precision, steps=()):
        workflow = copy.deepcopy(self.WORKFLOW)
        workflow["final"] = [*steps, *workflow["final"]]
        return {
            "schema_version": 1,
            "workflow": workflow,
            "task": self.request["task"],
            "model": self.request["model"],
            "data": self.request["data"],
            "deployment": {**self.DEPLOYMENT, "precision": precision},
            "export_deploy": {"deployment": self.DEPLOYMENT},
        }

    def test_an_fp16_deployment_of_an_fp32_export_lowers_in_the_builder(self):
        result = validate_request(self.payload("fp16"), self.context)
        self.assertTrue(result["valid"], result["issues"])
        compile_ = result["request"]["methods"]["compile"]
        self.assertEqual(compile_["params"]["strict_precision"], False)
        [note] = result["notes"]
        self.assertTrue(note.startswith("precision_resolution"), note)
        self.assertIn("compile.tensorrt converts it to fp16 (strict_precision = false)", note)

    def test_the_proposal_lists_the_resolution(self):
        completion = RequestInputDetermination(self.context).complete(self.payload("fp16"))
        self.assertTrue(any("precision_resolution" in line for line in completion.applied))
        self.assertTrue(any("strict_precision" in line for line in completion.applied))

    def test_an_export_at_the_deployments_precision_needs_nothing(self):
        result = validate_request(self.payload("fp32"), self.context)
        self.assertTrue(result["valid"], result["issues"])
        self.assertEqual(result["notes"], [])

    def test_a_quantized_deployment_without_a_quantizing_step_is_refused(self):
        result = validate_request(self.payload("int8"), self.context)
        self.assertFalse(result["valid"])
        self.assertEqual(
            self.codes(result["issues"]),
            [(ErrorCode.PRECISION_UNREACHABLE, ["deployment", "precision"])],
        )

    def test_a_quantizing_step_makes_the_deployments_precision_reachable(self):
        # the fit ladder's rung is chosen at run time: the planner cannot rule int8 out
        request = self.payload("int8", steps=[{"step": "fit", "of": "checkpoint"}])
        result = validate_request(request, self.context)
        self.assertFalse(
            [i for i in result["issues"] if i["code"] == ErrorCode.PRECISION_UNREACHABLE]
        )
        self.assertTrue(result["valid"], result["issues"])

    def test_without_a_declared_conversion_the_mismatch_is_refused(self):
        described = Offers.methods

        def without_conversions(offers):
            return {key: {k: v for k, v in entry.items() if k != "converts"}
                    for key, entry in described(offers).items()}

        with mock.patch.object(Offers, "methods", without_conversions):
            result = validate_request(self.payload("fp16"), self.context)
        self.assertEqual(
            self.codes(result["issues"]),
            [(ErrorCode.PRECISION_UNREACHABLE, ["deployment", "precision"])],
        )

    def test_a_user_set_strict_precision_makes_the_mismatch_a_refusal(self):
        request = self.payload("fp16")
        request["methods"] = {"compile": {"name": "tensorrt", "params": {"strict_precision": True}}}
        result = validate_request(request, self.context)
        self.assertFalse(result["valid"])
        self.assertEqual(
            self.codes(result["issues"]),
            [(ErrorCode.PRECISION_UNREACHABLE, ["methods", "compile", "params", "strict_precision"])],
        )


if __name__ == "__main__":
    unittest.main()
