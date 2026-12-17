# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear session's staging (``khai.harness.cv.runner.staging``): the objective, staging a request's
data, and the checks on staged data. The dataset services are a fake here (no Jobs)."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from harness_cv_support import (
    BINDING,
    LATENCY_GUARD,
    binding_config,
    fake_mgd_datasets,
    mgd_fixture,
    pas_request,
)

from khai.core.cv.request import normalize
from khai.core.cv.vocab import ArtifactSchema, ErrorCode
from khai.core.errors import ErrorCategory, KhaiError
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import RunCancelled, fail
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.runner import default_models
from khai.harness.cv.runner.operations import failure
from khai.harness.cv.runner.staging import (
    CheckInputs,
    StagingContext,
    _check_gpus,
    check_datasets,
    check_experiment,
    check_plan,
    objective,
    stage_datasets,
    stage_methods,
)

TASK = "segmentation.referring.v1"
PROVIDER = ErrorCategory.PROVIDER


FROZEN = "pas-fixture-frozen"


class FakeDatasets:
    """Stages any location as a snapshot reference (and records it); refuses locations named
    ``broken``; a location named ``missing`` is not reachable. The disjointness check fails when
    ``overlap`` is set."""

    def __init__(self):
        self.staged, self.probed, self.overlap = [], [], False

    def probe(self, location):
        self.probed.append(location)
        return {"reachable": "missing" not in location, "listing": f"listing of {location}"}

    def snapshot(self, location, kind):
        if "broken" in location:
            raise ValueError("Dataset requires annotations.jsonl")
        if "stopping" in location:  # the session's stop observed while this location stages
            raise RunCancelled("cancel_requested", "The gear session was asked to stop")
        if "crashed" in location:
            raise failure(
                "Job j1 failed: khai-op exited 1; its last output: ImportError: no module", PROVIDER
            )
        self.staged.append((location, dict(kind)))
        return {
            "dataset": {"uri": f"file://{location}", "sha256": "a" * 64, "schema": "dataset"},
            "profile": {},
        }

    def check_disjoint(self, datasets, data_format=None):
        if self.overlap:
            fail(
                ErrorCode.ROLE_OVERLAP,
                "Dataset roles proxy and benchmark overlap: 1 sample (e.g. s1)",
                path=["datasets"],
                details={
                    "overlaps": [
                        {
                            "roles": ["proxy", "benchmark"],
                            "samples": 1,
                            "images": 0,
                            "examples": {"samples": ["s1"], "images": []},
                        }
                    ]
                },
            )
        return {role: {"format": data_format} for role in datasets}


class StagingCase(unittest.TestCase):
    """The site's PAS binding (the fake MGD pack) with its starting checkpoint; the request names data
    under root."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.fixture, self.binding, self.inputs = mgd_fixture(root, datasets=fake_mgd_datasets)
        config = binding_config(
            self.binding,
            id=BINDING,
            name="PAS fixture",
            simulation=True,
            checkpoint=self.inputs["checkpoint"],
        )
        # the same teacher with a binding that permits no training (a frozen encoder)
        frozen = {**config, "id": FROZEN, "name": "PAS frozen", "operations": ["predict", "evaluate"]}
        self.context = CvContext(BindingCatalog(default_models(), [config, frozen]))
        self.datasets = FakeDatasets()
        self.staging = StagingContext(self.context, self.datasets, self.fixture.artifacts)
        self.partial = pas_request(root)["payload"]
        self.request = normalize(self.partial)

    def tearDown(self):
        self.fixture.close()
        self.temporary.cleanup()

    def codes(self, issues):
        return [(issue["code"], issue.get("path")) for issue in issues]


class ObjectiveTests(StagingCase):
    def test_the_objective_takes_the_tasks_metric_identity_the_target_and_the_guards(self):
        request = {**self.request, "kpi": {**self.request["kpi"], "guards": [LATENCY_GUARD]}}
        found = objective(self.context, request, [self.context.host(BINDING)])
        self.assertEqual(
            (found["task_profile"], found["simulation"], found["target"]), (TASK, True, 0.99)
        )
        self.assertEqual(
            (found["metric"]["id"], found["metric"]["direction"]), ("mean_expression_iou", "maximize")
        )
        self.assertTrue(found["metric"]["protocol"])
        self.assertEqual(found["kpi"]["guards"], [LATENCY_GUARD])


class StagingTests(StagingCase):
    def stage(self, data):
        return stage_datasets(self.staging, data, "mgd.referring")

    def test_every_role_is_staged_in_the_bindings_format(self):
        datasets, issues, _ = self.stage(self.request["data"])
        self.assertEqual((sorted(datasets), issues), (["benchmark", "mining_pool", "proxy"], []))
        self.assertEqual({kind["format"] for _, kind in self.datasets.staged}, {"mgd.referring"})
        self.assertTrue(
            all(kind["listing"] == f"listing of {where}" for where, kind in self.datasets.staged)
        )

    def test_a_mining_pool_split_into_sources_uses_the_real_one(self):
        pool = self.partial["data"]["mining_pool"]
        datasets, issues, _ = self.stage({"mining_pool": {"real": pool}})
        self.assertEqual((list(datasets), issues), (["mining_pool"], []))
        self.assertEqual(self.datasets.staged[0][0], pool)

    def test_a_location_that_cannot_be_staged_names_its_role(self):
        for location in ("/data/broken", "/data/missing"):
            _, issues, _ = self.stage({"benchmark": location})
            self.assertEqual(self.codes(issues), [(ErrorCode.DATASET, ["data", "benchmark"])])

    def test_a_stop_while_the_data_stages_cancels_instead_of_failing_the_data(self):
        """QAA-213 (US-086): a user's stop observed while a role stages cancels the session (its segment
        ends `cancelled`), never a `dataset` issue that fails it as if the data were wrong."""
        with self.assertRaises(RunCancelled):
            self.stage({"proxy": "/data/proxy", "benchmark": "/data/stopping"})

    def test_only_a_data_problem_asks_for_the_tasks_layout(self):
        _, broken, _ = self.stage({"benchmark": "/data/broken"})
        _, crashed, _ = self.stage({"benchmark": "/data/crashed"})
        self.assertIn("Prepare it in the task's layout", broken[0]["message"])
        self.assertNotIn("Prepare it", crashed[0]["message"])
        self.assertIn("ImportError: no module", crashed[0]["message"])

    def test_a_synthetic_pool_is_not_supported_yet(self):
        _, issues, _ = self.stage({"mining_pool": {"real": "/p", "synthetic": "/s"}})
        self.assertEqual(
            self.codes(issues), [(ErrorCode.NOT_IMPLEMENTED, ["data", "mining_pool", "synthetic"])]
        )

    def test_an_if_present_role_that_is_not_there_is_skipped_without_an_issue(self):
        datasets, issues, skipped = self.stage(
            {"proxy": "/data/proxy", "benchmark": {"uri": "/data/missing", "if_present": True}}
        )
        self.assertEqual((sorted(datasets), issues, skipped),
                         (["proxy"], [], {"benchmark": "/data/missing"}))
        self.assertEqual([where for where, _ in self.datasets.staged], ["/data/proxy"])

    def test_an_if_present_role_that_is_there_is_staged_like_any_role(self):
        datasets, issues, skipped = self.stage(
            {"proxy": "/data/proxy", "benchmark": {"uri": "/data/benchmark", "if_present": True}}
        )
        self.assertEqual((sorted(datasets), issues, skipped),
                         (["benchmark", "proxy"], [], {}))

    def test_an_if_present_role_that_cannot_be_staged_is_still_an_issue(self):
        _, issues, skipped = self.stage(
            {"benchmark": {"uri": "/data/broken", "if_present": True}}
        )
        self.assertEqual(skipped, {})
        self.assertEqual(self.codes(issues), [(ErrorCode.DATASET, ["data", "benchmark"])])


class CheckTests(StagingCase):
    """``check_experiment`` on the fixture's staged roles."""

    def check(self, datasets=None, settings=None):
        datasets = self.inputs["datasets"] if datasets is None else datasets
        snapshots = {role: {"format": self.binding.format} for role in datasets}
        experiment = {
            "binding": BINDING,
            "checkpoint": self.inputs["checkpoint"],
            "workflow": self.request["workflow"],
            "settings": settings or self.request["deft_mining"],
        }
        found = objective(self.context, self.request, [self.context.host(BINDING)])
        return check_experiment(self.staging, experiment, CheckInputs(found, datasets, snapshots))

    def stage(self, params=None, name="knn_embedding"):
        """The request's methods (its mining ``name`` with ``params``) staged on the fixture's roles."""
        datasets = self.inputs["datasets"]
        snapshots = {role: {"format": self.binding.format} for role in datasets}
        found = objective(self.context, self.request, [self.context.host(BINDING)])
        given = self.request["methods"]["mining"]["params"] if params is None else params
        mining = {"name": name, "params": dict(given)}
        inputs = CheckInputs(found, datasets, snapshots)
        return stage_methods(self.staging, self.context.host(BINDING), {"mining": mining}, inputs)

    def test_a_feasible_experiment_leaves_its_mining_params_to_the_models_mine(self):
        host, workflow, _ = self.check()
        self.assertEqual((host.id, workflow.id), (BINDING, self.request["workflow"]))
        for name in ("knn_embedding", "hybrid_mining"):
            staged = self.stage(params={"max_samples": 500}, name=name)
            self.assertEqual(staged["mining"], {"name": name, "params": {"max_samples": 500}})

    def test_a_workflow_role_without_staged_data_fails(self):
        datasets = {k: v for k, v in self.inputs["datasets"].items() if k != "proxy"}
        with self.assertRaises(KhaiError) as raised:
            self.check(datasets=datasets)
        self.assertEqual(raised.exception.code, ErrorCode.MISSING_DATASETS)

    def test_an_optional_workflow_role_may_be_left_unstaged(self):
        datasets = {k: v for k, v in self.inputs["datasets"].items() if k != "benchmark"}
        host, workflow, _ = self.check(datasets=datasets)
        self.assertEqual((host.id, workflow.id), (BINDING, self.request["workflow"]))
        self.assertNotIn("benchmark", workflow.required_roles)

    def test_a_required_workflow_role_without_staged_data_names_it(self):
        datasets = {k: v for k, v in self.inputs["datasets"].items() if k != "mining_pool"}
        with self.assertRaises(KhaiError) as raised:
            self.check(datasets=datasets)
        self.assertEqual(raised.exception.code, ErrorCode.MISSING_DATASETS)
        self.assertIn("mining_pool", raised.exception.message)
        self.assertNotIn("benchmark", raised.exception.message)

    def test_a_teacher_that_trains_on_more_gpus_than_configured_is_refused(self):
        def host(train):
            return SimpleNamespace(binding=SimpleNamespace(id="siglip2-so400m", config={"train": train}))

        eight = {"num_gpus": 8, "gpu_ids": list(range(8))}
        with self.assertRaises(KhaiError) as raised:
            _check_gpus(host(eight), 1)
        self.assertEqual(raised.exception.code, ErrorCode.INVALID_BINDING)
        self.assertIn("trains on 8 GPUs", raised.exception.message)
        with self.assertRaises(KhaiError):
            _check_gpus(host({"num_gpus": 1, "gpu_ids": [1]}), 1)  # one GPU, not a configured one
        _check_gpus(host({"num_gpus": 1, "gpu_ids": [0]}), 1)
        _check_gpus(host(eight), None)  # the GPUs are not configured: not checked
        _check_gpus(SimpleNamespace(binding=SimpleNamespace(id="b", config={})), 1)  # no training

    def plan(self, **changes):
        """A plan run in segments on the fixture's staged roles, checked (``check_plan``)."""
        datasets = self.inputs["datasets"]
        snapshots = {role: {"format": self.binding.format} for role in datasets}
        found = objective(self.context, self.request, [self.context.host(BINDING)])
        host = changes.pop("host", None) or self.context.host(BINDING)
        plan = {
            "checkpoint": self.inputs["checkpoint"],
            "ops": ["evaluate", "analyze", "mine", "train", "keep_best"],
            "methods": {"mining": {"name": "knn_embedding", "params": {}}},
            "config": {},
            **changes,
        }
        check_plan(self.staging, host, plan, CheckInputs(found, datasets, snapshots))

    def test_a_plan_run_in_segments_is_checked_before_its_first_job(self):
        self.plan()  # the fixture's teacher fits the plan
        self.plan(config={"gap_options": {"vocab_dir": "/data/pas/vocab"}})
        self.assertEqual(self.datasets.probed, ["/data/pas/vocab"])
        with self.assertRaises(KhaiError) as raised:  # Astra's vocabulary is not there
            self.plan(config={"gap_options": {"vocab_dir": "/data/pas/missing"}})
        self.assertEqual(raised.exception.code, ErrorCode.DATASET)
        frozen = self.context.host(FROZEN)
        with self.assertRaises(KhaiError) as raised:  # a frozen encoder cannot train
            self.plan(host=frozen)
        self.assertEqual(raised.exception.code, ErrorCode.UNSUPPORTED_OPERATION)
        self.assertIn("['train']", raised.exception.message)
        self.plan(host=frozen, ops=["evaluate", "analyze"])  # a plan that only measures needs no train
        self.inputs["checkpoint"] = self.fixture.artifacts.put_json({}, ArtifactSchema.JSON)
        with self.assertRaises(KhaiError) as raised:  # the start must be a model checkpoint
            self.plan()
        self.assertEqual(raised.exception.code, ErrorCode.INVALID_CHECKPOINT)

    def test_roles_that_share_a_sample_name_the_leak(self):
        self.assertEqual(check_datasets(self.staging, {}), ({}, []))
        self.assertEqual(self.codes(check_datasets(self.staging, self.inputs["datasets"])[1]), [])
        self.datasets.overlap = True
        _, issues = check_datasets(self.staging, self.inputs["datasets"])
        self.assertEqual(self.codes(issues), [(ErrorCode.ROLE_OVERLAP, ["datasets"])])
        (overlap,) = issues[0]["overlaps"]
        self.assertEqual(
            (tuple(overlap["roles"]), overlap["samples"], overlap["images"]),
            (("proxy", "benchmark"), 1, 0),
        )
        self.assertEqual(list(overlap["examples"]["samples"]), ["s1"])


if __name__ == "__main__":
    unittest.main()
