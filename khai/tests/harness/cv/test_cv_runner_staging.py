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

from khai.core.cv.defaults import load
from khai.core.cv.request import normalize
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ErrorCategory, KhaiError
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import fail
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.runner import default_models
from khai.harness.cv.runner.operations import failure
from khai.harness.cv.runner.staging import (
    CheckInputs,
    StagingContext,
    _check_gpus,
    check_datasets,
    check_experiment,
    objective,
    stage_datasets,
)

TASK = "segmentation.referring.v1"
SPACE = "fixture-v1"
PROVIDER = ErrorCategory.PROVIDER


class FakeDatasets:
    """Stages any location as a snapshot reference (and records it); refuses locations named
    ``broken``; a location named ``missing`` is not reachable. Records the embedding checks; the
    disjointness check fails when ``overlap`` is set."""

    def __init__(self):
        self.staged, self.embedding_checks, self.overlap = [], [], False

    def probe(self, location):
        return {"reachable": "missing" not in location, "listing": f"listing of {location}"}

    def snapshot(self, location, kind):
        if "broken" in location:
            raise ValueError("Dataset requires annotations.jsonl")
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
            fail(ErrorCode.ROLE_OVERLAP, "proxy and benchmark share a sample", path=["data"])
        return {role: {"format": data_format} for role in datasets}

    def check_embeddings(self, datasets, space):
        self.embedding_checks.append((len(datasets), space))
        return {}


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
        self.context = CvContext(BindingCatalog(default_models(), [config]))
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
        datasets, issues = self.stage(self.request["data"])
        self.assertEqual((sorted(datasets), issues), (["benchmark", "mining_pool", "proxy"], []))
        self.assertEqual({kind["format"] for _, kind in self.datasets.staged}, {"mgd.referring"})
        self.assertTrue(
            all(kind["listing"] == f"listing of {where}" for where, kind in self.datasets.staged)
        )

    def test_a_mining_pool_split_into_sources_uses_the_real_one(self):
        pool = self.partial["data"]["mining_pool"]
        datasets, issues = self.stage({"mining_pool": {"real": pool}})
        self.assertEqual((list(datasets), issues), (["mining_pool"], []))
        self.assertEqual(self.datasets.staged[0][0], pool)

    def test_a_location_that_cannot_be_staged_names_its_role(self):
        for location in ("/data/broken", "/data/missing"):
            _, issues = self.stage({"benchmark": location})
            self.assertEqual(self.codes(issues), [(ErrorCode.DATASET, ["data", "benchmark"])])

    def test_only_a_data_problem_asks_for_the_tasks_layout(self):
        _, broken = self.stage({"benchmark": "/data/broken"})
        _, crashed = self.stage({"benchmark": "/data/crashed"})
        self.assertIn("Prepare it in the task's layout", broken[0]["message"])
        self.assertNotIn("Prepare it", crashed[0]["message"])
        self.assertIn("ImportError: no module", crashed[0]["message"])

    def test_a_synthetic_pool_is_not_supported_yet(self):
        _, issues = self.stage({"mining_pool": {"real": "/p", "synthetic": "/s"}})
        self.assertEqual(
            self.codes(issues), [(ErrorCode.NOT_IMPLEMENTED, ["data", "mining_pool", "synthetic"])]
        )


class CheckTests(StagingCase):
    """``check_experiment`` on the fixture's staged roles, each snapshot carrying ``spaces``."""

    def check(self, spaces=(SPACE,), datasets=None, settings=None):
        datasets = self.inputs["datasets"] if datasets is None else datasets
        snapshots = {
            role: {"format": self.binding.format, "embedding_spaces": list(spaces)} for role in datasets
        }
        experiment = {
            "binding": BINDING,
            "checkpoint": self.inputs["checkpoint"],
            "workflow": self.request["workflow"],
            "settings": settings or self.request["deft_mining"],
        }
        found = objective(self.context, self.request, [self.context.host(BINDING)])
        return check_experiment(self.staging, experiment, CheckInputs(found, datasets, snapshots))

    def unpinned_settings(self):
        policy = dict(self.request["deft_mining"]["selection_policy"])
        policy.pop("embedding_space")
        return {**self.request["deft_mining"], "selection_policy": policy}

    def test_a_feasible_experiment_checks_the_embeddings_of_its_pinned_space(self):
        host, workflow, settings = self.check()
        self.assertEqual((host.id, workflow.id), (BINDING, self.request["workflow"]))
        self.assertEqual(settings["selection_policy"]["embedding_space"], SPACE)
        self.assertEqual([space for _, space in self.datasets.embedding_checks], [SPACE])

    def test_an_unpinned_policy_is_pinned_to_the_one_space_the_data_carries(self):
        _, _, settings = self.check(settings=self.unpinned_settings())
        self.assertEqual(settings["selection_policy"]["embedding_space"], SPACE)

    def test_an_unpinned_policy_over_data_with_two_spaces_names_the_setting(self):
        with self.assertRaises(KhaiError) as raised:
            self.check(spaces=(SPACE, "other-v1"), settings=self.unpinned_settings())
        self.assertEqual(raised.exception.code, ErrorCode.INVALID_SETTINGS)
        self.assertIn("selection_policy.embedding_space", raised.exception.message)

    def test_hybrid_mining_needs_no_embeddings_and_pins_no_space(self):
        hybrid = load({"methods": {"mining": {"default": "hybrid_mining"}}})
        config = binding_config(
            self.binding,
            id=BINDING,
            name="PAS fixture",
            simulation=True,
            checkpoint=self.inputs["checkpoint"],
        )
        context = CvContext(BindingCatalog(default_models(), [config], defaults=hybrid), defaults=hybrid)
        self.staging = StagingContext(context, self.datasets, self.fixture.artifacts)
        self.context = context
        _, _, settings = self.check(spaces=(), settings=self.unpinned_settings())
        self.assertNotIn("embedding_space", settings["selection_policy"])
        self.assertEqual(self.datasets.embedding_checks, [])

    def test_a_workflow_role_without_staged_data_fails(self):
        datasets = {k: v for k, v in self.inputs["datasets"].items() if k != "proxy"}
        with self.assertRaises(KhaiError) as raised:
            self.check(datasets=datasets)
        self.assertEqual(raised.exception.code, ErrorCode.MISSING_DATASETS)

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

    def test_roles_that_share_a_sample_name_the_leak(self):
        self.assertEqual(check_datasets(self.staging, {}), ({}, []))
        self.assertEqual(self.codes(check_datasets(self.staging, self.inputs["datasets"])[1]), [])
        self.datasets.overlap = True
        _, issues = check_datasets(self.staging, self.inputs["datasets"])
        self.assertEqual(self.codes(issues), [(ErrorCode.ROLE_OVERLAP, ["data"])])


if __name__ == "__main__":
    unittest.main()
