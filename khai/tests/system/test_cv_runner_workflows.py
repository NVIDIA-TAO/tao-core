# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner loop end to end on the fake MGD pack through real stacks and gears (the system
tier): train, evaluate and DEFT specs plan from the same shape and reach their evidence."""

import json
import tempfile
import unittest
from pathlib import Path

from cv_support import (
    MINING_DEFT,
    REGION,
    binding_config,
    datasets_of,
    local_defaults,
    mgd_fixture,
    mining_workflows,
    write_mgd_roles,
)

from khai.core.cv.schema import run_digest
from khai.harness.cv.context import CvContext
from khai.harness.cv.registries.bindings import BindingCatalog
from khai.harness.cv.registries.workflows import WorkflowRegistry, load_workflow
from khai.harness.cv.runner.compose import default_models
from khai.harness.cv.runner.run_spec import run_graph, run_revision
from khai.harness.cv.runner.staging import StagingContext, stage_datasets
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.workflows import WorkflowSources
from khai.harness.cv.runner.workspace import WorkspaceProviders


def training_snapshot(providers, root, format):
    """A training-role snapshot of two annotated images, made by a khai-op snapshot Job into
    ``providers``' cache."""
    data = Path(root) / "training"
    (data / "images").mkdir(parents=True)
    rows = []
    for image in range(2):
        (data / "images" / f"{image}.jpg").write_text(f"synthetic pixels training {image}")
        rows.append(
            {
                "image_id": 900 + image,
                "file_name": f"{image}.jpg",
                "grounding": {
                    "expression_id": 0,
                    "sent_id": 0,
                    "expression": "object",
                    "regions": [REGION],
                },
            }
        )
    (data / "annotations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return datasets_of(providers).snapshot(str(data), {"role": "training", "format": format})["dataset"]


class RunnerLoopTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.runner, self.binding, self.inputs = mgd_fixture(self.root)

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    def spec(self, workflow, settings=None, revision=1, **datasets):
        return {
            "plan_id": "plan_t",
            "revision": revision,
            "decisions": {"answerer": "policy"},
            "workflow": workflow,
            "workflow_version": 2 if workflow == MINING_DEFT["id"] else 1,
            "settings": settings or {},
            "methods": self.inputs["methods"],
            "binding": "mgd-cpu",
            "checkpoint": self.inputs["checkpoint"],
            "kpi": {"objectives": [{"metric": "mean_expression_iou", "target": 0.99}]},
            "datasets": {**self.inputs["datasets"], **datasets},
        }

    def test_train_workflow_fine_tunes_on_the_training_set_and_keeps_the_better_proxy_checkpoint(self):
        training = training_snapshot(
            WorkspaceProviders(self.root / "state", defaults=local_defaults()),
            self.root / "data",
            self.binding.format,
        )
        spec = self.spec("train", training=training)
        graph = run_graph(BoundRunner(self.runner, self.binding), spec)
        self.assertEqual(
            [s["id"] for s in graph["steps"]], ["baseline", "i1_train", "i1_evaluate", "i1_best"]
        )
        # Deterministic
        self.assertEqual(run_graph(BoundRunner(self.runner, self.binding), spec), graph)
        run = run_revision(BoundRunner(self.runner, self.binding), spec)
        self.assertEqual((run["status"], run["reason"]), ("stopped", "kpi_target_reached"))
        result = self.runner.result(run["id"])
        # Referring: (image, expression, sentence)
        self.assertEqual(result["i1_train"]["trained_sample_ids"], ["[900, 0, 0]", "[901, 0, 0]"])
        self.assertEqual(result["i1_evaluate"]["metrics"]["mean_expression_iou"], 1)

    def test_a_new_workflow_is_only_a_config_file(self):
        """Repeated fine-tuning with a checkpoint choice each round: composed from catalog steps, no
        runner code."""
        retrain = load_workflow(
            "id: retrain\nversion: 1\ntitle: Repeated fine-tune\ndescription: Fine-tune a set "
            "number of times.\n"
            "settings: {rounds: {type: integer, minimum: 1, maximum: 5, default: 1}}\n"
            "baseline: [{step: evaluate, id: baseline, stop_at_kpi: false}]\n"
            "round: [{step: train, data: training}, {step: evaluate, of: candidate, "
            "stop_at_kpi: false}, {step: keep_best, id: best}]\n"
            "rounds: {$setting: rounds}\n"
        )
        registry = WorkflowRegistry([retrain])
        training = training_snapshot(
            WorkspaceProviders(self.root / "state", defaults=local_defaults()),
            self.root / "data",
            self.binding.format,
        )
        spec = self.spec("retrain", {"rounds": 2}, training=training)
        graph = run_graph(
            BoundRunner(self.runner, self.binding), spec, WorkflowSources(workflows=registry)
        )
        self.assertEqual(
            [s["id"] for s in graph["steps"]],
            ["baseline", "i1_train", "i1_evaluate", "i1_best", "i2_train", "i2_evaluate", "i2_best"],
        )
        self.assertEqual(
            graph["steps"][4]["input"]["checkpoint"],  # trains from the best (else the start)
            {"$from": "i1_best", "path": ["checkpoint"], "else": self.inputs["checkpoint"]},
        )
        run = self.runner.resume(self.runner.create(graph))
        self.assertEqual(run["status"], "succeeded", run)

    def test_evaluate_and_deft_specs_plan_from_the_same_spec_shape(self):
        evaluate = run_graph(BoundRunner(self.runner, self.binding), self.spec("evaluate"))
        self.assertEqual([s["id"] for s in evaluate["steps"]], ["baseline"])
        settings = {"iterations": 1, "embedding_space": self.inputs["embedding_space"]}
        deft = run_graph(
            BoundRunner(self.runner, self.binding),
            self.spec(MINING_DEFT["id"], settings),
            WorkflowSources(workflows=mining_workflows()),
        )
        self.assertEqual([s["id"] for s in deft["steps"][:2]], ["baseline", "baseline_check"])
        self.assertNotEqual(run_digest(self.spec("evaluate")), run_digest(self.spec("deft")))

    def test_the_mining_deft_runs_to_its_end_without_a_benchmark(self):
        """A workflow that marks a role optional runs without it: the mine step's held-out role is
        simply not staged, and the round completes."""
        nobench = load_workflow(
            {**MINING_DEFT, "id": "mining_deft_nobench", "optional_roles": ["benchmark"]}
        )
        registry = mining_workflows()
        registry.register(nobench)
        settings = {"iterations": 1, "embedding_space": self.inputs["embedding_space"]}
        spec = self.spec(nobench.id, settings)
        del spec["datasets"]["benchmark"]
        run = run_revision(
            BoundRunner(self.runner, self.binding), spec, WorkflowSources(workflows=registry)
        )
        self.assertNotEqual(run["status"], "failed", run)
        self.assertIn("i1_select", self.runner.result(run["id"]))
        # Missing a required role instead still fails the build
        del spec["datasets"]["mining_pool"]
        with self.assertRaises(Exception) as raised:
            run_graph(
                BoundRunner(self.runner, self.binding), spec, WorkflowSources(workflows=registry)
            )
        self.assertEqual(getattr(raised.exception, "code", None), "missing_datasets")

    def test_a_data_roots_optional_role_is_staged_when_present_and_skipped_when_not(self):
        """An ``if_present`` role (what a ``data_root`` fills for optional roles) stages like any
        role when its folder is there and is skipped without an issue when it is not; the DEFT
        runs to its end either way."""
        data_root = self.root / "dataroot"
        write_mgd_roles(data_root)
        context = CvContext(
            BindingCatalog(
                default_models(),
                [
                    binding_config(
                        self.binding,
                        id="pas-cpu",
                        name="PAS fixture",
                        simulation=True,
                        checkpoint=self.inputs["checkpoint"],
                    )
                ],
            )
        )
        providers = WorkspaceProviders(self.root / "state", defaults=local_defaults())
        staging = StagingContext(context, datasets_of(providers), self.runner.artifacts)
        workflow = load_workflow(
            {**MINING_DEFT, "id": "mining_deft_ifpresent", "optional_roles": ["benchmark"]}
        )
        registry = mining_workflows()
        registry.register(workflow)
        data = {
            "proxy": str(data_root / "proxy"),
            "mining_pool": str(data_root / "mining_pool"),
            "benchmark": {"uri": str(data_root / "benchmark"), "if_present": True},
        }

        # The folder is there: the role is staged like any other, and held out of mining.
        datasets, issues, skipped = stage_datasets(staging, data, self.binding.format)
        self.assertEqual(
            (sorted(datasets), issues, skipped),
            (["benchmark", "mining_pool", "proxy"], [], {}),
        )
        settings = {"iterations": 1, "embedding_space": self.inputs["embedding_space"]}
        spec = {**self.spec(workflow.id, settings), "datasets": datasets}
        graph = run_graph(
            BoundRunner(self.runner, self.binding), spec, WorkflowSources(workflows=registry)
        )
        heldout = next(
            s["input"]["heldout"] for s in graph["steps"] if s["id"] == "i1_select"
        )
        self.assertTrue(heldout)
        run = run_revision(
            BoundRunner(self.runner, self.binding), spec, WorkflowSources(workflows=registry)
        )
        self.assertNotEqual(run["status"], "failed", run)

        # The folder is not there: the role is skipped without an issue, and the run still
        # completes.
        datasets, issues, skipped = stage_datasets(
            staging,
            {**data, "benchmark": {"uri": str(data_root / "missing"), "if_present": True}},
            self.binding.format,
        )
        self.assertEqual((sorted(datasets), issues), (["mining_pool", "proxy"], []))
        self.assertEqual(skipped, {"benchmark": str(data_root / "missing")})
        spec = {**self.spec(workflow.id, settings, revision=2), "datasets": datasets}
        graph = run_graph(
            BoundRunner(self.runner, self.binding), spec, WorkflowSources(workflows=registry)
        )
        heldout = next(
            s["input"]["heldout"] for s in graph["steps"] if s["id"] == "i1_select"
        )
        self.assertFalse(heldout)
        run = run_revision(
            BoundRunner(self.runner, self.binding), spec, WorkflowSources(workflows=registry)
        )
        self.assertNotEqual(run["status"], "failed", run)

    def test_the_plans_scoring_options_reach_every_evaluation_and_its_evidence(self):
        spec = {**self.spec("evaluate", revision=2), "scoring": {"segmentation.referring.v1": {}}}
        graph = run_graph(BoundRunner(self.runner, self.binding), spec)
        self.assertEqual(graph["steps"][0]["input"]["scoring"], {})
        # Scoring is part of identity
        self.assertNotEqual(run_digest(spec), run_digest(self.spec("evaluate")))
        run = run_revision(BoundRunner(self.runner, self.binding), spec)
        self.assertEqual(self.runner.result(run["id"])["baseline"]["provenance"]["scoring"], {})


if __name__ == "__main__":
    unittest.main()
