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
    datasets_of,
    local_defaults,
    mgd_fixture,
    mining_workflows,
)

from khai.core.cv.schema import run_digest
from khai.harness.cv.registries.workflows import WorkflowRegistry, load_workflow
from khai.harness.cv.runner.gears import BoundRunner
from khai.harness.cv.runner.run_spec import run_graph, run_revision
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
            "workflow_version": 1,
            "settings": settings or {},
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
        self.assertEqual(retrain.model_operations({"rounds": 2}), 5)
        run = self.runner.resume(self.runner.create(graph))
        self.assertEqual(run["status"], "succeeded", run)

    def test_evaluate_and_deft_specs_plan_from_the_same_spec_shape(self):
        evaluate = run_graph(BoundRunner(self.runner, self.binding), self.spec("evaluate"))
        self.assertEqual([s["id"] for s in evaluate["steps"]], ["baseline"])
        settings = {"iterations": 1, "selection_policy": self.inputs["selection_policy"]}
        deft = run_graph(
            BoundRunner(self.runner, self.binding),
            self.spec(MINING_DEFT["id"], settings),
            WorkflowSources(workflows=mining_workflows()),
        )
        self.assertEqual([s["id"] for s in deft["steps"][:2]], ["baseline", "baseline_check"])
        self.assertNotEqual(run_digest(self.spec("evaluate")), run_digest(self.spec("deft")))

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
