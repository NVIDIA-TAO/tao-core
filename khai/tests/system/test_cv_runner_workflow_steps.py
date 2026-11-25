# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEFT and reuse workflow steps run end to end on the fake MGD pack through real stacks and
gears (the system tier): only the network is synthetic; khai-op, the referring task, gap analysis,
routing, mining, training, checkpoint selection and recovery are production code."""

import json
import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from compute_jobs import job_folders
from cv_support import (
    MINING_DEFT,
    PREDICT_DEFT,
    deft_runner,
    mgd_fixture,
    mining_workflows,
    non_learning_mgd_fixture,
)

from khai.core.cv.vocab import Answerer
from khai.core.errors import KhaiError
from khai.harness.cv.runner import InvocationContext, build, default_workflows
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.gears import BoundRunner, RunInputs

MODEL_OPERATIONS = ("predict.", "evaluate.", "train.")


def deft(bound, inputs, **settings):
    """The DEFT steps (its mining path, ``support.MINING_DEFT``) through the one entry point (settings
    validated against the config); ``kpi`` and ``datasets`` among ``settings`` are the run's KPI and
    datasets."""
    kpi, datasets = settings.pop("kpi", None), settings.pop("datasets", None)
    patience = settings.pop("patience", 1)
    workflow = settings.pop("workflow", MINING_DEFT["id"])
    return build(
        bound,
        RunInputs(
            workflow,
            inputs["checkpoint"],
            datasets or inputs["datasets"],
            Answerer.POLICY,
            kpi,
            settings=settings,
            patience=patience,
        ),
        mining_workflows(),
    )




def _operation(folder):
    """The operation of the Job in ``folder``."""
    job = json.loads((folder / "job.json").read_text())
    return (job.get("payload") or job).get("operation") or job.get("operation")


class DeftStepsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.runner, self.binding, self.kwargs = mgd_fixture(self.root)
        self.work = self.root / "state/work"

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    def test_loop_improves_on_proxy_and_stops_at_the_kpi_without_reading_the_benchmark(self):
        graph = deft(
            BoundRunner(self.runner, self.binding),
            self.kwargs,
            iterations=2,
            kpi={"objectives": [{"metric": "mean_expression_iou", "target": 0.99}]},
        )
        kinds = {
            self.runner.registry.describe(step["component"], step["version"])["kind"]
            for step in graph["steps"]
        }
        self.assertTrue(kinds <= set(default_workflows().get("deft").component_kinds), kinds)
        steps = [step["id"] for step in graph["steps"]]
        self.assertEqual(
            steps[:12],
            [
                "baseline",
                "baseline_check",
                "i1_reuse",
                "i1_gap",
                "i1_route_settings",
                "i1_route",
                "i1_select",
                "i1_train_accumulate",
                "i1_train",
                "i1_evaluate",
                "i1_best",
                "i1_check",
            ],
        )
        self.assertEqual({s.get("part") for s in graph["steps"]}, {"baseline", "round"})
        # baseline evaluate; per round train and evaluate (a round analyzes the kept evaluation)
        self.assertEqual(sum(s["component"].startswith(MODEL_OPERATIONS) for s in graph["steps"]), 5)
        self.assertTrue(
            all(
                s["input"]["dataset_role"] == "proxy"
                for s in graph["steps"]
                if s["component"].startswith("evaluate.")
            )
        )
        saved = self.runner.run(json.loads(json.dumps(graph)))
        self.assertEqual((saved["status"], saved["reason"]), ("stopped", "kpi_target_reached"))
        # The checker's verdict
        self.assertEqual(saved["stop"], {"reason": "kpi_target_reached", "step": "i1_check"})
        self.assertEqual(
            {saved["steps"][key]["status"] for key in steps if key.startswith("i2_")}, {"skipped"}
        )
        result = self.runner.result(saved["id"])
        self.assertEqual(
            (result["i1_check"]["branch"], result["baseline_check"]["branch"]), ("stop", "data_gear")
        )
        self.assertEqual(result["baseline"]["metrics"]["mean_expression_iou"], 0)
        self.assertEqual(result["i1_evaluate"]["metrics"]["mean_expression_iou"], 1)
        self.assertEqual(result["i1_select"]["count"], 1)
        self.assertEqual(result["i1_train"]["trained_sample_ids"], result["i1_select"]["sample_ids"])
        self.assertEqual(
            self.runner.artifacts.read_json(result["i1_train"]["checkpoint"])["generation"], 1
        )
        request = result["baseline"]["analysis_request"]  # the analyzer ran as a Job on that request
        predictions = self.runner.artifacts.read_json(request["context"]["predictions"])
        self.assertEqual(result["i1_gap"]["sample_count"], len(predictions))  # its records by reference
        self.assertEqual(
            result["i1_gap"]["provenance"]["component_id"], f"analyze.{self.binding.model}.referring"
        )
        jobs = job_folders(self.root)
        deft_runner(self.runner.registry, self.root / "state").resume(saved["id"])
        self.assertEqual(job_folders(self.root), jobs)  # no replay
        environment = self.runner.artifacts.read_json(result["baseline"]["provenance"]["environment"])
        self.assertEqual(environment["binding_digest"], self.binding.fingerprint)

    def test_overlap_is_rejected_before_any_model_job(self):
        bad = deepcopy(self.kwargs)
        source = self.runner.artifacts.read_json(bad["datasets"]["proxy"])
        source["role"] = "mining_pool"
        bad["datasets"]["mining_pool"] = self.runner.artifacts.put_json(source, "khai.dataset.v1")
        with self.assertRaisesRegex(KhaiError, "overlap") as raised:  # the check_disjoint Job refused it
            deft(BoundRunner(self.runner, self.binding), bad)
        self.assertEqual(raised.exception.code, "role_overlap")
        self.assertFalse((self.root / "state" / "runs").exists())

    def test_invalid_settings_are_rejected_before_any_model_job(self):
        # The fixture's dataset snapshot Jobs
        jobs = job_folders(self.root)
        for change in (
            {"iterations": 0},
            {"iterations": True},
            {"kpi": {"objectives": [{"metric": "mean_expression_iou", "target": 1.5}]}},
            {"kpi": {"objectives": [{"metric": "miou", "target": 0.5}]}},
            {"epochs": 0},
            {"epochs": 101},
            {"epochs": True},
            {"epochs": 2.0},
        ):
            kpi = change.pop("kpi", None) if "kpi" in change else None
            inputs = dict(self.kwargs)
            with self.subTest(change=change, kpi=kpi), self.assertRaises((ValueError, KhaiError)):
                deft(BoundRunner(self.runner, self.binding), inputs, kpi=kpi, **change)
        self.assertEqual(job_folders(self.root), jobs)

    def test_requested_epochs_reach_every_train_step_when_the_model_supports_them(self):
        def trains(graph):
            return [s for s in graph["steps"] if s["component"].startswith("train.")]

        self.assertTrue(
            all(
                "epochs" not in s["input"]
                for s in trains(deft(BoundRunner(self.runner, self.binding), self.kwargs, iterations=2))
            )
        )
        graph = deft(BoundRunner(self.runner, self.binding), self.kwargs, iterations=2, epochs=7)
        # each iteration trains the epochs its settings step settled, which starts from the request's
        self.assertEqual(
            [s["input"]["epochs"] for s in trains(graph)],
            [output_of(f"i{n}_route_settings", "epochs") for n in (1, 2)],
        )
        settings = [s for s in graph["steps"] if s["id"].endswith("_route_settings")]
        self.assertEqual([s["input"]["epochs"] for s in settings], [7, 7])
        fixed = replace(self.binding, spec=replace(self.binding.spec, supports_epochs=False))
        with self.assertRaisesRegex(ValueError, "does not support per-experiment epochs"):
            deft(BoundRunner(self.runner, fixed), self.kwargs, epochs=3)

    def test_the_predefined_deft_names_the_steps_khai_cv_cannot_build_yet(self):
        inputs = RunInputs(
            "deft",
            self.kwargs["checkpoint"],
            self.kwargs["datasets"],
            Answerer.POLICY,
            settings={},
        )
        with self.assertRaisesRegex(KhaiError, "Step augment") as raised:  # before any model job
            build(BoundRunner(self.runner, self.binding), inputs)
        self.assertEqual(raised.exception.code, "not_implemented")
        self.assertFalse((self.root / "state" / "runs").exists())

    def test_model_pack_edit_after_binding_is_rejected(self):
        graph = build(
            BoundRunner(self.runner, self.binding),
            RunInputs("evaluate", self.kwargs["checkpoint"], self.kwargs["datasets"], Answerer.POLICY),
        )
        with (Path(self.binding.pack) / "pack.py").open("a") as stream:
            stream.write("\n# changed\n")
        with self.assertRaisesRegex(ValueError, "changed after registration"):
            self.runner.run(graph)

    def test_selector_excludes_trained_ids_and_trainer_rejects_modified_annotations(self):
        run = self.runner.run(deft(BoundRunner(self.runner, self.binding), self.kwargs))
        results = self.runner.result(run["id"])
        request = self.runner.artifacts.read_json(run["steps"]["i1_select"]["request"])
        request["exclude"] = [results["i1_select"]["sample_ids"]]

        def invoke(name, request, folder):
            work = self.root / folder
            work.mkdir()
            context = InvocationContext(
                self.runner.artifacts,
                self.runner.operations.step(run["id"], folder, 0, None),
                work,
                self.runner.resources,
            )
            return self.runner.registry.invoke(name, request, context=context)

        second = invoke(f"mine.{self.binding.model}", request, "select-second")
        self.assertEqual(second["count"], 1)
        self.assertNotEqual(second["sample_ids"], results["i1_select"]["sample_ids"])
        request["exclude"].append(second["sample_ids"])
        self.assertEqual(
            invoke(f"mine.{self.binding.model}", request, "select-empty")["count"], 0
        )
        training = self.runner.artifacts.read_json(run["steps"]["i1_train"]["request"])
        rows = [
            json.loads(line)
            for line in self.runner.artifacts.path(training["selection"]["training_manifest"])
            .read_text()
            .splitlines()
        ]
        rows[0]["grounding"]["expression"] = "edited"
        altered = self.root / "altered.jsonl"
        altered.write_text("".join(json.dumps(row) + "\n" for row in rows))
        training["selection"]["training_manifest"] = self.runner.artifacts.put_file(
            altered, "training-samples.jsonl"
        )
        with self.assertRaisesRegex(KhaiError, "unchanged pool annotations"):  # the train Job refused it
            invoke("train.mask-grounding-dino", training, "invalid-train")


class ReuseAndRegressionTests(unittest.TestCase):
    def test_a_round_without_gain_ends_the_loop_and_a_tie_keeps_the_earlier_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            # Training never improves IoU.
            runner, binding, kwargs = non_learning_mgd_fixture(Path(directory))
            with runner:
                run = runner.run(deft(BoundRunner(runner, binding), kwargs, iterations=3))
                # The candidate ties the baseline: keep-best retains the earlier checkpoint and the
                # checker ends the loop (no gain); the run's outcome stays data_gear (another
                # revision may still improve it).
                self.assertEqual((run["status"], run["reason"]), ("stopped", "no_improvement"))
                self.assertEqual(
                    {run["steps"][k]["status"] for k in run["steps"] if k.startswith(("i2_", "i3_"))},
                    {"skipped"},
                )
                result = runner.result(run["id"])
                self.assertFalse(result["i1_best"]["accepted"])
                self.assertEqual(result["i1_best"]["checkpoint"], kwargs["checkpoint"])
                self.assertEqual(
                    (result["i1_check"]["branch"], result["i1_check"]["cause"]),
                    ("data_gear", "no_improvement"),
                )

    def test_a_round_analyzes_and_mines_from_the_kept_evaluation_without_a_new_proxy_pass(self):
        """``deft_mining``'s round: the analysis is the kept checkpoint's evaluation (the baseline's
        again when round 1's candidate is not kept), so the proxy is evaluated once per checkpoint and
        never predicted; mine seeds from the routed queries and reads the analyze step's report."""
        with tempfile.TemporaryDirectory() as directory:
            runner, binding, kwargs = non_learning_mgd_fixture(Path(directory))
            with runner:
                graph = deft(BoundRunner(runner, binding), kwargs, iterations=2, patience=2)
                steps = {step["id"]: step for step in graph["steps"]}
                self.assertEqual([key for key in steps if key.endswith("_predict")], [])
                self.assertEqual(steps["i1_gap"]["input"], output_of("baseline", "analysis_request"))
                self.assertEqual(
                    (steps["i2_gap"]["input"]["$from"], steps["i2_gap"]["input"]["path"]),
                    ("i1_best", ["evaluation", "analysis_request"]),
                )
                run = runner.run(graph)
                result = runner.result(run["id"])
                self.assertEqual(run["steps"]["i2_check"]["status"], "completed")
                self.assertFalse(result["i1_best"]["accepted"])
                self.assertNotIn("records", result["baseline"]["analysis_request"])  # by reference
                # round 2 analyzed the baseline's evaluation again: the candidate was not kept
                self.assertEqual(
                    result["i2_gap"]["context"]["predictions"], result["baseline"]["predictions"]
                )
                operations = Counter(
                    _operation(folder) for folder in job_folders(Path(directory))  # the fixture's are staging
                    if (folder / "job.json").is_file()
                )
                # no predict Job; one analyze, one mine and one evaluate Job per round, and the baseline's
                self.assertEqual(
                    [operations[name] for name in ("predict", "evaluate", "analyze", "mine")],
                    [0, 3, 2, 2],
                )
                routing = result["i1_route"]
                seeds = {key for decision in routing["decisions"] if decision["component"]
                         for key in decision["query_sample_ids"]}
                self.assertEqual(set(result["i1_select"]["provenance"]["query_sample_ids"]), seeds)
                mine = runner.artifacts.read_json(run["steps"]["i1_select"]["request"])
                self.assertEqual(mine["report"], result["i1_gap"]["provenance"]["report"])
                self.assertEqual(mine["routing"], routing)
                self.assertIsNone(mine["embeddings"])  # the referring masks are no embeddings

    def test_a_run_compiled_with_a_predict_step_still_analyzes_and_mines_from_it(self):
        """A run compiled before a round stopped predicting: its analysis is the prediction's (records
        inline), and its mine request names no proxy embeddings, so mine encodes the seeds itself."""
        with tempfile.TemporaryDirectory() as directory:
            runner, binding, kwargs = non_learning_mgd_fixture(Path(directory))
            with runner:
                graph = deft(BoundRunner(runner, binding), kwargs, workflow=PREDICT_DEFT["id"])
                steps = {step["id"]: step for step in graph["steps"]}
                analysis = steps["i1_gap"]["input"]
                self.assertEqual((analysis["$from"], analysis["path"]), ("i1_predict", ["analysis_request"]))
                self.assertNotIn("embeddings", steps["i1_select"]["input"])
                run = runner.run(graph)
                self.assertEqual(run["steps"]["i1_check"]["status"], "completed")
                result = runner.result(run["id"])
                records = result["i1_predict"]["analysis_request"]["records"]
                self.assertEqual(result["i1_gap"]["sample_count"], len(records))
                self.assertGreater(result["i1_select"]["count"], 0)

    def test_a_no_gain_patience_of_two_runs_a_second_round_trained_on_every_sample_mined(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, binding, kwargs = non_learning_mgd_fixture(Path(directory))
            with runner:
                run = runner.run(deft(BoundRunner(runner, binding), kwargs, iterations=3, patience=2))
                self.assertEqual((run["status"], run["reason"]), ("stopped", "no_improvement"))
                result = runner.result(run["id"])
                self.assertEqual(result["i1_check"]["cause"], "")  # the second iteration runs
                self.assertFalse(result["i2_best"]["accepted"])
                self.assertEqual(result["i2_check"]["cause"], "no_improvement")
                self.assertEqual(
                    {run["steps"][k]["status"] for k in run["steps"] if k.startswith("i3_")},
                    {"skipped"},
                )
                first, second = result["i1_select"]["sample_ids"], result["i2_select"]["sample_ids"]
                self.assertTrue(first and second and not set(first) & set(second))
                self.assertEqual(result["i1_train"]["trained_sample_ids"], first)
                self.assertEqual(result["i2_train"]["trained_sample_ids"], first + second)
                joined = result["i2_train_accumulate"]
                self.assertEqual((joined["count"], joined["pool"]), (2, result["i2_select"]["pool"]))
                manifests = [
                    runner.artifacts.path(result[step]["training_manifest"]).read_text()
                    for step in ("i1_select", "i2_select", "i2_train_accumulate")
                ]
                self.assertEqual(manifests[2], manifests[0] + manifests[1])
                mine = runner.artifacts.read_json(run["steps"]["i2_select"]["request"])
                self.assertEqual(mine["exclude"], [first])  # each mined sample is listed once


if __name__ == "__main__":
    unittest.main()
