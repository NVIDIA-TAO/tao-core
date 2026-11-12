# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workflow steps run end to end on the fake MGD pack: only the network is synthetic; khai-op, the
referring task, gap analysis, routing, mining, training, checkpoint selection and recovery are
production code."""

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from harness_cv_support import (
    EXECUTION_DIR,
    MINING_DEFT,
    deft_runner,
    mgd_fixture,
    mining_workflows,
    non_learning_mgd_fixture,
)

from khai.core.cv.defaults import load
from khai.core.cv.resolved import resolve
from khai.core.cv.vocab import Answerer, Operation
from khai.core.cv.workflows.definitions import WORKFLOWS_DIR as WORKFLOW_DIR
from khai.core.cv.workflows.steps import steps as catalog_steps
from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.workflows import WorkflowRegistry, load_workflow
from khai.harness.cv.runner import (
    InvocationContext,
    build,
    default_registry,
    default_workflows,
    register_model,
)
from khai.harness.cv.runner import workflows as runner_workflows
from khai.harness.cv.runner.compose import OPERATION_USES
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.steps import PREPARE, STEPS, BoundRunner, RunInputs, StepPlan

MODEL_OPERATIONS = ("predict.", "evaluate.", "train.")


def deft(bound, inputs, **settings):
    """The DEFT steps (its mining path, ``harness_cv_support.MINING_DEFT``) through the one entry point
    (settings validated against the config); ``kpi`` and ``datasets`` among ``settings`` are the run's
    KPI and datasets."""
    kpi, datasets = settings.pop("kpi", None), settings.pop("datasets", None)
    patience = settings.pop("patience", 1)
    return build(
        bound,
        RunInputs(
            MINING_DEFT["id"],
            inputs["checkpoint"],
            datasets or inputs["datasets"],
            Answerer.POLICY,
            kpi,
            settings={"selection_policy": inputs["selection_policy"], **settings},
            patience=patience,
        ),
        mining_workflows(),
    )


class WorkflowDefinitionTests(unittest.TestCase):
    def test_workflows_are_config_files_composed_from_one_step_catalog(self):
        workflows = default_workflows()
        # One loop each; no stages
        self.assertEqual(workflows.ids(), ["compress", "deft", "deft_mining", "evaluate", "train"])
        self.assertEqual(sorted(p.stem for p in WORKFLOW_DIR.glob("*.yaml")), workflows.ids())
        # Every catalog step has a builder, and nothing else does
        self.assertEqual(set(STEPS), set(catalog_steps()))
        # Configs only, no per-workflow code
        self.assertEqual(
            sorted(
                p.name for p in WORKFLOW_DIR.iterdir() if p.suffix != ".yaml" and p.name != "__pycache__"
            ),
            ["__init__.py", "data", "definitions.py", "steps.py"],
        )
        # None left in khai.cv
        self.assertEqual(
            [p.name for p in Path(runner_workflows.__file__).parent.iterdir() if p.suffix == ".yaml"], []
        )
        deft = workflows.describe("deft")
        # Derived from the steps
        self.assertEqual(
            deft["operations"],
            ["augment", "evaluate", "generate", "predict", "pseudo_label", "train", "verify"],
        )
        self.assertEqual(set(deft["dataset_roles"]), {"proxy", "mining_pool", "benchmark"})
        self.assertEqual(deft["required_settings"], ["selection_policy"])
        self.assertIn("enhancer", deft["component_kinds"])
        # The checker ends every
        self.assertEqual([step["step"] for step in deft["baseline"]], ["evaluate", "check"])
        self.assertEqual(deft["round"][-1]["step"], "check")  # evaluation
        self.assertEqual(workflows.describe("evaluate")["settings"], {})
        with self.assertRaises(KhaiError):
            workflows.get("unknown")
        with self.assertRaisesRegex(ValueError, "already registered"):
            WorkflowRegistry([workflows.get("deft"), workflows.get("deft")])

    def test_configs_are_checked_when_loaded(self):
        base = (
            "id: x\nversion: 1\ntitle: X\ndescription: x\nsettings: {epochs: {type: integer}}\n"
            "baseline: [{step: evaluate, id: baseline}]\nrounds: 1\n"
        )
        for rounds, message in [
            ("round: [{step: distill}]", "distill"),
            ("round: [{step: train, data: training, lr: 0.1}]", "unknown options"),
            ("round: [{step: train, data: training, epochs: {$setting: steps}}]", "undeclared setting"),
            (
                "round: [{step: mine, policy: {embedding_space: e, top_k: 1, max_samples: 1, "
                "similarity_threshold: 0.5}}]",
                "no earlier step gives",
            ),
            ("round: [{step: predict}, {step: predict}]", "used twice"),
        ]:
            with self.subTest(rounds=rounds), self.assertRaisesRegex(ValueError, message):
                load_workflow(base + rounds)
        self.assertEqual(
            load_workflow(
                base + "round: [{step: train, data: training}, {step: evaluate, of: candidate}]"
            ).dataset_roles,
            ("proxy", "training"),
        )

    def test_the_selection_policy_schema_is_the_mining_components_own(self):
        self.assertEqual(
            default_workflows().get("deft").settings["selection_policy"]["$type"], "selection_policy"
        )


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
            steps[:13],
            [
                "baseline",
                "baseline_check",
                "i1_reuse",
                "i1_predict",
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
        self.assertEqual(sum(s["component"].startswith(MODEL_OPERATIONS) for s in graph["steps"]), 7)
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
        request = result["i1_predict"]["analysis_request"]  # the analyzer ran as a Job on that request
        self.assertEqual(result["i1_gap"]["sample_count"], len(request["records"]))
        self.assertEqual(
            result["i1_gap"]["provenance"]["component_id"], f"analyze.{self.binding.model}.referring"
        )
        jobs = sorted((self.root / "state" / EXECUTION_DIR).iterdir())
        deft_runner(self.runner.registry, self.root / "state").resume(saved["id"])
        self.assertEqual(sorted((self.root / "state" / EXECUTION_DIR).iterdir()), jobs)  # no replay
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
        jobs = sorted((self.root / "state" / EXECUTION_DIR).iterdir())
        for change in (
            {"iterations": 0},
            {"iterations": True},
            {"kpi": {"objectives": [{"metric": "mean_expression_iou", "target": 1.5}]}},
            {"kpi": {"objectives": [{"metric": "miou", "target": 0.5}]}},
            {"selection_policy": {"top_k": 1}},
            {"epochs": 0},
            {"epochs": 101},
            {"epochs": True},
            {"epochs": 2.0},
        ):
            kpi = change.pop("kpi", None) if "kpi" in change else None
            inputs = {
                **self.kwargs,
                **(
                    {"selection_policy": change.pop("selection_policy")}
                    if "selection_policy" in change
                    else {}
                ),
            }
            with self.subTest(change=change, kpi=kpi), self.assertRaises((ValueError, KhaiError)):
                deft(BoundRunner(self.runner, self.binding), inputs, kpi=kpi, **change)
        self.assertEqual(sorted((self.root / "state" / EXECUTION_DIR).iterdir()), jobs)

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
            settings={"selection_policy": self.kwargs["selection_policy"]},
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

        second = invoke("select.annotated.embedding-neighbors", request, "select-second")
        self.assertEqual(second["count"], 1)
        self.assertNotEqual(second["sample_ids"], results["i1_select"]["sample_ids"])
        request["exclude"].append(second["sample_ids"])
        self.assertEqual(
            invoke("select.annotated.embedding-neighbors", request, "select-empty")["count"], 0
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


class HybridMineStepTests(unittest.TestCase):
    """With the site's ``hybrid_mining``, the mine step is the bound model's ``mine`` Job: seeded by the
    accepted checkpoint's proxy failures, within the iteration's budget, excluding every sample mined
    before; its selection is what the train step's accumulate step joins."""

    POLICY = {"top_k": 4, "max_samples": 20, "similarity_threshold": 0.0}
    TEXT_SCALE = {"min_similarity": 0.2, "hard_min_similarity": 0.0, "similarity_step": 0.02}

    def plan(self, round_number):
        hybrid = {"default": "hybrid_mining", "hybrid_mining": self.TEXT_SCALE}
        spec = SimpleNamespace(failure_kinds=("retrieval.miss_at_1",), supports_epochs=True)
        binding = SimpleNamespace(
            model="siglip2-pas", profile="embedding.retrieval.v1", config={}, spec=spec
        )
        plan = StepPlan(
            None,
            binding,
            checkpoint={"$from": "teacher"},
            datasets={role: {"role": role} for role in ("proxy", "mining_pool", "benchmark")},
            kpi=None,
            scoring=None,
            snapshots={},
            answerer=Answerer.POLICY,
            defaults=load({"methods": {"mining": hybrid}}),
            settings={"epochs": 1},
            round=round_number,
            rounds=2,
        )
        plan.slots["report"] = {"$from": "gap"}
        return plan

    def iteration(self, plan, prefix):
        """One iteration's route, mine and train steps, as the deft_mining workflow lays them out."""
        options = {"policy": dict(self.POLICY), "routed_kinds": None}
        STEPS["route"](plan, f"{prefix}_route", options)
        mine = {"pool": "mining_pool", "query": "proxy", "heldout": ["benchmark"], **options}
        STEPS["mine"](plan, f"{prefix}_select", mine)
        train = {"data": "selection", "pool": "mining_pool", "validate_on": "proxy", "epochs": 1}
        STEPS["train"](plan, f"{prefix}_train", train)
        return {step["id"]: step for step in plan.steps}

    def test_the_mine_step_is_the_models_hybrid_mine_and_feeds_the_accumulated_selection(self):
        plan = self.plan(1)
        steps = self.iteration(plan, "i1")
        settings, mine = steps["i1_route_settings"], steps["i1_select"]
        self.assertEqual(settings["input"]["method"], "hybrid_mining")
        configuration = settings["input"]["configuration"]
        self.assertEqual(
            (configuration["max_samples"], configuration["neighbors_per_query"]), (20, 4)
        )  # the plan's budget and top_k
        self.assertEqual(
            {key: configuration[key] for key in self.TEXT_SCALE}, self.TEXT_SCALE
        )  # the site's
        self.assertEqual(configuration["exploration_fraction"], 0.0)  # no prompt bank
        self.assertEqual(mine["component"], "mine.siglip2-pas")
        self.assertEqual(
            mine["input"],
            {
                "schema_version": 1,
                "checkpoint": {"$from": "teacher"},
                "proxy": {"role": "proxy"},
                "pool": {"role": "mining_pool"},
                "heldout": [{"role": "benchmark"}],
                "configuration": output_of("i1_route_settings", "configuration"),
                "exclude": [],
            },
        )
        rule = steps["i1_route"]["input"]["rules"]["retrieval.miss_at_1"]
        self.assertEqual(rule["component_id"], "mine.siglip2-pas")
        accumulate = steps["i1_train_accumulate"]["input"]
        self.assertEqual(accumulate["selection"]["$from"], "i1_select")
        self.assertEqual(steps["i1_train"]["input"]["selection"], output_of("i1_train_accumulate"))
        # the next iteration excludes what this one mined and joins onto its accumulated selection
        plan.round = 2
        second = self.iteration(plan, "i2")
        self.assertEqual(second["i2_select"]["input"]["exclude"], [output_of("i1_select", "sample_ids")])
        self.assertEqual(
            second["i2_train_accumulate"]["input"]["previous"], output_of("i1_train_accumulate")
        )

    def test_hybrid_needs_no_embeddings_before_the_loop(self):
        PREPARE["mine"](
            self.plan(1), {"policy": dict(self.POLICY), "query": "proxy", "pool": "mining_pool"}
        )

    def test_a_model_that_mines_registers_its_mine_job_with_the_hybrid_request(self):
        defaults = load({"methods": {"mining": {"default": "hybrid_mining"}}})
        params = defaults["methods"]["mining"]["hybrid_mining"]
        registry = default_registry()
        register_model(registry, BindingRequest("siglip2-pas", None, {}))
        info = registry.describe("mine.siglip2-pas")
        self.assertEqual(info["kind"], "enhancer")
        ref = {"uri": "file:///x", "sha256": "a" * 64, "schema": "dataset"}
        request = {
            "schema_version": 1,
            "checkpoint": {**ref, "schema": "model-checkpoint"},
            "proxy": ref,
            "pool": ref,
            "heldout": [],
            "configuration": {**params, "max_samples": 5},
            "exclude": [["p1"]],
        }
        validate_json(request, info["input_schema"])
        with self.assertRaises(ValueError):
            validate_json({**request, "method": {"name": "hybrid_mining"}}, info["input_schema"])
        # the Job carries the site's hybrid params with the iteration's, and the gap analysis's own
        values = resolve(defaults, OPERATION_USES[Operation.MINE], request)["options"]["methods"]
        self.assertEqual(values["mining"], {"name": "hybrid_mining", "params": request["configuration"]})
        self.assertEqual(values["gap_analysis"]["name"], defaults["methods"]["gap_analysis"]["default"])


if __name__ == "__main__":
    unittest.main()
