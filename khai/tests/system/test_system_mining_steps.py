# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow steps run end to end on the fake MGD pack: only the network is synthetic; khai-op, the
referring task, gap analysis, routing, mining, training, checkpoint selection and recovery are
production code."""

import unittest
from pathlib import Path
from types import SimpleNamespace

from khai.core.cv.defaults import load
from khai.core.cv.resolved import resolve
from khai.core.cv.vocab import Answerer, Operation
from khai.core.cv.workflows.definitions import WORKFLOWS_DIR as WORKFLOW_DIR
from khai.core.cv.workflows.steps import steps as catalog_steps
from khai.core.errors import KhaiError
from khai.core.validation import validate_json
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.workflows import WorkflowRegistry
from khai.harness.cv.runner import (
    default_registry,
    default_workflows,
    gears,
    register_model,
)
from khai.harness.cv.runner import workflows as runner_workflows
from khai.harness.cv.runner.compose import OPERATION_USES
from khai.harness.cv.runner.engine import output_of
from khai.harness.cv.runner.gears import StepPlan

MODEL_OPERATIONS = ("predict.", "evaluate.", "train.")



"""(moved to tests/system/: the data gear's steps are the subject.)"""

class WorkflowCatalogTests(unittest.TestCase):
    def test_workflows_are_config_files_composed_from_one_step_catalog(self):
        workflows = default_workflows()
        # One loop each; no stages
        self.assertEqual(
            workflows.ids(), ["compress", "deft", "deft_mining", "evaluate", "hpo", "quantize", "train"]
        )
        self.assertEqual(
            sorted(
                p.stem
                for p in WORKFLOW_DIR.glob("*/*.yaml")
                if p.parent.name != "steps"
            ),
            workflows.ids(),
        )
        # Every catalog step has a builder, and nothing else does
        self.assertEqual(set(gears.steps()), set(catalog_steps()))
        # Configs only, no per-workflow code
        self.assertEqual(
            sorted(
                p.name for p in WORKFLOW_DIR.iterdir() if p.suffix != ".yaml" and p.name != "__pycache__"
            ),
            [
                "__init__.py",
                "common",
                "data_gear",
                "definitions.py",
                "hpo_gear",
                "model_gear",
                "steps",
                "steps.py",
                "validate.py",
            ],
        )
        # None left in khai.op
        self.assertEqual(
            [p.name for p in Path(runner_workflows.__file__).parent.iterdir() if p.suffix == ".yaml"], []
        )
        deft = workflows.describe("deft")
        # Derived from the steps
        self.assertEqual(
            deft["operations"],
            ["augment", "evaluate", "generate", "pseudo_label", "train", "verify"],
        )
        self.assertEqual(set(deft["dataset_roles"]), {"proxy", "mining_pool", "benchmark"})
        self.assertNotIn("selection_policy", deft["settings"])  # mining is the run's methods
        self.assertIn("enhancer", deft["component_kinds"])
        # The checker ends every
        self.assertEqual([step["step"] for step in deft["baseline"]], ["evaluate", "check"])
        self.assertEqual(deft["round"][-1]["step"], "check")  # evaluation
        self.assertEqual(workflows.describe("evaluate")["settings"], {})
        with self.assertRaises(KhaiError):
            workflows.get("unknown")
        with self.assertRaisesRegex(ValueError, "already registered"):
            WorkflowRegistry([workflows.get("deft"), workflows.get("deft")])
class HybridMineStepTests(unittest.TestCase):
    """With the site's ``hybrid_mining``, the mine step is the bound model's ``mine`` Job: seeded by the
    accepted checkpoint's proxy failures, within the iteration's budget, excluding every sample mined
    before; its selection is what the train step's accumulate step joins."""

    BUDGET = {"max_samples": 20, "neighbors_per_query": 4}  # the request's hybrid params
    TEXT_SCALE = {"min_similarity": 0.2, "hard_min_similarity": 0.0, "similarity_step": 0.02}

    def plan(self, round_number):
        hybrid = {"default": "hybrid_mining", "hybrid_mining": {**self.TEXT_SCALE, **self.BUDGET}}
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
        plan.slots["report"] = output_of("gap")
        return plan

    def iteration(self, plan, prefix):
        """One iteration's route, mine and train steps, as the deft_mining workflow lays them out."""
        options = {"routed_kinds": None}
        gears.steps()["route"](plan, f"{prefix}_route", options)
        mine = {"pool": "mining_pool", "query": "proxy", "heldout": ["benchmark"], **options}
        gears.steps()["mine"](plan, f"{prefix}_select", mine)
        train = {
            "of": "checkpoint",
            "data": "selection",
            "pool": "mining_pool",
            "validate_on": "proxy",
            "epochs": 1,
        }
        gears.steps()["train"](plan, f"{prefix}_train", train)
        return {step["id"]: step for step in plan.steps}

    def test_the_mine_step_is_the_models_hybrid_mine_and_feeds_the_accumulated_selection(self):
        plan = self.plan(1)
        steps = self.iteration(plan, "i1")
        settings, mine = steps["i1_route_settings"], steps["i1_select"]
        self.assertEqual(settings["input"]["method"], "hybrid_mining")
        configuration = settings["input"]["configuration"]
        self.assertEqual(
            (configuration["max_samples"], configuration["neighbors_per_query"]), (20, 4)
        )  # the run's hybrid params
        self.assertEqual(
            {key: configuration[key] for key in self.TEXT_SCALE}, self.TEXT_SCALE
        )  # the site's
        self.assertEqual(configuration["exploration_fraction"], 0.0)  # khai's default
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
                "report": output_of("gap", "provenance", "report"),  # the round's analysis, not a new one
                "routing": output_of("i1_route"),  # the seeds the route step sent to mining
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

    def test_knn_is_the_models_mine_on_its_own_embeddings(self):
        plan = self.plan(1)
        plan.defaults = load({"methods": {"mining": {"default": "knn_embedding"}}})
        steps = self.iteration(plan, "i1")
        settings, mine = steps["i1_route_settings"]["input"], steps["i1_select"]
        self.assertEqual(mine["component"], "mine.siglip2-pas")
        self.assertEqual(mine["input"]["checkpoint"], {"$from": "teacher"})
        self.assertNotIn("embedding_space", settings["configuration"])
        registry = default_registry()
        register_model(registry, BindingRequest("siglip2-pas", None, {}))
        ref = {"uri": "file:///x", "sha256": "a" * 64, "schema": "dataset"}
        request = {
            "schema_version": 1,
            "checkpoint": {**ref, "schema": "model-checkpoint"},
            "proxy": ref,
            "pool": ref,
            "heldout": [],
            "configuration": {**settings["configuration"], "max_samples": 7},
            "exclude": [],
        }
        validate_json(request, registry.describe("mine.siglip2-pas")["input_schema"])
        values = resolve(plan.defaults, OPERATION_USES[Operation.MINE], request)["options"]["methods"]
        self.assertEqual(values["mining"]["name"], "knn_embedding")
        self.assertEqual(values["mining"]["params"]["max_samples"], 7)
        self.assertNotIn("embedding_space", values["mining"]["params"])
