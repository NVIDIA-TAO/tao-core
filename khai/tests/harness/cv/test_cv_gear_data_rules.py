# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The data gear (``gears/data_gear``, from tao-data-services): the ``iteration_settings`` decision —
each DEFT iteration's mining params and epochs — and the package's own tables. Its import boundary
and import order are checked for every gear package by ``test_cv_runner_gears``."""

import unittest
from types import SimpleNamespace

from khai.core.cv.defaults import load
from khai.core.cv.vocab import Answerer
from khai.core.cv.workflows.steps import steps as catalog_steps
from khai.core.validation import validate_json
from khai.harness.cv.contracts import MINE_REQUEST_SCHEMA
from khai.harness.cv.errors import DecisionRequired
from khai.harness.cv.runner.compose import default_registry
from khai.harness.cv.runner.gears.common.base import EMBEDDINGS_SLOT
from khai.harness.cv.runner.gears import common
from khai.harness.cv.runner.gears import data_gear as gear
from khai.harness.cv.runner.gears.common.base import StepPlan
from khai.harness.cv.runner.gears.data_gear.decisions import ITERATION_SETTINGS, IterationSettings
from khai.harness.cv.runner.mining import mining_configuration



REF = {"schema": "khai.dataset.v1", "sha256": "0" * 64, "uri": "file:///data/x"}
POLICY = {"top_k": 5, "max_samples": 100, "similarity_threshold": 0.0}


REPORT = {
    "sample_count": 10,
    "failures": [
        {"kind": "hard", "affected_count": 3},
        {"kind": "soft", "affected_count": 1},
    ],
}


def request(**changes):
    """A settings request of iteration 2 of 3 that asks, from the workflow's policy and 5 epochs."""
    return {
        "schema_version": 1,
        "round": 2,
        "rounds": 3,
        "configuration": dict(POLICY),
        "epochs": 5,
        "previous": None,
        "evidence": {
            "report": REPORT,
            "evaluation": {"metrics": {"retrieval_map": 0.4}},
            "accepted": {"metrics": {"retrieval_map": 0.36}},
            "kept": [True],
            "selected": 90,
        },
        "ask": True,
        **changes,
    }


def invoke(settings_request, decision=None):
    return IterationSettings().invoke_with_context(settings_request, SimpleNamespace(decision=decision))


class IterationSettingsTests(unittest.TestCase):
    def test_without_asking_the_previous_else_the_workflow_settings_are_kept(self):
        result = invoke(request(ask=False))
        self.assertEqual(result, {"schema_version": 1, "configuration": POLICY, "epochs": 5})
        previous = {"schema_version": 1, "configuration": {**POLICY, "top_k": 9}, "epochs": 2}
        result = invoke(request(ask=False, previous=previous))
        self.assertEqual(result["configuration"]["top_k"], 9)
        self.assertEqual(result["epochs"], 2)

    def test_asking_parks_with_a_valid_recommendation_and_the_evidence(self):
        with self.assertRaises(DecisionRequired) as raised:
            invoke(request())
        ask = raised.exception.ask
        self.assertEqual(ask.point, ITERATION_SETTINGS)
        validate_json(ask.recommendation, ask.answer_schema)
        self.assertEqual(
            ask.recommendation,
            {
                "schema_version": 1,
                "mining": {"top_k": 5, "max_samples": 100, "similarity_threshold": 0.0},
                "epochs": 5,
            },
        )
        self.assertEqual(ask.context["latest_metrics"], {"retrieval_map": 0.4})
        self.assertEqual(ask.context["accepted_metrics"], {"retrieval_map": 0.36})
        self.assertEqual((ask.context["last_mined"], ask.context["kept"]), (90, [True]))
        self.assertEqual(ask.context["failures"], 2)
        self.assertEqual(ask.context["gap_shares"][0], {"kind": "hard", "share": 0.75})
        self.assertNotIn("report", ask.context)  # never the per-sample evidence

    def test_the_answer_cannot_name_a_space_or_go_outside_the_contract(self):
        with self.assertRaises(DecisionRequired) as raised:
            invoke(request())
        schema = raised.exception.ask.answer_schema
        good = {
            "schema_version": 1,
            "mining": {"top_k": 3, "max_samples": 50, "similarity_threshold": 0.2},
            "epochs": 2,
        }
        for wrong in (
            {**good, "mining": {**good["mining"], "embedding_space": "other"}},
            {**good, "mining": {**good["mining"], "top_k": 0}},
            {**good, "epochs": 0},
            {**good, "method": "hybrid_mining"},
            {"schema_version": 1, "mining": good["mining"]},  # epochs left out
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_json(wrong, schema)

    def test_the_answer_sets_the_iteration(self):
        answer = {
            "schema_version": 1,
            "mining": {"top_k": 3, "max_samples": 50, "similarity_threshold": 0.2},
            "epochs": 2,
            "rationale": "few failures left",
        }
        result = invoke(request(), answer)
        self.assertEqual(result["configuration"], answer["mining"])
        self.assertEqual((result["epochs"], result["rationale"]), (2, "few failures left"))

    def test_a_model_without_an_epoch_count_decides_only_mining(self):
        no_epochs = request()
        del no_epochs["epochs"]
        with self.assertRaises(DecisionRequired) as raised:
            invoke(no_epochs)
        self.assertNotIn("epochs", raised.exception.ask.answer_schema["properties"])
        self.assertNotIn("epochs", invoke({**no_epochs, "ask": False}))

    def test_the_registered_component_checks_its_request_for_either_method(self):
        info = default_registry().describe(IterationSettings.descriptor.id)
        hybrid = HybridIterationSettingsTests.hybrid_request()
        for settings_request in (request(), hybrid):
            validate_json(settings_request, info["input_schema"])
            validate_json(invoke({**settings_request, "ask": False}), info["output_schema"])
        with self.assertRaises(ValueError):
            validate_json({**request(), "round": 0}, info["input_schema"])




class HybridIterationSettingsTests(unittest.TestCase):
    """With the site's ``hybrid_mining``, an iteration chooses khai's ``HybridMiningParams`` (the
    compute ``chunk_size`` stays as the site set it)."""

    @staticmethod
    def hybrid_request():
        hybrid = {"neighbors_per_query": 5, "max_samples": 50}
        budget = {"mining": {"default": "hybrid_mining", "hybrid_mining": hybrid}}
        params = mining_configuration(load({"methods": budget}))
        return request(method="hybrid_mining", configuration=params)

    def setUp(self):
        self.request = self.hybrid_request()
        self.params = self.request["configuration"]

    def test_the_runs_params_do_not_explore_by_default(self):
        self.assertEqual((self.params["max_samples"], self.params["neighbors_per_query"]), (50, 5))
        self.assertEqual(self.params["exploration_fraction"], 0.0)  # khai's default: no prompt bank needed

    def test_the_agent_chooses_text_scale_similarities_within_the_contract(self):
        with self.assertRaises(DecisionRequired) as raised:
            invoke(self.request)
        ask = raised.exception.ask
        self.assertEqual(ask.context["method"], "hybrid_mining")
        self.assertNotIn("chunk_size", ask.recommendation["mining"])
        validate_json(ask.recommendation, ask.answer_schema)
        mining = {
            **ask.recommendation["mining"],
            "min_similarity": 0.18,
            "hard_min_similarity": 0.0,
            "similarity_step": 0.02,
        }
        answer = {"schema_version": 1, "mining": mining, "epochs": 1}
        validate_json(answer, ask.answer_schema)
        result = invoke(self.request, answer)
        self.assertEqual(result["configuration"], {**mining, "chunk_size": self.params["chunk_size"]})
        for wrong in (
            {**mining, "chunk_size": 8},  # pinned
            {**mining, "top_k": 3},  # a neighbour selector's param
            {**mining, "exploration_fraction": 1.5},
        ):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_json({**answer, "mining": wrong}, ask.answer_schema)
        inconsistent = {**answer, "mining": {**mining, "hard_min_similarity": 0.5}}
        with self.assertRaisesRegex(ValueError, "similarities"):
            invoke(self.request, inconsistent)


class RoundAnalysisStepsTests(unittest.TestCase):
    """The round's gap step is the task analyzer (no model) for every method, and its mine request
    mines from that analysis: the saved gap report, the route step's seeds and the analyzed
    evaluation's proxy embeddings, so the proxy is neither analyzed nor encoded again."""

    @staticmethod
    def plan(gap_analysis, mining, embeddings=True):
        methods = {"gap_analysis": {"default": gap_analysis}, "mining": {"default": mining}}
        added, given = {}, {}
        spec = SimpleNamespace(analyzer="analyze.siglip2-pas.retrieval")
        slots = {"analysis_request": {"$from": "baseline", "path": ["analysis_request"]},
                 "checkpoint": {"sha256": "c"}, "routing": {"$from": "i1_route", "path": []}}
        if embeddings:
            slots[EMBEDDINGS_SLOT] = {"$from": "baseline", "path": ["embeddings"]}
        plan = SimpleNamespace(
            binding=SimpleNamespace(model="siglip2-pas", spec=spec),
            defaults=load({"methods": methods}), slots=slots,
            trained=[], dataset=lambda role: {"role": role},
            datasets={role: {"role": role} for role in ("proxy", "mining_pool", "benchmark")},
            add=lambda step, call, stops=(): added.__setitem__(step, call),
            give=lambda slot, step: given.__setitem__(slot, step))
        return plan, added, given

    def round(self, gap_analysis, mining, embeddings=True):
        plan, added, given = self.plan(gap_analysis, mining, embeddings)
        gear.STEPS["analyze"](plan, "i1_gap", {})
        plan.slots["report"] = {"$from": given["report"], "path": []}
        roles = {"query": "proxy", "pool": "mining_pool", "heldout": ["benchmark"]}
        gear.STEPS["mine"](plan, "i1_select", roles)
        return added

    def test_every_method_mines_from_the_rounds_analysis(self):
        for gap_analysis, mining in (("deterministic_v2", "deterministic_v2"), ("astra_attribute", "knn_embedding"),
                                     ("task_metrics", "knn_embedding")):
            with self.subTest(gap_analysis=gap_analysis, mining=mining):
                added = self.round(gap_analysis, mining)
                self.assertEqual(added["i1_gap"], ("analyze.siglip2-pas.retrieval",
                                                   {"$from": "baseline", "path": ["analysis_request"]}))
                mine = added["i1_select"][1]
                self.assertEqual(mine["report"], {"$from": "i1_gap", "path": ["provenance", "report"]})
                self.assertEqual(mine["routing"], {"$from": "i1_route", "path": []})
                self.assertEqual(mine["embeddings"], {"$from": "baseline", "path": ["embeddings"]})
                refs = {"checkpoint": REF, "proxy": REF, "pool": REF, "heldout": [REF], "report": REF,
                        "routing": {"decisions": []}, "embeddings": REF}
                validate_json({**mine, "schema_version": 1, **refs}, MINE_REQUEST_SCHEMA)

    def test_the_defaults_mine_25_per_seed_without_a_cap(self):
        mine = self.round("deterministic_v2", "deterministic_v2")["i1_select"][1]
        self.assertEqual(mine["configuration"], {"neighbors_per_query": 25, "max_samples": None})
        knn = self.round("astra_attribute", "knn_embedding")["i1_select"][1]
        self.assertEqual(knn["configuration"], {"top_k": 25, "max_samples": None, "similarity_threshold": -1.0})

    def test_without_the_evaluations_embeddings_mine_encodes_the_proxy_itself(self):
        mine = self.round("astra_attribute", "knn_embedding", embeddings=False)["i1_select"][1]
        self.assertNotIn("embeddings", mine)


class KeptEvaluationSlotsTests(unittest.TestCase):
    """``keep_best`` hands the next round the kept checkpoint's evaluation: its analysis request and its proxy
    embeddings; a ``predict`` step's analysis replaces them and carries no embeddings."""

    @staticmethod
    def plan():
        plan = StepPlan(runner=None, binding=SimpleNamespace(model="m", spec=SimpleNamespace()),
                        checkpoint={"sha256": "c"}, datasets={"proxy": REF}, kpi={}, scoring=None, snapshots={},
                        answerer=Answerer.POLICY)
        plan.slots.update({"accepted": {"$from": "baseline", "path": []},
                           "evaluation": {"$from": "i1_evaluate", "path": []}})
        return plan

    def test_keep_best_gives_the_kept_evaluations_analysis_and_embeddings(self):
        plan = self.plan()
        common.STEPS["keep_best"](plan, "i1_best", {})
        self.assertEqual(plan.slots["analysis_request"], {"$from": "i1_best", "path": ["evaluation", "analysis_request"]})
        self.assertEqual(plan.slots[EMBEDDINGS_SLOT], {"$from": "i1_best", "path": ["evaluation", "embeddings"]})

    def test_a_predict_step_replaces_the_analysis_and_drops_the_embeddings(self):
        plan = self.plan()
        common.STEPS["keep_best"](plan, "i1_best", {})
        plan.binding.spec.operations = ()
        common.STEPS["predict"](plan, "i2_predict", {"of": "checkpoint", "role": "proxy"})
        self.assertEqual(plan.slots["analysis_request"]["$from"], "i2_predict")
        self.assertNotIn(EMBEDDINGS_SLOT, plan.slots)


class PackageTests(unittest.TestCase):
    def test_the_package_exports_the_gear_tables(self):
        for name in ("GEAR", "STEPS", "PREPARE", "DEFAULTS", "register"):
            assert getattr(gear, name, None) is not None, name
        assert {"analyze", "check_pool", "route", "mine", "check", "augment", "generate",
                "auto_label", "verify"} == set(gear.STEPS)
        assert gear.PREPARE == {}  # the model mines in its own space: no embeddings to check first

    def test_every_step_type_is_in_the_data_gear_catalog(self):
        catalog = {name for name, step in catalog_steps().items() if step.gear == "data_gear"}
        assert set(gear.STEPS) <= catalog
