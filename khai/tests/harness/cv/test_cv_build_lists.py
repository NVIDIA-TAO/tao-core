# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The generic step builder (``steps.build``): a step type's ``build`` list becomes ``plan.add`` /
``plan.give`` calls. Declarations come from ``workflows.declarations.installed`` — the same path the
host's ``Offers`` documents take."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

from describe_fixtures import declarations as fixture_declarations

from khai.core.cv.defaults import load
from khai.core.cv.vocab import Answerer
from khai.core.cv.workflows.declarations import BUILD_FORMS, installed
from khai.core.cv.workflows.steps import options
from khai.core.errors import KhaiError
from khai.harness.cv.runner import steps
from khai.harness.cv.runner.steps import StepPlan, build
from khai.harness.cv.runner.steps.checker import kpi_stop

GEAR_STATE = ("search_history", "trial_history")  # the names the toy gear's ``gear.yaml`` declares
# the installed value is the join of every described image's gears (``Offers.declarations``): the
# describe fixtures' catalog plus the toy gear, so the shipped defaults' workflow names still resolve
DECLARATIONS = {
    "gears": {
        **fixture_declarations().gears,
        "toy_gear": {
            # the gear's own run state: build lists read and record it beside the engine's
            "gear": {"name": "toy_gear", "title": "Toy gear", "state": list(GEAR_STATE)},
            "steps": {
                "toy_infer": {
                    "kind": "inferencer",
                    "operation": "infer",
                    "summary": "The toy infer step.",
                    "options": {
                        "role": {"type": "role", "default": "proxy"},
                        "of": {
                            "type": "slot",
                            "choices": ["checkpoint"],
                            "default": "checkpoint",
                        },
                    },
                    "needs": ["{of}"],
                    "gives": ["predictions"],
                    "build": [
                        {
                            "component": {"$operation": "infer"},
                            "request": {
                                "schema_version": 1,
                                "checkpoint": {"$slot": {"$option": "of"}},
                                "dataset": {"$dataset": {"$option": "role"}},
                                "extra": {"$setting": "extra_setting"},
                            },
                            "stop_if": [
                                {"path": ["count"], "equals": 0, "cause": "annotated_pool_exhausted"}
                            ],
                            "give": {"predictions": ["predictions"]},
                        }
                    ],
                },
                "toy_chain": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Two entries; the second reads the first's result.",
                    "build": [
                        {
                            "id": "first",
                            "component": "inspect.first",
                            "request": {"schema_version": 1, "trained": {"$state": "trained"}},
                        },
                        {
                            "component": "inspect.second",
                            "request": {
                                "schema_version": 1,
                                "earlier": {"$step": "first"},
                                "answerer_is_policy": {"$answerer": "policy"},
                                "analyzer": {"$binding": "analyzer"},
                            },
                            "give": {"report": []},
                        },
                    ],
                },
                "toy_missing": {"kind": "checker", "operation": None, "summary": "No build."},
                "toy_optional": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "A nullable option without a default, read by a build entry.",
                    "options": {
                        "epochs": {"type": "integer", "minimum": 1, "nullable": True},
                        "role": {"type": "role", "default": "proxy"},
                    },
                    "build": [
                        {
                            "component": "inspect.optional",
                            "request": {
                                "schema_version": 1,
                                "dataset": {"$dataset": {"$option": "role"}},
                                "epochs": {"$option": "epochs"},
                            },
                        }
                    ],
                },
                "toy_state": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Reads the run state the engine keeps.",
                    "build": [
                        {
                            "component": "inspect.state",
                            "request": {
                                "kpi": {"$state": "kpi"},
                                "scoring": {"$state": "scoring"},
                                "patience": {"$state": "patience"},
                                "history": {"$state": "search_history"},
                            },
                        }
                    ],
                },
                "toy_stop": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Stop rules from the KPI, switched by an option and by the answerer.",
                    "options": {"stop_at_kpi": {"type": "boolean", "default": True}},
                    "build": [
                        {
                            "component": "inspect.stop",
                            "stop_if": [
                                {"kpi": True, "when": {"$option": "stop_at_kpi"}},
                                {
                                    "path": ["count"],
                                    "equals": 0,
                                    "cause": "annotated_pool_exhausted",
                                    "when": {"$not": {"$answerer": "policy"}},
                                },
                            ],
                        }
                    ],
                },
                "toy_branch": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Two alternative entries: which one stays depends on a slot.",
                    "build": [
                        {
                            "when": {"$slot": "selection", "optional": True},
                            "component": "inspect.with",
                            "request": {"selected": {"$slot": "selection", "path": ["count"]}},
                        },
                        {
                            "when": {"$not": {"$slot": "selection", "optional": True}},
                            "component": "inspect.without",
                            "request": {"selected": []},
                        },
                    ],
                },
                "toy_named": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "A request key, a give slot and a give path named by an option.",
                    "options": {
                        "of": {
                            "type": "slot",
                            "choices": ["students", "student"],
                            "default": "students",
                        },
                        "tuning": {"type": "slot", "choices": ["hyperparameters"], "nullable": True},
                    },
                    "needs": ["{of}", "{tuning}"],
                    "gives": ["{of}", "{tuning}"],
                    "build": [
                        {
                            "component": "inspect.named",
                            "request": {
                                "{of}": {"$slot": "{of}"},
                                "{tuning}": {"$slot": "{tuning}"},
                                "nested": {"{of}": 1, "{tuning}": 2},
                            },
                            "give": {"{of}": ["out", "{of}"], "{tuning}": ["tuned"]},
                        }
                    ],
                },
                "toy_record": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Entries that append their result to run state.",
                    "options": {"again": {"type": "boolean", "default": True}},
                    "gives": ["report"],
                    "build": [
                        {
                            "component": "inspect.record",
                            "give": {"report": ["report"]},
                            "record": {
                                "kept": ["accepted"],
                                "search_history": ["scores"],
                                "trial_history": [],
                            },
                        },
                        {
                            "id": "again",
                            "when": {"$option": "again"},
                            "component": "inspect.record",
                            "record": {"kept": ["accepted", 0]},
                        },
                    ],
                },
                "toy_default": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Reads a site default.",
                    "build": [
                        {
                            "component": "inspect.default",
                            "request": {"cap": {"$default": ["limits", "graph_steps"]}},
                        }
                    ],
                },
                "toy_default_missing": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Reads a site default the site does not have.",
                    "build": [
                        {
                            "component": "inspect.default",
                            "request": {"value": {"$default": ["limits", "no_such_limit"]}},
                        }
                    ],
                },
                "toy_path": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Paths into references; null fields of nested mappings are left out.",
                    "options": {"deployment": {"type": "object", "nullable": True}},
                    "build": [
                        {"id": "first", "component": "inspect.first"},
                        {
                            "component": "inspect.path",
                            "request": {
                                "count": {"$slot": "selection", "path": ["count"]},
                                "earlier": {"$step": "first", "path": ["rows", 0]},
                                "guards": {"$state": "kpi", "path": ["guards"]},
                                "absent": {"$state": "kpi", "path": ["no_such_field"]},
                                "progress": {
                                    "round": {"$state": "round"},
                                    "selected": {
                                        "$slot": "no_such_slot",
                                        "optional": True,
                                        "path": ["count"],
                                    },
                                    "deeper": {"scoring": {"$state": "scoring"}},
                                },
                                "ask": {"$not": {"$answerer": "policy"}},
                                "deployment": {"$option": "deployment"},
                            },
                        },
                    ],
                },
                "toy_required_slot": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Reads a slot that must have been given.",
                    "build": [{"component": "c", "request": {"v": {"$slot": "selection"}}}],
                },
                "toy_dropped_step": {
                    "kind": "checker",
                    "operation": None,
                    "summary": "Reads the result of an entry its when dropped.",
                    "build": [
                        {"id": "first", "when": {"$answerer": "agent"}, "component": "c"},
                        {"component": "c", "request": {"v": {"$step": "first"}}},
                    ],
                },
                "toy_whole": {
                    "kind": "analyzer",
                    "operation": None,
                    "summary": "The request is one slot reference.",
                    "needs": ["analysis_request"],
                    "gives": ["report"],
                    "build": [
                        {
                            "component": {"$binding": "spec.analyzer"},
                            "request": {"$slot": "analysis_request"},
                            "give": {"report": []},
                        }
                    ],
                },
            },
            "workflows": {},
        }
    }
}


KPI = {
    "objectives": [{"task": "retrieval", "metric": "map", "direction": "maximize", "target": 0.9}],
    "guards": [{"metric": "latency_ms", "max": 20}],
}
SELECTION = {"$from": "i1_mine", "path": [], "else": {"$from": "mine0", "path": []}}


def _plan(**kw):
    """A StepPlan like the gear tests build one, with a binding that has a spec."""
    binding = SimpleNamespace(
        model="toy-model",
        pack="packs/toy",
        config={"lr": 0.01},
        spec=SimpleNamespace(analyzer="analyze.toy.referring", failure_kinds=("miss",)),
    )
    plan = StepPlan(
        None,
        binding,
        checkpoint={"$from": "teacher"},
        datasets={role: {"role": role} for role in ("proxy", "benchmark")},
        kpi=kw.get("kpi"),
        scoring=kw.get("scoring"),
        snapshots={},
        answerer=kw.get("answerer", Answerer.POLICY),
        defaults=load({"methods": {}}),
        provides=kw.get("provides") or {},
        settings=kw.get("settings", {}),
        patience=kw.get("patience", 1),
        state_names=frozenset(GEAR_STATE),
    )
    plan.slots["checkpoint"] = {"$from": "start", "path": []}
    plan.slots["analysis_request"] = {"$from": "predict", "path": ["analysis_request"]}
    plan.slots.update(deepcopy(kw.get("slots", {})))
    plan.trained = list(kw.get("trained", ()))
    if "search_history" in kw:
        plan.state["search_history"] = list(kw["search_history"])
    return plan


def _built(step, plan, **given):
    """Lay out toy step type ``step`` (id ``s``) on ``plan`` with the options ``given``."""
    with installed(DECLARATIONS):
        steps.builder(step)(plan, "s", options({"step": step, **given}))
    return plan


def _refused(entry, **declared):
    """The error of a catalog whose one step type has the build list ``[entry]``."""
    step = {"kind": "checker", "operation": None, "summary": "x", "build": [entry], **declared}
    try:
        gear = {"name": "g", "title": "G", "state": list(GEAR_STATE)}
        with installed({"gears": {"g": {"gear": gear, "steps": {"refused": step}}}}):
            steps.builder("refused")
    except ValueError as error:
        return str(error)
    raise AssertionError("the catalog was accepted")


class BuildListTests(unittest.TestCase):
    def test_a_build_list_lays_out_its_job_and_gives_its_slot(self):
        plan = _plan(settings={"extra_setting": "yes"})
        with installed(DECLARATIONS):
            steps.builder("toy_infer")(plan, "infer_1", {"of": "checkpoint", "role": "proxy"})
        step = plan.steps[-1]
        self.assertEqual(step["id"], "infer_1")
        self.assertEqual(step["component"], "infer.toy-model")
        self.assertEqual(step["input"]["checkpoint"], {"$from": "start", "path": []})
        self.assertEqual(step["input"]["dataset"], {"role": "proxy"})
        self.assertEqual(step["input"]["extra"], "yes")
        self.assertEqual(
            step["stop_if"],
            [{"path": ["count"], "op": "eq", "value": 0, "reason": "annotated_pool_exhausted"}],
        )
        self.assertEqual(plan.slots["predictions"], {"$from": "infer_1", "path": ["predictions"]})

    def test_a_null_resolved_field_is_left_out(self):
        plan = _plan(settings={})
        with installed(DECLARATIONS):
            steps.builder("toy_infer")(plan, "infer_1", {"of": "checkpoint", "role": "proxy"})
        self.assertNotIn("extra", plan.steps[-1]["input"])

    def test_state_is_copied_not_shared(self):
        plan = _plan(trained=["s1", "s2"])
        with installed(DECLARATIONS):
            steps.builder("toy_chain")(plan, "chain", {})
        request = plan.steps[0]["input"]
        self.assertEqual(request["trained"], ["s1", "s2"])
        plan.trained.append("s3")
        self.assertEqual(request["trained"], ["s1", "s2"])

    def test_step_and_answerer_and_binding_forms(self):
        plan = _plan()
        with installed(DECLARATIONS):
            steps.builder("toy_chain")(plan, "chain", {})
        first, second = plan.steps
        self.assertEqual(first["id"], "chain_first")
        self.assertEqual(second["id"], "chain")
        self.assertEqual(second["input"]["earlier"], {"$from": "chain_first", "path": []})
        self.assertIs(second["input"]["answerer_is_policy"], True)
        self.assertEqual(second["input"]["analyzer"], "analyze.toy.referring")
        self.assertEqual(plan.slots["report"], {"$from": "chain", "path": []})

    def test_a_whole_reference_request_and_spec_binding_component(self):
        plan = _plan()
        with installed(DECLARATIONS):
            steps.builder("toy_whole")(plan, "analyze_1", {})
        step = plan.steps[-1]
        self.assertEqual(step["component"], "analyze.toy.referring")
        self.assertEqual(step["input"], {"$from": "predict", "path": ["analysis_request"]})
        self.assertEqual(plan.slots["report"]["$from"], "analyze_1")

    def test_a_declared_step_without_build_is_not_built(self):
        plan = _plan()
        with installed(DECLARATIONS):
            with self.assertRaises(KhaiError) as raised:
                steps.builder("toy_missing")(plan, "missing", {})
        self.assertEqual(raised.exception.code, "not_implemented")
        self.assertIn("toy_missing", str(raised.exception))

    def test_a_declared_option_the_step_left_unset_reads_as_null(self):
        # ``workflows.steps.options`` fills defaults only: a nullable option without one is absent
        # from the resolved options when the workflow's step does not set it.
        with installed(DECLARATIONS):
            unset = options({"step": "toy_optional"})
            self.assertEqual(unset, {"role": "proxy"})
            plan = _plan()
            steps.builder("toy_optional")(plan, "optional", unset)
            self.assertEqual(
                plan.steps[-1]["input"], {"schema_version": 1, "dataset": {"role": "proxy"}}
            )
            plan = _plan()
            steps.builder("toy_optional")(plan, "optional", options({"step": "toy_optional", "epochs": 3}))
            self.assertEqual(plan.steps[-1]["input"]["epochs"], 3)

    def test_an_option_the_step_does_not_declare_is_refused_when_the_catalog_loads(self):
        error = _refused({"component": "inspect.typo", "request": {"value": {"$option": "rol"}}},
                         options={"role": {"type": "role", "default": "proxy"}})
        self.assertIn("refused build entry 0", error)
        self.assertIn("no such option", error)

    def test_an_unknown_state_is_refused_when_the_catalog_loads(self):
        error = _refused({"component": "c", "request": {"v": {"$state": "selection_source"}}})
        self.assertIn("run state", error)
        self.assertIn("search_history", error)

    def test_the_builder_resolves_exactly_the_declared_forms(self):
        self.assertEqual(set(build._FORMS), BUILD_FORMS)


class OperationComponentTests(unittest.TestCase):
    def test_the_component_is_the_bound_models_operation(self):
        plan = _built("toy_infer", _plan())
        self.assertEqual(plan.steps[-1]["component"], "infer.toy-model")

    def test_a_dataset_role_the_run_lacks_names_the_step_and_the_form(self):
        with self.assertRaisesRegex(
            ValueError, r"Step toy_infer \(s\): build reference \{\$dataset: mining_pool\}"
        ):
            _built("toy_infer", _plan(), role="mining_pool")

    def test_an_operation_of_a_gears_own_name_is_the_bound_models_component(self):
        """tao-khai lists no closed set of model operations: any name lays out as the bound
        model's component of that operation, which exists when its image offers it."""
        entry = {"component": {"$operation": "levitate"}}
        step = {"kind": "checker", "operation": None, "summary": "x", "build": [entry]}
        gear = {"name": "g", "title": "G", "state": list(GEAR_STATE)}
        plan = _plan()
        with installed({"gears": {"g": {"gear": gear, "steps": {"toy_levitate": step}}}}):
            steps.builder("toy_levitate")(plan, "s", options({"step": "toy_levitate"}))
        self.assertEqual(plan.steps[-1]["component"], "levitate.toy-model")
        refused = _refused({"component": {"$operation": 7}})
        self.assertIn("7 is not the name of a model operation", refused)


class CapabilityTests(unittest.TestCase):
    """A ``{capability: name, of: bound_model}`` build entry resolves to the operation the bound
    model's image published for the capability (``capabilities.provides``)."""

    def _laid_out(self, entry, **plan_kw):
        step = {"kind": "checker", "operation": None, "summary": "x", "build": [entry]}
        gear = {"name": "g", "title": "G", "state": list(GEAR_STATE)}
        plan = _plan(**plan_kw)
        with installed({"gears": {"g": {"gear": gear, "steps": {"capable": step}}}}):
            steps.builder("capable")(plan, "s", options({"step": "capable"}))
        return plan

    def test_a_capability_entry_is_the_published_operations_component(self):
        provides = {"score": {"operation": "score", "bound": "model",
                              "request": "khai/mining-score-request@1",
                              "gives": "khai/mining-scores@1"}}
        plan = self._laid_out(
            {"capability": "score", "of": "bound_model", "request": {"checkpoint": {"$slot": "checkpoint"}}},
            provides=provides,
        )
        self.assertEqual(plan.steps[-1]["component"], "score.toy-model")
        self.assertEqual(
            plan.steps[-1]["input"], {"checkpoint": {"$from": "start", "path": []}}
        )

    def test_a_capability_the_site_does_not_provide_is_refused_when_laid_out(self):
        provides = {"embed": {"operation": "embed", "bound": "model"}}
        with self.assertRaisesRegex(KhaiError, "capability") as raised:
            self._laid_out({"capability": "score", "of": "bound_model"}, provides=provides)
        self.assertEqual(raised.exception.code, "capability_not_offered")
        self.assertIn("score", str(raised.exception))

    def test_a_capability_needs_a_bound_model(self):
        plan = _plan(provides={"score": {"operation": "score", "bound": "model"}})
        plan.binding = None
        step = {"kind": "checker", "operation": None, "summary": "x",
                "build": [{"capability": "score", "of": "bound_model"}]}
        gear = {"name": "g", "title": "G", "state": list(GEAR_STATE)}
        with installed({"gears": {"g": {"gear": gear, "steps": {"capable": step}}}}):
            with self.assertRaises(KhaiError) as raised:
                steps.builder("capable")(plan, "s", options({"step": "capable"}))
        self.assertEqual(raised.exception.code, "capability_not_offered")

    def test_the_catalog_checks_the_capability_forms_shape(self):
        refused = _refused({"capability": "score"})
        self.assertIn("of", refused)  # ``of`` is required and is bound_model
        refused = _refused({"capability": "score", "of": "some_model"})
        self.assertIn("bound_model", refused)
        refused = _refused({"capability": "", "of": "bound_model"})
        self.assertIn("at least 1 character", refused)


class StateTests(unittest.TestCase):
    def test_the_kpi_scoring_patience_and_search_history_are_read(self):
        history = [{"$from": "i1_score", "path": ["scores"]}]
        plan = _plan(kpi=KPI, scoring={"threshold": 0.5}, patience=3, search_history=history)
        request = _built("toy_state", plan).steps[-1]["input"]
        self.assertEqual(
            request,
            {"kpi": KPI, "scoring": {"threshold": 0.5}, "patience": 3, "history": history},
        )

    def test_the_state_is_a_copy_and_null_state_is_left_out(self):
        plan = _built("toy_state", _plan(kpi=deepcopy(KPI), search_history=[]))
        request = plan.steps[-1]["input"]
        self.assertEqual(sorted(request), ["history", "kpi", "patience"])
        plan.kpi["guards"].clear()
        plan.state["search_history"].append("later")
        self.assertEqual(request["kpi"], KPI)
        self.assertEqual(request["history"], [])

    def test_a_gears_state_is_null_until_a_step_sets_it(self):
        plan = _built("toy_state", _plan(kpi=KPI))
        self.assertEqual(plan.state, {"search_history": None, "trial_history": None})
        self.assertNotIn("history", plan.steps[-1]["input"])


class StopRuleTests(unittest.TestCase):
    def test_a_kpi_item_expands_to_the_kpi_stop_rules(self):
        plan = _built("toy_stop", _plan(kpi=KPI))
        self.assertEqual(plan.steps[-1]["stop_if"], kpi_stop(KPI))
        self.assertEqual(plan.steps[-1]["stop_if"][0]["reason"], "kpi_target_reached")

    def test_a_kpi_without_a_target_makes_no_rule(self):
        untargeted = {"objectives": [{"task": "retrieval", "metric": "map", "direction": "maximize"}]}
        plan = _built("toy_stop", _plan(kpi=untargeted))
        self.assertNotIn("stop_if", plan.steps[-1])

    def test_when_drops_a_stop_item_whose_option_is_false(self):
        plan = _built("toy_stop", _plan(kpi=KPI), stop_at_kpi=False)
        self.assertNotIn("stop_if", plan.steps[-1])

    def test_when_keeps_a_stop_item_whose_condition_holds(self):
        plan = _built("toy_stop", _plan(kpi=KPI, answerer=Answerer.AGENT), stop_at_kpi=False)
        self.assertEqual(
            plan.steps[-1]["stop_if"],
            [{"path": ["count"], "op": "eq", "value": 0, "reason": "annotated_pool_exhausted"}],
        )

    def test_a_kpi_item_without_a_kpi_names_the_step_and_the_form(self):
        with self.assertRaisesRegex(ValueError, r"Step toy_stop \(s\): build stop_if \{kpi: true\}"):
            _built("toy_stop", _plan())

    def test_a_kpi_item_that_is_not_true_is_refused(self):
        self.assertIn("the value is true", _refused({"component": "c", "stop_if": [{"kpi": False}]}))


class WhenTests(unittest.TestCase):
    def test_the_entry_whose_when_holds_is_the_steps_own_job(self):
        plan = _built("toy_branch", _plan(slots={"selection": SELECTION}))
        self.assertEqual([step["id"] for step in plan.steps], ["s"])
        self.assertEqual(plan.steps[0]["component"], "inspect.with")

    def test_the_other_entry_stays_when_the_condition_is_null(self):
        plan = _built("toy_branch", _plan())
        self.assertEqual([step["id"] for step in plan.steps], ["s"])
        self.assertEqual(plan.steps[0]["component"], "inspect.without")
        self.assertEqual(plan.steps[0]["input"], {"selected": []})

    def test_a_reference_to_a_dropped_entry_names_the_step_and_the_form(self):
        with self.assertRaisesRegex(
            ValueError, r"Step toy_dropped_step \(s\): build reference \{\$step: first\}"
        ):
            _built("toy_dropped_step", _plan())

    def test_a_when_that_is_not_a_reference_is_refused(self):
        self.assertIn("is not a {$form: operand} reference", _refused({"component": "c", "when": True}))


class NamedByAnOptionTests(unittest.TestCase):
    SLOTS = {"students": {"$from": "search", "path": ["students"]},
             "student": {"$from": "pareto", "path": ["student"]}}

    def test_a_request_key_a_give_slot_and_a_give_path_take_the_options_value(self):
        for of in ("students", "student"):
            plan = _built("toy_named", _plan(slots=self.SLOTS), of=of)
            self.assertEqual(
                plan.steps[-1]["input"], {of: self.SLOTS[of], "nested": {of: 1}}
            )
            self.assertEqual(
                plan.slots[of], {"$from": "s", "path": ["out", of], "else": self.SLOTS[of]}
            )

    def test_a_name_whose_option_is_null_is_left_out(self):
        plan = _built("toy_named", _plan(slots=self.SLOTS))
        self.assertNotIn(None, plan.steps[-1]["input"])
        self.assertNotIn(None, plan.slots)
        self.assertNotIn("hyperparameters", plan.slots)

    def test_a_name_whose_option_is_set_is_used(self):
        slots = {**self.SLOTS, "hyperparameters": {"$from": "trial", "path": []}}
        plan = _built("toy_named", _plan(slots=slots), tuning="hyperparameters")
        self.assertEqual(plan.steps[-1]["input"]["hyperparameters"], slots["hyperparameters"])
        self.assertEqual(plan.steps[-1]["input"]["nested"], {"students": 1, "hyperparameters": 2})
        self.assertEqual(plan.slots["hyperparameters"]["path"], ["tuned"])

    def test_a_placeholder_for_an_undeclared_option_is_refused(self):
        for entry in (
            {"component": "c", "request": {"{off}": 1}},
            {"component": "c", "give": {"{off}": []}},
            {"component": "c", "give": {"report": ["{off}"]}},
            {"component": "c", "request": {"v": {"$slot": "{off}"}}},
        ):
            self.assertIn("option 'off': the step type declares no such option", _refused(entry))


class RecordTests(unittest.TestCase):
    def test_an_entry_appends_its_result_to_the_run_state_it_names(self):
        plan = _plan()
        plan.kept.append("earlier")
        _built("toy_record", plan)
        self.assertEqual(
            plan.kept,
            [
                "earlier",
                {"$from": "s", "path": ["accepted"]},
                {"$from": "s_again", "path": ["accepted", 0]},
            ],
        )
        self.assertEqual(plan.state["search_history"], [{"$from": "s", "path": ["scores"]}])
        self.assertEqual(plan.state["trial_history"], [{"$from": "s", "path": []}])
        self.assertEqual(plan.slots["report"], {"$from": "s", "path": ["report"]})

    def test_a_dropped_entry_records_nothing(self):
        plan = _built("toy_record", _plan(), again=False)
        self.assertEqual(plan.kept, [{"$from": "s", "path": ["accepted"]}])
        self.assertEqual([step["id"] for step in plan.steps], ["s"])

    def test_an_unknown_run_state_list_is_refused(self):
        error = _refused({"component": "c", "record": {"bogus": ["sample_ids"]}})
        self.assertIn(
            "record bogus: the run-state lists are kept, search_history, trained, trial_history",
            error,
        )


class DefaultTests(unittest.TestCase):
    def test_a_site_default_is_read(self):
        plan = _built("toy_default", _plan())
        self.assertEqual(plan.steps[-1]["input"], {"cap": plan.defaults["limits"]["graph_steps"]})

    def test_a_default_the_site_lacks_names_the_step_and_the_form(self):
        with self.assertRaisesRegex(
            ValueError,
            r"Step toy_default_missing \(s\): build reference \{\$default: .*no_such_limit",
        ):
            _built("toy_default_missing", _plan())

    def test_a_default_that_is_not_a_path_is_refused(self):
        error = _refused({"component": "c", "request": {"v": {"$default": "limits"}}})
        self.assertIn("is not a path into the site defaults", error)


class PathAndOptionalTests(unittest.TestCase):
    def _request(self, **kw):
        plan = _plan(kpi=KPI, slots={"selection": SELECTION}, **kw)
        return _built("toy_path", plan).steps[-1]["input"]

    def test_a_path_on_a_result_reference_extends_it_without_its_fallback(self):
        request = self._request()
        self.assertEqual(request["count"], {"$from": "i1_mine", "path": ["count"]})
        self.assertEqual(request["earlier"], {"$from": "s_first", "path": ["rows", 0]})

    def test_a_path_on_a_value_walks_it_and_an_absent_path_is_null(self):
        request = self._request()
        self.assertEqual(request["guards"], KPI["guards"])
        self.assertNotIn("absent", request)

    def test_an_optional_slot_no_step_gave_is_null_and_its_nested_field_is_left_out(self):
        request = self._request()
        self.assertEqual(request["progress"], {"round": 0, "deeper": {}})

    def test_not_negates_and_a_false_field_is_kept(self):
        self.assertIs(self._request()["ask"], False)
        self.assertIs(self._request(answerer=Answerer.AGENT)["ask"], True)

    def test_a_value_a_reference_resolves_to_is_passed_whole(self):
        deployment = {"device": "orin", "precision": None}
        plan = _plan(kpi=KPI, slots={"selection": SELECTION})
        _built("toy_path", plan, deployment=deployment)
        self.assertEqual(plan.steps[-1]["input"]["deployment"], deployment)

    def test_a_slot_no_step_gave_names_the_step_and_the_form(self):
        with self.assertRaisesRegex(
            ValueError, r"Step toy_required_slot \(s\): build reference \{\$slot: selection\}"
        ):
            _built("toy_required_slot", _plan())

    def test_optional_on_another_form_and_an_unknown_reference_field_are_refused(self):
        error = _refused({"component": "c", "request": {"v": {"$state": "kpi", "optional": True}}})
        self.assertIn("only {$slot: name} may be optional", error)
        error = _refused({"component": "c", "request": {"v": {"$slot": "report", "default": []}}})
        self.assertIn("with only optional and path beside it", error)


if __name__ == "__main__":
    unittest.main()
