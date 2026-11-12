# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The model-architecture gear and the DEFT decision skeleton: one-loop workflows (SDD step order,
what a stop ends), the KPI & Config checker and the run's outcome, the fit ladder, the NAS
controller's search methods, Pareto, and steps that are not built yet failing at plan compilation."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness_cv_support import (
    KHAI_OP,
    MEASURED_EVAL,
    MINING_DEFT,
    NO_KHAI_OP,
    SIMPLE,
    deft_runner,
    local_defaults,
    mgd_fixture,
    mining_workflows,
    non_learning_mgd_fixture,
)

from khai.core.cv.schema import DECISION_POINTS, ComponentSchemas
from khai.core.cv.vocab import Answerer, Branch, Comparison, DecisionPoint, FitAction, Slot, StopCause
from khai.core.errors import KhaiError
from khai.harness.cv.registries.workflows import (
    WorkflowRegistry,
    default_workflows,
    load_workflow,
)
from khai.harness.cv.runner import ComponentDescriptor, ComponentRegistry, build, output_of
from khai.harness.cv.runner.decisions import DEFAULTS
from khai.harness.cv.runner.decisions.common import (
    Check,
    KpiChecker,
    Progress,
    bound,
    branch_stops,
    next_branch,
)
from khai.harness.cv.runner.decisions.common.checker import CHECKER, resolve_kpi
from khai.harness.cv.runner.decisions.data_gear import (
    ITERATION_SETTINGS,
    PATHS,
    check_answer,
    check_routes,
    default_routes,
    failure_modes,
)
from khai.harness.cv.runner.decisions.model_gear.ladder import (
    Ladder,
    first_rung,
    recommend,
)
from khai.harness.cv.runner.decisions.model_gear.ladder import (
    bound as bound_fit,
)
from khai.harness.cv.runner.decisions.model_gear.nas import (
    choose,
    family_members,
    pareto_front,
    propose,
)
from khai.harness.cv.runner.decisions.model_gear.nas.components import select_pareto
from khai.harness.cv.runner.results import ResultScope, run_result, usage_by_part
from khai.harness.cv.runner.run_spec import run_graph
from khai.harness.cv.runner.steps import STEPS, BoundRunner, RunInputs, StepPlan

KPI = {
    "objectives": [{"task": "t", "metric": "m", "direction": "maximize"}],
    "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
}


def student(sid, m, latency):
    return {
        "id": sid,
        "metrics": {"t": {"m": m}},
        "measured": {"latency_ms": latency},
        "checkpoint": {"id": sid},
    }


class LoopEngineTests(unittest.TestCase):
    """What a stop ends, on toy components: a baseline or round stop ends the rounds and the final
    steps still run (reading the latest value); a gate stop ends the run at once."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        registry = ComponentRegistry()
        registry.register_function(
            ComponentDescriptor(id="increment", version="1", kind="checker"),
            lambda r: {"schema_version": 1, "value": r["value"] + 1},
            ComponentSchemas(SIMPLE, SIMPLE),
        )
        self.runner = deft_runner(registry, Path(self.directory.name))

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    @staticmethod
    def step(sid, part, value):
        """One increment step in workflow ``part`` (``None``: a graph without parts)."""
        return {
            "id": sid,
            "component": "increment",
            "version": "1",
            **({"part": part} if part else {}),
            "input": value
            if isinstance(value, dict) and "$from" in value
            else {"schema_version": 1, "value": value},
        }

    @staticmethod
    def stopping(step, at):
        """``step`` that stops once its value reaches ``at``."""
        return {
            **step,
            "stop_if": [{"path": ["value"], "op": "gte", "value": at, "reason": f"stop_{step['id']}"}],
        }

    def run_graph(self, *steps):
        return self.runner.resume(self.runner.create({"schema_version": 1, "steps": list(steps)}))

    def test_a_round_stop_skips_the_rounds_and_the_final_steps_read_the_latest_value(self):
        # 4, reads i1
        run = self.run_graph(
            self.step("base", "baseline", 1),
            self.stopping(self.step("i1", "round", output_of("base")), 3),  # 3: ends the rounds
            self.step("i2", "round", output_of("i1")),  # skipped
            self.step("final", "final", output_of("i2", fallback=output_of("i1"))),
        )
        self.assertEqual((run["status"], run["reason"]), ("stopped", "stop_i1"))
        self.assertEqual(run["stop"], {"reason": "stop_i1", "step": "i1"})
        self.assertEqual(
            {k: v["status"] for k, v in run["steps"].items()},
            {"base": "completed", "i1": "completed", "i2": "skipped", "final": "completed"},
        )
        self.assertEqual(self.runner.result(run["id"], "final")["value"], 4)

    def test_a_gate_stop_ends_the_run_and_no_stop_completes_the_graph(self):
        gated = self.run_graph(
            self.stopping(self.step("gate", "gate", 1), 2),
            self.step("base", "baseline", 1),
            self.step("final", "final", 1),
        )
        self.assertEqual((gated["status"], gated["reason"]), ("stopped", "stop_gate"))
        self.assertEqual({gated["steps"][k]["status"] for k in ("base", "final")}, {"pending"})
        plain = self.run_graph(self.step("only", None, 1))
        self.assertEqual((plain["status"], plain["reason"]), ("succeeded", "graph_completed"))
        stopped = self.run_graph(
            self.stopping(self.step("only", None, 1), 2), self.step("next", None, 1)
        )
        self.assertEqual((stopped["status"], stopped["steps"]["next"]["status"]), ("stopped", "pending"))


TASK_KPI = {
    "objectives": [{"task": "t", "metric": "m", "direction": "maximize", "target": 0.5}],
    "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
}
DEPLOYMENT = {"device": "orin", "runtime": "trt"}
UNBUILT = ("augment", "generate", "auto_label", "verify")


def toy_plan():
    """A plan with a stand-in binding: enough for builders that only read slots, the KPI and options."""
    return StepPlan(
        None,
        mock.Mock(model="teacher"),
        checkpoint={"id": "teacher"},
        datasets={},
        kpi=TASK_KPI,
        scoring=None,
        snapshots={},
        answerer=Answerer.POLICY,
        defaults=local_defaults(),
        part="round",
    )


def checked(metric, deployment=DEPLOYMENT, progress=Progress(1, 3)):
    return Check(TASK_KPI, {"m": metric}, deployment, progress)


def rung(action, m, latency):
    return {"action": action, "metrics": {"m": m}, "measured": {"latency_ms": latency}}


class OneLoopWorkflowTests(unittest.TestCase):
    @staticmethod
    def order(section):
        return [step["step"] for step in section]

    def test_deft_and_compress_are_one_gear_each_in_the_sdd_order(self):
        workflows = default_workflows()
        deft, compress = workflows.get("deft"), workflows.get("compress")
        self.assertEqual(self.order(deft.baseline), ["evaluate", "check"])
        self.assertEqual(
            self.order(deft.round),
            [
                "check_pool",
                "predict",
                "analyze",
                "route",
                "mine",
                "augment",
                "generate",
                "auto_label",
                "verify",
                "train",
                "evaluate",
                "keep_best",
                "check",
            ],
        )
        self.assertEqual((deft.gate, deft.final), ((), ()))
        self.assertEqual(self.order(compress.gate), ["fit"])  # the compressed teacher first
        self.assertEqual(self.order(compress.baseline), ["evaluate"])
        self.assertEqual(
            self.order(compress.round),
            ["search_student", "measure_students", "distill", "student_eval", "keep_pareto"],
        )
        self.assertEqual(self.order(compress.final), ["distill", "fit", "compile", "student_eval"])
        self.assertTrue({"kpi-checker", "labeler", "verifier"} <= set(deft.component_kinds))
        self.assertTrue({"fitter", "student-searcher", "distiller"} <= set(compress.component_kinds))
        self.assertNotIn("train", compress.operations)  # model gear only
        # Data gear only
        self.assertFalse(set(deft.operations) & {"nas", "distill", "quantize", "compile"})

    def test_a_workflow_is_one_loop_and_is_checked_like_one(self):
        loop = {
            "id": "bad",
            "version": 1,
            "title": "t",
            "description": "d",
            "settings": {"deployment": {"type": "object"}},
            "baseline": [],
            "round": [],
            "rounds": 0,
            "final": [{"step": "compile", "deployment": {"$setting": "deployment"}}],
        }
        with self.assertRaisesRegex(ValueError, "needs \\['student'\\]"):
            load_workflow(loop)
        staged = {
            **{k: v for k, v in loop.items() if k not in ("baseline", "round", "rounds", "final")},
            "stages": [{"id": "model_gear", "final": loop["final"]}],
        }
        with self.assertRaises(ValueError):
            load_workflow(staged)  # stages are gone


class UnbuiltStepTests(unittest.TestCase):
    def test_every_unbuilt_step_fails_when_the_plan_compiles_naming_the_step(self):
        for step in UNBUILT:
            with self.subTest(step=step), self.assertRaises(KhaiError) as caught:
                STEPS[step](toy_plan(), f"x_{step}", {})
            self.assertEqual(caught.exception.code, "not_implemented")
            self.assertIn(f"Step {step} (x_{step})", str(caught.exception))

    def test_search_methods_are_checked_when_the_plan_compiles(self):
        options = {"candidates": 2, "strategy": "rule"}
        for method in ("weight_sharing", "agentic"):
            with self.subTest(method=method):
                with self.assertRaises(KhaiError) as refused:
                    STEPS["search_student"](
                        toy_plan(), "propose", {**options, "space": {"method": method}}
                    )
                self.assertEqual(refused.exception.code, "experimental_space")  # no opt-in
                with self.assertRaises(KhaiError) as unbuilt:
                    STEPS["search_student"](
                        toy_plan(),
                        "propose",
                        {**options, "space": {"method": method, "experimental": True}},
                    )
                self.assertEqual(unbuilt.exception.code, "not_implemented")  # opted in, not built yet
        plan = toy_plan()
        STEPS["search_student"](
            plan, "propose", {**options, "space": {"method": "catalog", "candidates": ["a"]}}
        )
        self.assertEqual(plan.steps[-1]["input"]["space"], {"method": "catalog", "candidates": ["a"]})


class CheckerTests(unittest.TestCase):
    """The KPI & Config checker: the branch for each KPI x deployment case, then the coded stop rules."""

    def test_the_branch_for_each_kpi_and_deployment_case(self):
        # KPI met, latency to be met
        self.assertEqual(next_branch(checked(0.9))["branch"], Branch.MODEL_GEAR)
        met = next_branch(checked(0.9, deployment=None))  # no deployment: nothing to fit
        self.assertEqual((met["branch"], met["cause"]), (Branch.STOP, StopCause.KPI_TARGET_REACHED))
        no_limits = Check({"objectives": TASK_KPI["objectives"]}, {"m": 0.9}, DEPLOYMENT, Progress(1, 3))
        self.assertEqual(next_branch(no_limits)["branch"], Branch.STOP)
        self.assertEqual(next_branch(checked(0.1))["branch"], Branch.DATA_GEAR)  # KPI not met
        guarded = {
            **TASK_KPI,
            "guards": [*TASK_KPI["guards"], {"task": "t", "metric": "recall", "min": 0.3}],
        }
        # An in-task guard is part of the KPI
        self.assertEqual(
            next_branch(Check(guarded, {"m": 0.9, "recall": 0.1}, DEPLOYMENT, Progress(1, 3)))["branch"],
            Branch.DATA_GEAR,
        )
        last_round = next_branch(checked(0.9, deployment=None, progress=Progress(3, 3)))
        self.assertEqual(last_round["cause"], StopCause.KPI_TARGET_REACHED)  # the KPI rule comes first

    def test_the_coded_rules_that_end_the_loop(self):
        """Rounds, data and gain end the data-gear loop with a data_gear outcome (another revision may
        still meet the KPI); the budget ends the plan."""
        cases = {
            Progress(3, 3): (Branch.DATA_GEAR, StopCause.GRAPH_COMPLETED),
            Progress(1, 3, selected=0): (Branch.DATA_GEAR, StopCause.ANNOTATED_POOL_EXHAUSTED),
            Progress(2, 3, kept=(True, False)): (Branch.DATA_GEAR, StopCause.NO_IMPROVEMENT),
            Progress(1, 3, time_left_s=0.0): (Branch.STOP, StopCause.BUDGET_EXHAUSTED),
            # the teacher's loop time: the loop ends as after its last round, the plan goes on
            Progress(1, 3, loop_time_left_s=0.0): (Branch.DATA_GEAR, StopCause.GRAPH_COMPLETED),
        }
        for progress, expected in cases.items():
            with self.subTest(expected=expected):
                verdict = next_branch(checked(0.1, progress=progress))
                self.assertEqual((verdict["branch"], verdict["cause"]), expected)
        timed_out = next_branch(checked(0.1, progress=Progress(1, 3, loop_time_left_s=-5.0)))
        self.assertIn("loop's time is used up", timed_out["reasons"][0])
        going = next_branch(
            checked(
                0.1,
                progress=Progress(
                    2, 3, kept=(False, True), selected=4, time_left_s=60.0, loop_time_left_s=60.0
                ),
            )
        )
        # The next round runs
        self.assertEqual((going["branch"], going["cause"]), (Branch.DATA_GEAR, ""))

    def test_the_no_gain_patience_lets_rounds_without_a_kept_candidate_go_on(self):
        """With a patience of 2, one iteration without a kept candidate lets the next iteration run;
        the second in a row ends the loop; a kept iteration in between starts the count again."""
        cases = {
            (False,): "",
            (True, False): "",
            (False, False): StopCause.NO_IMPROVEMENT,
            (False, True, False): "",
            (True, False, False): StopCause.NO_IMPROVEMENT,
        }
        for kept, cause in cases.items():
            with self.subTest(kept=kept):
                progress = Progress(len(kept), 5, kept=kept, selected=4, patience=2)
                verdict = next_branch(checked(0.1, progress=progress))
                self.assertEqual((verdict["branch"], verdict["cause"]), (Branch.DATA_GEAR, cause))
        ended = next_branch(checked(0.1, progress=Progress(2, 5, kept=(False, False), patience=2)))
        self.assertIn("last 2 rounds", ended["reasons"][0])

    def test_an_answer_is_bounded_by_the_coded_rules(self):
        answer = {"schema_version": 1, "rationale": "keep improving"}
        self.assertEqual(
            bound(checked(0.9), {**answer, "branch": "data_gear"})["branch"], Branch.DATA_GEAR
        )
        stopped = bound(checked(0.1), {**answer, "branch": "stop"})
        self.assertEqual((stopped["branch"], stopped["cause"]), (Branch.STOP, StopCause.NO_IMPROVEMENT))
        ended = bound(checked(0.9, progress=Progress(3, 3)), {**answer, "branch": "data_gear"})
        self.assertEqual(
            (ended["branch"], ended["cause"]), (Branch.DATA_GEAR, StopCause.GRAPH_COMPLETED)
        )
        for check, branch in (
            (checked(0.1), "model_gear"),
            (checked(0.1, progress=Progress(1, 3, time_left_s=0.0)), "data_gear"),
            (checked(0.9, deployment=None), "model_gear"),
        ):
            with self.subTest(branch=branch), self.assertRaises(KhaiError) as caught:
                bound(check, {**answer, "branch": branch})
            self.assertEqual(caught.exception.code, "invalid_arguments")
        with self.assertRaises(ValueError):
            bound(checked(0.1), {"schema_version": 1, "branch": "sideways"})

    def test_the_component_answers_itself_or_bounds_a_submitted_answer(self):
        request = {
            "evaluation": {"metrics": {"m": 0.9}},
            "kpi": TASK_KPI,
            "deployment": DEPLOYMENT,
            "progress": {"round": 1, "rounds": 3},
        }
        policy = KpiChecker().invoke_with_context(request, mock.Mock(control=None, decision=None))
        self.assertEqual((policy["branch"], policy["schema_version"]), (Branch.MODEL_GEAR, 1))
        answered = KpiChecker().invoke_with_context(
            request,
            mock.Mock(
                control=mock.Mock(deadline=None, loop_deadline=None),
                decision={"schema_version": 1, "branch": "data_gear"},
            ),
        )
        self.assertEqual(answered["branch"], Branch.DATA_GEAR)
        late = KpiChecker().invoke_with_context(
            {**request, "evaluation": {"metrics": {"m": 0.1}}},
            mock.Mock(control=mock.Mock(deadline=0.0, loop_deadline=None), decision=None),
        )
        self.assertEqual(late["cause"], StopCause.BUDGET_EXHAUSTED)  # the wall-time deadline passed

    def test_an_asking_checker_parks_with_the_verdict_as_recommendation_and_bounds_the_answer(self):
        from khai.harness.cv.errors import DecisionRequired

        request = {
            "evaluation": {"metrics": {"m": 0.9}},
            "kpi": TASK_KPI,
            "deployment": DEPLOYMENT,
            "progress": {"round": 1, "rounds": 3},
            "ask": True,
        }
        with self.assertRaises(DecisionRequired) as raised:
            KpiChecker().invoke_with_context(request, mock.Mock(control=None, decision=None))
        ask = raised.exception.ask
        self.assertEqual(ask.point, "next_branch")
        self.assertEqual(ask.recommendation["branch"], Branch.MODEL_GEAR)
        bounded = KpiChecker().invoke_with_context(
            request,
            mock.Mock(
                control=mock.Mock(deadline=None, loop_deadline=None),
                decision={"schema_version": 1, "branch": "data_gear"},
            ),
        )
        self.assertEqual(bounded["branch"], Branch.DATA_GEAR)

    def test_the_check_step_reads_the_round_and_a_verdict_with_a_cause_ends_the_loop(self):
        plan = toy_plan()
        plan.round, plan.rounds = 1, 3
        plan.slots[Slot.EVALUATION] = output_of("i1_evaluate")
        plan.slots[Slot.SELECTION] = output_of("i1_select")
        plan.slots[Slot.ACCEPTED] = output_of("baseline")
        STEPS["keep_best"](plan, "i1_best", {})
        STEPS["check"](plan, "i1_check", {"deployment": DEPLOYMENT})
        step = plan.steps[-1]
        self.assertEqual((step["component"], step["part"]), (CHECKER, "round"))
        self.assertEqual(
            step["input"]["progress"],
            {
                "round": 1,
                "rounds": 3,
                "kept": [output_of("i1_best", "accepted")],
                "patience": 1,
                "selected": output_of("i1_select", "count"),
            },
        )
        self.assertEqual(
            [(stop["path"], stop["op"], stop["reason"]) for stop in step["stop_if"]],
            [
                (["cause"], Comparison.EQ, cause)
                for cause in (
                    StopCause.KPI_TARGET_REACHED,
                    StopCause.BUDGET_EXHAUSTED,
                    StopCause.GRAPH_COMPLETED,
                    StopCause.ANNOTATED_POOL_EXHAUSTED,
                    StopCause.NO_IMPROVEMENT,
                )
            ],
        )


class CheckerRunTests(unittest.TestCase):
    """The checker as a component in the engine: a verdict with a cause ends the rounds; the final
    steps still run."""

    def setUp(self):
        from khai.core.cv.vocab import COMPONENT_VERSION

        self.directory = tempfile.TemporaryDirectory()
        registry = ComponentRegistry()
        metrics = {
            "type": "object",
            "additionalProperties": False,
            "required": ["schema_version", "metrics"],
            "properties": {"schema_version": {"const": 1}, "metrics": {"type": "object"}},
        }
        registry.register_function(
            ComponentDescriptor(id="toy.evaluate", version=COMPONENT_VERSION, kind="checker"),
            lambda r: {"schema_version": 1, "metrics": r["metrics"]},
            ComponentSchemas(metrics, metrics),
        )
        registry.register_function(
            ComponentDescriptor(id="increment", version=COMPONENT_VERSION, kind="checker"),
            lambda r: {"schema_version": 1, "value": r["value"] + 1},
            ComponentSchemas(SIMPLE, SIMPLE),
        )
        registry.register(KpiChecker())
        self.runner = deft_runner(registry, Path(self.directory.name))

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    def run_graph(self, metric, deployment, progress):
        plan = toy_plan()
        plan.part = "round"
        plan.add("evaluate", ("toy.evaluate", {"schema_version": 1, "metrics": {"m": metric}}))
        plan.add(
            "check",
            (
                CHECKER,
                {
                    "schema_version": 1,
                    "evaluation": output_of("evaluate"),
                    "kpi": TASK_KPI,
                    "progress": progress,
                    **({"deployment": deployment} if deployment else {}),
                },
            ),
            branch_stops(),
        )
        plan.add("next_round", ("increment", {"schema_version": 1, "value": 1}))
        plan.part = "final"
        plan.add("final", ("increment", {"schema_version": 1, "value": 10}))
        return self.runner.resume(self.runner.create({"schema_version": 1, "steps": plan.steps}))

    def test_a_verdict_with_a_cause_ends_the_rounds_with_it_and_the_final_steps_run(self):
        for metric, deployment, progress, branch, reason in (
            (0.9, DEPLOYMENT, {"round": 1, "rounds": 3}, "model_gear", "kpi_target_reached"),
            (0.9, None, {"round": 1, "rounds": 3}, "stop", "kpi_target_reached"),
            (0.1, DEPLOYMENT, {"round": 3, "rounds": 3}, "data_gear", "graph_completed"),
        ):
            with self.subTest(reason=reason, branch=branch):
                run = self.run_graph(metric, deployment, progress)
                self.assertEqual((run["status"], run["reason"]), ("stopped", reason))
                self.assertEqual(self.runner.result(run["id"], "check")["branch"], branch)
                self.assertEqual(
                    {k: v["status"] for k, v in run["steps"].items()},
                    {
                        "evaluate": "completed",
                        "check": "completed",
                        "next_round": "skipped",
                        "final": "completed",
                    },
                )

    def test_a_verdict_without_a_cause_lets_the_next_round_run(self):
        run = self.run_graph(0.1, DEPLOYMENT, {"round": 1, "rounds": 3})
        self.assertEqual((run["status"], run["reason"]), ("succeeded", "graph_completed"))
        self.assertEqual(run["steps"]["next_round"]["status"], "completed")


class LadderTests(unittest.TestCase):
    LADDER = Ladder(TASK_KPI)

    def test_the_coded_recommendation(self):
        self.assertEqual(recommend([], self.LADDER).action, FitAction.FP16)  # cheapest first
        # FP16 misses the KPI
        self.assertEqual(recommend([rung("fp16", 0.4, 30)], self.LADDER).action, FitAction.STOP)
        self.assertEqual(recommend([rung("fp16", 0.9, 60)], self.LADDER).action, FitAction.INT8)
        int8_slow = [rung("fp16", 0.9, 60), rung("int8", 0.9, 45)]
        # INT8 is the speed floor
        self.assertEqual(recommend(int8_slow, self.LADDER).action, FitAction.STUDENT)
        # Every limit holds
        self.assertEqual(recommend([rung("fp16", 0.9, 30)], self.LADDER).action, FitAction.STOP)
        int8_lossy = [rung("fp16", 0.9, 60), rung("int8", 0.4, 20)]
        self.assertEqual(recommend(int8_lossy, self.LADDER).action, FitAction.MIXED_PRECISION)
        # The ladder is exhausted
        self.assertEqual(
            recommend(
                [*int8_lossy, rung("mixed_precision", 0.45, 25), rung("qkd", 0.45, 22)], self.LADDER
            ).action,
            FitAction.STUDENT,
        )

    def test_the_plans_allowed_actions_are_respected(self):
        no_mixed = Ladder(
            TASK_KPI, (FitAction.FP16, FitAction.INT8, FitAction.QKD, FitAction.STUDENT, FitAction.STOP)
        )
        self.assertEqual(
            recommend([rung("fp16", 0.9, 60), rung("int8", 0.4, 20)], no_mixed).action, FitAction.QKD
        )
        no_student = Ladder(TASK_KPI, (FitAction.FP16, FitAction.INT8, FitAction.STOP))
        self.assertEqual(
            recommend([rung("fp16", 0.9, 60), rung("int8", 0.9, 45)], no_student).action, FitAction.STOP
        )
        self.assertEqual(
            recommend([], Ladder(TASK_KPI, (FitAction.INT8, FitAction.STOP))).action, FitAction.INT8
        )

    def test_an_answer_may_skip_a_rung_never_repeat_one(self):
        history, answer = [rung("fp16", 0.9, 60)], {"schema_version": 1}
        self.assertEqual(
            bound_fit(history, self.LADDER, {**answer, "action": "qkd"}).action, FitAction.QKD
        )
        self.assertEqual(
            bound_fit(history, self.LADDER, {**answer, "action": "stop"}).action, FitAction.STOP
        )
        no_qkd = Ladder(TASK_KPI, (FitAction.FP16, FitAction.INT8, FitAction.STOP))
        for ladder, action in ((self.LADDER, "fp16"), (no_qkd, "qkd")):
            with self.subTest(action=action), self.assertRaises(KhaiError) as caught:
                bound_fit(history, ladder, {**answer, "action": action})
            self.assertEqual(caught.exception.code, "invalid_arguments")

    def test_student_precision_picks_where_a_student_starts(self):
        self.assertEqual(
            first_rung({"schema_version": 1, "qkd": False}, self.LADDER).action, FitAction.FP16
        )
        self.assertEqual(
            first_rung({"schema_version": 1, "qkd": True}, self.LADDER).action, FitAction.QKD
        )
        with self.assertRaises(KhaiError):
            first_rung(
                {"schema_version": 1, "qkd": True}, Ladder(TASK_KPI, (FitAction.FP16, FitAction.STOP))
            )


class SearchTests(unittest.TestCase):
    MANIFESTS = {
        "t": {"id": "teacher", "family": "fam", "variants": ["teacher-s", "teacher-m"]},
        "o": {"id": "other", "family": "fam"},
        "f": {"id": "far", "family": "else"},
    }

    def test_catalog_walks_the_candidates_without_repeating(self):
        request = {
            "strategy": "rule",
            "model": "teacher",
            "space": {"method": "catalog", "candidates": ["a", "b", "c"]},
            "candidates": 2,
            "id_chars": 60,
        }
        first = propose(request, [])
        second = propose(request, [s["id"] for s in first])
        self.assertEqual([s["spec"]["variant"] for s in first + second], ["a", "b", "c"])

    def test_catalog_defaults_to_the_teachers_family_from_the_manifests(self):
        with mock.patch(
            "khai.harness.cv.runner.decisions.model_gear.nas.space.model_manifests",
            return_value=self.MANIFESTS,
        ):
            self.assertEqual(family_members("teacher"), ["teacher-s", "teacher-m", "other"])
            proposed = propose(
                {
                    "strategy": "rule",
                    "model": "teacher",
                    "space": {"method": "catalog"},
                    "candidates": 4,
                    "id_chars": 60,
                },
                [],
            )
            self.assertEqual(
                [s["spec"]["variant"] for s in proposed], ["teacher-s", "teacher-m", "other"]
            )
            with self.assertRaises(KhaiError) as caught:
                propose(
                    {
                        "strategy": "rule",
                        "model": "unknown",
                        "space": {"method": "catalog"},
                        "candidates": 1,
                        "id_chars": 60,
                    },
                    [],
                )
            self.assertEqual(caught.exception.code, "invalid_space")

    def test_experimental_methods_need_the_opt_in_and_guided_strategies_are_not_built(self):
        for space, code in (
            ({"method": "weight_sharing"}, "experimental_space"),
            ({"method": "agentic"}, "experimental_space"),
            ({"method": "agentic", "experimental": True}, "not_implemented"),
        ):
            with self.subTest(space=space), self.assertRaises(KhaiError) as caught:
                propose({"strategy": "rule", "model": "teacher", "space": space, "candidates": 1}, [])
            self.assertEqual(caught.exception.code, code)
        with self.assertRaises(KhaiError):
            propose(
                {
                    "strategy": "astra_direct",
                    "model": "teacher",
                    "space": {"method": "catalog", "candidates": ["a"]},
                    "candidates": 1,
                    "id_chars": 60,
                },
                [],
            )

    def test_guards_come_first_then_the_kpi_and_the_front_stops_improving(self):
        scores = [student("fast", 0.60, 20), student("good", 0.70, 35), student("best_slow", 0.80, 90)]
        self.assertEqual(choose(scores, KPI)["id"], "good")  # best_slow breaks the latency guard
        self.assertEqual(pareto_front(scores, KPI), ["fast", "good"])
        first = select_pareto({"scores": scores, "history": [], "kpi": KPI, "patience": 1})
        self.assertTrue(first["improved"] and first["guards_hold"])
        self.assertNotIn("shortfall", first)
        again = select_pareto(
            {"scores": [student("worse", 0.50, 30)], "history": [scores], "kpi": KPI, "patience": 1}
        )
        self.assertFalse(again["improved"])  # -> pareto_converged ends the search
        self.assertEqual(again["chosen"], "good")
        short = select_pareto(
            {"scores": [student("slow", 0.9, 90)], "history": [], "kpi": KPI, "patience": 1}
        )
        # Nothing fits: the coded student_shortfall
        self.assertEqual(short["shortfall"]["action"], "stop_with_best")


class DataGearDecisionTests(unittest.TestCase):
    REPORT = {
        "failures": [
            {"id": "f2", "kind": "missed", "slice": None, "rank": 2, "sample_ids": ["c"]},
            {"id": "f1", "kind": "confused", "slice": "small", "rank": 1, "sample_ids": ["a", "b"]},
        ]
    }

    def test_failure_modes_default_to_the_report_groups_and_answers_stay_inside_it(self):
        answer = failure_modes(self.REPORT)
        self.assertEqual(
            [(m["failure_id"], m["root_cause"]) for m in answer["failure_modes"]],
            [("f1", "unmapped_failure"), ("f2", "unmapped_failure")],
        )
        self.assertIs(check_answer(self.REPORT, answer), answer)
        self.assertIsNone(failure_modes({"failures": []}))
        bad = {
            "schema_version": 1,
            "failure_modes": [
                {"failure_id": "f1", "mode": "m", "root_cause": "label_noise", "samples": ["c"]}
            ],
        }
        with self.assertRaises(KhaiError):
            check_answer(self.REPORT, bad)  # samples of another group

    def test_routing_sends_each_kind_down_a_configured_path(self):
        self.assertEqual([path.value for path in PATHS], ["mine", "augment", "generate"])
        self.assertEqual(
            default_routes(["missed", "confused"], list(PATHS)), {"missed": "mine", "confused": "mine"}
        )
        self.assertEqual(default_routes(["missed"], [PATHS[1]]), {"missed": "augment"})
        answer = {"schema_version": 1, "routes": {"missed": "augment", "confused": "mine"}}
        self.assertEqual(check_routes(answer, ["missed", "confused"], list(PATHS)), answer["routes"])
        for routes in ({"missed": "generate", "confused": "mine"}, {"missed": "mine"}):
            with self.subTest(routes=routes), self.assertRaises(KhaiError):
                check_routes(
                    {"schema_version": 1, "routes": routes}, ["missed", "confused"], list(PATHS[:2])
                )


class ReportTests(unittest.TestCase):
    def test_the_search_report_and_per_part_usage(self):
        from khai.harness.cv.runner.decisions.model_gear.nas import Search, search_report

        teacher = {"uri": "file:///t", "sha256": "a" * 64, "schema": "model-checkpoint"}
        rounds = [
            [student("fast", 0.60, 20), student("good", 0.70, 35)],
            [student("best_slow", 0.80, 90)],
        ]
        for item in rounds[0] + rounds[1]:
            item["spec"] = {"variant": item["id"]}
            item.pop("checkpoint")
        search = Search(
            "run_1", teacher, DEPLOYMENT, "rule", {"method": "catalog"}, KPI, "pareto_converged"
        )
        document = search_report(search, rounds, chosen="good")
        self.assertEqual(document["front"], ["fast", "good"])
        self.assertEqual([s["round"] for s in document["students"]], [1, 1, 2])
        run = {
            "graph": {
                "steps": [
                    {"id": "a", "part": "baseline"},
                    {"id": "b", "part": "round"},
                    {"id": "c", "part": "round"},
                ]
            },
            "steps": {
                "a": {"status": "completed", "duration_seconds": 2.5},
                "b": {"status": "skipped"},
                "c": {"status": "pending"},
            },
        }
        self.assertEqual(
            usage_by_part(run, local_defaults()),
            {
                "baseline": {"seconds": 2.5, "completed": 1, "skipped": 0},
                "round": {"seconds": 0.0, "completed": 0, "skipped": 1},
            },
        )

    def test_every_decision_point_is_a_contract_with_a_coded_default(self):
        self.assertEqual(set(DECISION_POINTS), set(DecisionPoint))
        # every khai.core point, plus the harness's own iteration settings
        self.assertEqual(set(DEFAULTS), set(DecisionPoint) | {ITERATION_SETTINGS})
        DECISION_POINTS["pareto_pick"].check(
            {"schema_version": 1, "chosen": "good", "rationale": "fastest that holds"}
        )
        with self.assertRaises(ValueError):
            DECISION_POINTS["students"].check({"schema_version": 1, "students": []})


@unittest.skipUnless(KHAI_OP, NO_KHAI_OP)
class RunOutcomeOnTheFixtureTests(unittest.TestCase):
    """A data-gear run on the fixture ends with the checker's branch as its outcome
    (``RunResult.outcome``)."""

    KPI = {
        "objectives": [{"metric": "mean_expression_iou", "target": 0.99}],
        "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
    }

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    def spec(self, workflow, settings):
        return {
            "plan_id": "plan_t",
            "revision": 1,
            "decisions": {"answerer": "policy"},
            "workflow": workflow,
            "workflow_version": 1,
            "settings": settings,
            "binding": "mgd-cpu",
            "checkpoint": self.inputs["checkpoint"],
            "datasets": self.inputs["datasets"],
            "kpi": self.KPI,
        }

    def run_spec(self, iterations):
        """A mining-path DEFT run spec with a deployment, run to its end; returns (run, its CV
        RunResult)."""
        settings = {
            "iterations": iterations,
            "selection_policy": self.inputs["selection_policy"],
            "deployment": DEPLOYMENT,
        }
        inputs = RunInputs(
            MINING_DEFT["id"],
            self.inputs["checkpoint"],
            self.inputs["datasets"],
            Answerer.POLICY,
            self.KPI,
            settings=settings,
        )
        bound = BoundRunner(self.runner, self.binding)
        run = self.runner.run(build(bound, inputs, mining_workflows()))
        kpi = {
            "objectives": [
                {
                    "task": self.binding.profile,
                    "metric": "mean_expression_iou",
                    "direction": "maximize",
                    "target": 0.99,
                }
            ]
        }
        return run, run_result(
            self.runner.result(run["id"]),
            run,
            ResultScope({}, self.binding.profile, kpi, defaults=local_defaults()),
        )

    def test_compress_fails_at_compilation_naming_its_first_unbuilt_step(self):
        self.runner, self.binding, self.inputs = mgd_fixture(self.root)
        settings = {"deployment": DEPLOYMENT, "search_space": {"method": "catalog"}}
        with self.assertRaises(KhaiError) as caught:
            run_graph(BoundRunner(self.runner, self.binding), self.spec("compress", settings))
        self.assertEqual(caught.exception.code, "not_implemented")
        self.assertIn("Step fit ", str(caught.exception))  # no graph: nothing can run

    def test_a_teacher_that_meets_the_kpi_with_deployment_limits_ends_with_a_model_gear_outcome(self):
        self.runner, self.binding, self.inputs = mgd_fixture(self.root)
        run, result = self.run_spec(iterations=2)
        # The run ends here
        self.assertEqual((run["status"], run["reason"]), ("stopped", "kpi_target_reached"))
        self.assertEqual(self.runner.result(run["id"], "baseline_check")["branch"], "data_gear")
        self.assertEqual(self.runner.result(run["id"], "i1_check")["branch"], "model_gear")
        self.assertEqual(run["steps"]["i2_predict"]["status"], "skipped")
        self.assertEqual(
            (result["outcome"], result["kpi_status"], result["stop_reason"]),
            ("model_gear", "met", "target_met"),
        )
        self.assertEqual(
            result["best_checkpoint"], self.runner.result(run["id"], "i1_train")["checkpoint"]
        )

    def test_a_round_without_gain_ends_the_run_with_a_data_gear_outcome(self):
        self.runner, self.binding, self.inputs = non_learning_mgd_fixture(self.root)
        run, result = self.run_spec(iterations=2)
        # Contract reason: no_gain
        self.assertEqual((run["status"], run["reason"]), ("stopped", StopCause.NO_IMPROVEMENT.value))
        self.assertEqual(self.runner.result(run["id"], "i1_check")["cause"], StopCause.NO_IMPROVEMENT)
        self.assertEqual(
            (result["outcome"], result["kpi_status"], result["stop_reason"]),
            ("data_gear", "unmet", "no_gain"),
        )


class MeasuredDeploymentTests(unittest.TestCase):
    """``check_deployment`` times the bound model on the worker (``measure.local_gpu``; the CPU double
    here) and the run reports the measurement of its best checkpoint as the ``system`` task, which the
    KPI's guards read, only when it ran on the deployment's device (the CPU double: ``cpu``)."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.runner, self.binding, self.inputs = mgd_fixture(Path(self.directory.name))

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    def measured(self, guard_max, device="cpu"):
        kpi = {
            "objectives": [{"metric": "mean_expression_iou", "target": 0.0}],
            "guards": [{"task": "system", "metric": "latency_ms", "max": guard_max}],
        }
        inputs = RunInputs(
            MEASURED_EVAL["id"],
            self.inputs["checkpoint"],
            self.inputs["datasets"],
            Answerer.POLICY,
            kpi,
            settings={"deployment": {**DEPLOYMENT, "device": device}},
        )
        workflows = WorkflowRegistry([load_workflow(MEASURED_EVAL)])
        run = self.runner.run(build(BoundRunner(self.runner, self.binding), inputs, workflows))
        resolved = resolve_kpi(self.binding, kpi)
        return run, run_result(
            self.runner.result(run["id"]),
            run,
            ResultScope({}, self.binding.profile, resolved, defaults=local_defaults()),
        )

    def test_a_held_guard_makes_the_measured_checkpoint_meet_the_kpi(self):
        run, result = self.measured(guard_max=60_000)
        check = self.runner.result(run["id"], "latency")
        self.assertTrue(check["holds"])
        # Defaults: 10 + 100 runs
        self.assertEqual((check["method"], check["target"]["runs"]), ("local_gpu", 100))
        self.assertEqual((check["target"]["measured_on"], check["target"]["estimated"]), ("cpu", False))
        self.assertEqual(check["checkpoint"]["sha256"], result["best_checkpoint"]["sha256"])
        self.assertEqual(result["metrics"]["system"], check["measured"])
        self.assertGreater(result["metrics"]["system"]["latency_ms"], 0)
        self.assertEqual(result["kpi_status"], "met")

    def test_a_missed_guard_is_measured_and_leaves_the_kpi_unmet(self):
        run, result = self.measured(guard_max=1e-9)
        self.assertFalse(self.runner.result(run["id"], "latency")["holds"])
        self.assertGreater(result["metrics"]["system"]["latency_ms"], 1e-9)
        self.assertEqual(result["kpi_status"], "unmet")

    def test_a_measurement_on_another_device_leaves_the_guards_unjudged(self):
        run, result = self.measured(guard_max=60_000, device=DEPLOYMENT["device"])
        check = self.runner.result(run["id"], "latency")
        self.assertTrue(check["holds"] and check["target"]["estimated"])  # timed on cpu, not on orin
        self.assertNotIn("system", result["metrics"])
        self.assertNotEqual(result["kpi_status"], "met")


if __name__ == "__main__":
    unittest.main()
