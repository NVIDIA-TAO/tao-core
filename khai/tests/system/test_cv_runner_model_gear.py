# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-loop workflows on the engine (SDD step order, what a stop ends), the KPI & Config checker
and the run's outcome. (A gear's rules - the fit ladder, the student search, the Pareto pick, the
failure modes and routing - are tested in its repository's ``tests/gear``.)"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from compute_jobs import CV_IMAGE, NO_CV_IMAGE
from cv_support import (
    MEASURED_EVAL,
    MINING_DEFT,
    SIMPLE,
    deft_runner,
    local_defaults,
    mgd_fixture,
    mining_workflows,
    non_learning_mgd_fixture,
)

from khai.core.cv.schema import ComponentSchemas
from khai.core.cv.vocab import COMPONENT_VERSION, Answerer, Branch, Comparison, ComponentId, Slot, StopCause
from khai.core.errors import KhaiError
from khai.harness.cv.errors import DecisionRequired
from khai.harness.cv.registries.workflows import (
    WorkflowRegistry,
    default_workflows,
    load_workflow,
)
from khai.harness.cv.runner import ComponentDescriptor, ComponentRegistry, build, output_of
from khai.harness.cv.runner.results import ResultScope, run_result
from khai.harness.cv.runner.run_spec import run_graph
from khai.harness.cv.runner.steps import BoundRunner, RunInputs, StepPlan, builder
from khai.harness.cv.runner.steps.checker import (
    STOP_CAUSES,
    Check,
    KpiChecker,
    Progress,
    bound,
    next_branch,
    resolve_kpi,
)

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
        self.assertEqual(self.order(compress.final), ["distill", "fit", "export", "compile", "student_eval"])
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
        with self.assertRaisesRegex(ValueError, "needs \\['exported'\\]"):
            load_workflow(loop)
        staged = {
            **{k: v for k, v in loop.items() if k not in ("baseline", "round", "rounds", "final")},
            "stages": [{"id": "model_gear", "final": loop["final"]}],
        }
        with self.assertRaises(ValueError):
            load_workflow(staged)  # stages are gone


class CheckerTests(unittest.TestCase):
    """The KPI & Config checker: the branch for each KPI x deployment case, then the coded stop rules."""

    def test_the_branch_for_each_kpi_and_deployment_case(self):
        # KPI met, latency to be met
        self.assertEqual(next_branch(checked(0.9))["branch"], Branch.SYSTEM_UNMET)
        met = next_branch(checked(0.9, deployment=None))  # no deployment: nothing to fit
        self.assertEqual((met["branch"], met["cause"]), (Branch.STOP, StopCause.KPI_TARGET_REACHED))
        no_limits = Check({"objectives": TASK_KPI["objectives"]}, {"m": 0.9}, DEPLOYMENT, Progress(1, 3))
        self.assertEqual(next_branch(no_limits)["branch"], Branch.STOP)
        self.assertEqual(next_branch(checked(0.1))["branch"], Branch.TASK_UNMET)  # KPI not met
        guarded = {
            **TASK_KPI,
            "guards": [*TASK_KPI["guards"], {"task": "t", "metric": "recall", "min": 0.3}],
        }
        # An in-task guard is part of the KPI
        self.assertEqual(
            next_branch(Check(guarded, {"m": 0.9, "recall": 0.1}, DEPLOYMENT, Progress(1, 3)))["branch"],
            Branch.TASK_UNMET,
        )
        last_round = next_branch(checked(0.9, deployment=None, progress=Progress(3, 3)))
        self.assertEqual(last_round["cause"], StopCause.KPI_TARGET_REACHED)  # the KPI rule comes first

    def test_the_coded_rules_that_end_the_loop(self):
        """Rounds, data and gain end the loop with a task_unmet outcome (another stage or model may
        still meet the KPI); the budget ends the plan."""
        cases = {
            Progress(3, 3): (Branch.TASK_UNMET, StopCause.GRAPH_COMPLETED),
            Progress(1, 3, selected=0): (Branch.TASK_UNMET, StopCause.ANNOTATED_POOL_EXHAUSTED),
            Progress(2, 3, kept=(True, False)): (Branch.TASK_UNMET, StopCause.NO_IMPROVEMENT),
            Progress(1, 3, time_left_s=0.0): (Branch.STOP, StopCause.BUDGET_EXHAUSTED),
            # the teacher's loop time: the loop ends as after its last round, the plan goes on
            Progress(1, 3, loop_time_left_s=0.0): (Branch.TASK_UNMET, StopCause.GRAPH_COMPLETED),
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
        self.assertEqual((going["branch"], going["cause"]), (Branch.TASK_UNMET, ""))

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
                self.assertEqual((verdict["branch"], verdict["cause"]), (Branch.TASK_UNMET, cause))
        ended = next_branch(checked(0.1, progress=Progress(2, 5, kept=(False, False), patience=2)))
        self.assertIn("last 2 rounds", ended["reasons"][0])

    def test_an_answer_is_bounded_by_the_coded_rules(self):
        answer = {"schema_version": 1, "rationale": "keep improving"}
        self.assertEqual(
            bound(checked(0.9), {**answer, "branch": "task_unmet"})["branch"], Branch.TASK_UNMET
        )
        stopped = bound(checked(0.1), {**answer, "branch": "stop"})
        self.assertEqual((stopped["branch"], stopped["cause"]), (Branch.STOP, StopCause.NO_IMPROVEMENT))
        ended = bound(checked(0.9, progress=Progress(3, 3)), {**answer, "branch": "task_unmet"})
        self.assertEqual(
            (ended["branch"], ended["cause"]), (Branch.TASK_UNMET, StopCause.GRAPH_COMPLETED)
        )
        for check, branch in (
            (checked(0.1), "system_unmet"),
            (checked(0.1, progress=Progress(1, 3, time_left_s=0.0)), "task_unmet"),
            (checked(0.9, deployment=None), "system_unmet"),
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
        self.assertEqual((policy["branch"], policy["schema_version"]), (Branch.SYSTEM_UNMET, 1))
        answered = KpiChecker().invoke_with_context(
            request,
            mock.Mock(
                control=mock.Mock(deadline=None, loop_deadline=None),
                decision={"schema_version": 1, "branch": "task_unmet"},
            ),
        )
        self.assertEqual(answered["branch"], Branch.TASK_UNMET)
        late = KpiChecker().invoke_with_context(
            {**request, "evaluation": {"metrics": {"m": 0.1}}},
            mock.Mock(control=mock.Mock(deadline=0.0, loop_deadline=None), decision=None),
        )
        self.assertEqual(late["cause"], StopCause.BUDGET_EXHAUSTED)  # the wall-time deadline passed

    def test_an_asking_checker_parks_with_the_verdict_as_recommendation_and_bounds_the_answer(self):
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
        self.assertEqual(ask.recommendation["branch"], Branch.SYSTEM_UNMET)
        bounded = KpiChecker().invoke_with_context(
            request,
            mock.Mock(
                control=mock.Mock(deadline=None, loop_deadline=None),
                decision={"schema_version": 1, "branch": "task_unmet"},
            ),
        )
        self.assertEqual(bounded["branch"], Branch.TASK_UNMET)

    def test_the_check_step_reads_the_round_and_a_verdict_with_a_cause_ends_the_loop(self):
        plan = toy_plan()
        plan.round, plan.rounds = 1, 3
        plan.slots[Slot.EVALUATION] = output_of("i1_evaluate")
        plan.slots["selection"] = output_of("i1_select")
        plan.slots[Slot.ACCEPTED] = output_of("baseline")
        builder("keep_best")(plan, "i1_best", {})
        builder("check")(plan, "i1_check", {"deployment": DEPLOYMENT})
        step = plan.steps[-1]
        self.assertEqual((step["component"], step["part"]), (ComponentId.KPI_CHECKER, "round"))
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
                ComponentId.KPI_CHECKER,
                {
                    "schema_version": 1,
                    "evaluation": output_of("evaluate"),
                    "kpi": TASK_KPI,
                    "progress": progress,
                    **({"deployment": deployment} if deployment else {}),
                },
            ),
            [
                {"path": ["cause"], "op": Comparison.EQ, "value": cause, "reason": cause}
                for cause in STOP_CAUSES
            ],
        )
        plan.add("next_round", ("increment", {"schema_version": 1, "value": 1}))
        plan.part = "final"
        plan.add("final", ("increment", {"schema_version": 1, "value": 10}))
        return self.runner.resume(self.runner.create({"schema_version": 1, "steps": plan.steps}))

    def test_a_verdict_with_a_cause_ends_the_rounds_with_it_and_the_final_steps_run(self):
        for metric, deployment, progress, branch, reason in (
            (0.9, DEPLOYMENT, {"round": 1, "rounds": 3}, "system_unmet", "kpi_target_reached"),
            (0.9, None, {"round": 1, "rounds": 3}, "stop", "kpi_target_reached"),
            (0.1, DEPLOYMENT, {"round": 3, "rounds": 3}, "task_unmet", "graph_completed"),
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






@unittest.skipUnless(CV_IMAGE, NO_CV_IMAGE)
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
            "workflow_version": 2 if workflow == MINING_DEFT["id"] else 1,
            "settings": settings,
            "methods": self.inputs["methods"],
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
            "embedding_space": self.inputs["embedding_space"],
            "deployment": DEPLOYMENT,
        }
        inputs = RunInputs(
            MINING_DEFT["id"],
            self.inputs["checkpoint"],
            self.inputs["datasets"],
            Answerer.POLICY,
            self.KPI,
            settings=settings,
            methods=self.inputs["methods"],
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

    def test_a_teacher_that_meets_the_kpi_with_deployment_limits_ends_with_a_system_unmet_outcome(self):
        self.runner, self.binding, self.inputs = mgd_fixture(self.root)
        run, result = self.run_spec(iterations=2)
        # The run ends here
        self.assertEqual((run["status"], run["reason"]), ("stopped", "kpi_target_reached"))
        self.assertEqual(self.runner.result(run["id"], "baseline_check")["branch"], "task_unmet")
        self.assertEqual(self.runner.result(run["id"], "i1_check")["branch"], "system_unmet")
        self.assertEqual(run["steps"]["i2_gap"]["status"], "skipped")
        self.assertEqual(
            (result["outcome"], result["kpi_status"], result["stop_reason"]),
            ("system_unmet", "met", "target_met"),
        )
        self.assertEqual(
            result["best_checkpoint"], self.runner.result(run["id"], "i1_train")["checkpoint"]
        )

    def test_a_round_without_gain_ends_the_run_with_a_task_unmet_outcome(self):
        self.runner, self.binding, self.inputs = non_learning_mgd_fixture(self.root)
        run, result = self.run_spec(iterations=2)
        # Contract reason: no_gain
        self.assertEqual((run["status"], run["reason"]), ("stopped", StopCause.NO_IMPROVEMENT.value))
        self.assertEqual(self.runner.result(run["id"], "i1_check")["cause"], StopCause.NO_IMPROVEMENT)
        self.assertEqual(
            (result["outcome"], result["kpi_status"], result["stop_reason"]),
            ("task_unmet", "unmet", "no_gain"),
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
