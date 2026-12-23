# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear's decisions run in its image: the toy gear (``tests/fixtures/toy_gear/describe.json``)
declares a decision point and a step laid out by a ``layout`` decision, and both are answered by
``decide`` Jobs on the scripted backend — no gear package is installed and no rule of the toy gear
runs in this process.

* ``runner.decisions.RemoteDecision``: the decision's Job, parking on its ``pending`` question,
  the same Job again with the answer, ``ask: false`` under the policy answerer, cancel and a crash
  while parked.
* ``runner.steps.layout``: the layout's Job at graph-build time, its state stored before its
  entries are resolved, the laid-out Jobs running, and a layout outside its contract refused.
"""

import contextlib
import json
import tempfile
import unittest
from pathlib import Path

from describe_fixtures import declarations as fixture_declarations
from describe_fixtures import model_registry
from harness_cv_support import local_defaults, revision_operations
from scripted_jobs import ScriptedJobs, dataset_reference

from khai.core.cv.container import RESULT_FILE, JobState, JobStatus
from khai.core.cv.vocab import Answerer
from khai.core.cv.workflows.declarations import LAYOUT_STATE, declarations
from khai.core.cv.workflows.declarations import installed as install_declarations
from khai.harness.cv.offers import ImageRouting, Offers
from khai.harness.cv.registries.models import BindingRequest
from khai.harness.cv.registries.workflows import WorkflowRegistry, default_workflows, resolve_workflow
from khai.harness.cv.runner.compose import default_registry, register_model
from khai.harness.cv.runner.engine import Runner, RunnerOptions
from khai.harness.cv.runner.operations import OperationFailed
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.steps.plan import RunInputs
from khai.harness.cv.runner.workflows import build
from khai.harness.cv.runner.workspace import WorkspaceProviders

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "toy_gear" / "describe.json"
MODEL = "siglip2-pas"
WORKFLOWS = ("toy_decision_flow", "toy_layout_flow")
LEFT = {"schema_version": 1, "choice": "left"}
RIGHT = {"schema_version": 1, "choice": "right"}
SEEN = [["seen-1"]]  # the run state the toy layout sets


def toy_document() -> dict:
    """The toy gear's describe document."""
    document = json.loads(FIXTURE.read_text())
    # The mixed fixture site uses the data image's checker, not a second toy declaration.
    document["capabilities"]["gears"]["toy_gear"]["components"].pop("inspect.pool.remaining", None)
    return document


def toy_declarations() -> dict:
    """The toy document's declarations joined over the described images' catalog (as the host's
    ``Offers.declarations()`` joins every described image's gears)."""
    gears = dict(fixture_declarations().gears)
    gears.update(toy_document()["capabilities"]["gears"])
    return {"gears": gears}


def choose(decide):
    """``toy.choose`` as its image answers it: the submitted answer, else the question when the
    request may ask, else the gear's own default."""
    declared = toy_document()["capabilities"]["gears"]["toy_gear"]["gear"]["decisions"]["toy_choice"]
    if decide.get("answer") is not None:
        return {"decision": dict(decide["answer"]), "reason": "the submitted answer"}
    if not decide["ask"]:
        return {"decision": dict(LEFT), "reason": "the toy gear's default"}
    pending = {
        "point": "toy_choice",
        "question": f"Which side of {decide['input']['subject']}?",
        "answer_schema": declared["answer"],
        "recommendation": dict(LEFT),
        "context": {"subject": decide["input"]["subject"]},
    }
    return {"pending": pending}


def lay_out(decide):
    """``toy.layout`` as its image answers it: one pool check per ``defaults.checks``, each
    excluding what the state it returns holds. Option ``mode`` scripts the broken layouts and
    the ``prepare`` part (``prepare``: an embeddings check of the proxy snapshot first).
    """
    state, mode = decide["input"]["state"], decide["input"]["options"]["mode"]
    if mode == "pending":
        return choose({**decide, "ask": True, "input": {"subject": "layouts"}})
    request = {
        "schema_version": 1,
        "pool": {"$dataset": {"$option": "pool"}},
        "exclude": {"$state": "toy_seen"},
    }
    entries = [{"component": "inspect.pool.remaining", "request": request}]
    entries += [{**entries[0], "id": f"again{n}"} for n in range(1, state["defaults"]["checks"])]
    name = "toy_notes" if mode == "undeclared" else "toy_seen"
    layout = {"schema_version": 1, "build": entries, "state": {name: SEEN}}
    if mode == "prepare":
        layout["prepare"] = [
            {
                "operation": "check_embeddings",
                "options": {"datasets": [state["datasets"]["proxy"]], "space": "toy-space"},
            }
        ]
    return {"decision": layout, "reason": f"{len(entries)} pool checks"}


def pool_report(request):
    """The pool check's result document."""
    return {"schema_version": 1, "count": 3, "identity_policy": "sample_id"}


class FailingJobs(ScriptedJobs):
    """``ScriptedJobs`` whose Jobs of an operation named in ``failing`` end failed with the
    given error (``{operation: error}``): a text is the backend's error, a mapping the error
    document the worker wrote in the Job's ``result.json``.
    """

    def __init__(self, *args, **kwargs):
        self.failing = kwargs.pop("failing", {})
        super().__init__(*args, **kwargs)

    def status(self, request):
        status = super().status(request)
        if status is None or request["operation"] not in self.failing:
            return status
        error = self.failing[request["operation"]]
        if isinstance(error, str):
            return JobStatus(JobState.FAILED, error=error)
        result = {"status": "failed", "error": error}
        (self.outputs(request) / RESULT_FILE).write_text(json.dumps(result))
        return JobStatus(JobState.FAILED)


class ToyRun(unittest.TestCase):
    """A runner over the toy declarations and the scripted backend."""

    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(install_declarations(toy_declarations()))
        self.holder = tempfile.TemporaryDirectory()
        self.addCleanup(self.holder.cleanup)
        self.root = Path(self.holder.name)
        decisions = {"toy.choose": choose, "toy.layout": lay_out}
        self.jobs = FailingJobs(self.root / "compute", decisions, {"profile": pool_report})
        self.runner = self.open_runner()
        (self.root / "initial.pth").write_bytes(b"toy gear checkpoint\n")
        self.checkpoint = self.runner.artifacts.put_file(self.root / "initial.pth", "model-checkpoint")
        registry = default_workflows()
        self.workflows = WorkflowRegistry([resolve_workflow(name, registry) for name in WORKFLOWS])

    def open_runner(self) -> Runner:
        """A runner over the same state and Jobs (a second one is the process after a crash)."""
        models = model_registry()
        registry = default_registry(models)
        self.binding = register_model(registry, BindingRequest(model=MODEL), models)
        providers = WorkspaceProviders(self.root / "state", defaults=local_defaults())
        operations = revision_operations(providers, self.jobs, ("plan_toy", 1))
        runner = Runner(registry, providers, RunnerOptions(operations=operations, defaults=local_defaults()))
        self.addCleanup(runner.close)
        return runner

    def graph(self, workflow, answerer=Answerer.POLICY, settings=None):
        """The compiled graph of ``workflow``."""
        inputs = RunInputs(
            workflow=workflow,
            checkpoint=self.checkpoint,
            datasets={"proxy": dataset_reference(self.root, "proxy")},
            answerer=answerer,
            settings=settings,
        )
        return build(BoundRunner(self.runner, self.binding), inputs, self.workflows)

    def parked(self) -> str:
        """A ``toy_decision_flow`` run under the agent answerer, parked on the decision."""
        key = self.runner.create(self.graph("toy_decision_flow", Answerer.AGENT))
        self.assertEqual(self.runner.resume(key)["status"], "awaiting_review")
        return key


class RemoteDecisionTests(ToyRun):
    def test_every_described_decision_component_is_a_remote_decision(self):
        described = self.runner.registry.describe("toy.choose")
        self.assertEqual(described["kind"], "decision")
        declared = toy_document()["capabilities"]["gears"]["toy_gear"]["decisions"]["toy_choice"]
        self.assertEqual(described["input_schema"], declared["input_schema"])
        self.assertEqual(described["output_schema"], declared["output_schema"])

    def test_the_policy_answerer_sends_ask_false_and_never_parks(self):
        graph = self.graph("toy_decision_flow")
        self.assertNotIn("ask", graph["steps"][0])
        key = self.runner.create(graph)
        run = self.runner.resume(key)
        self.assertEqual(run["status"], "succeeded")
        self.assertEqual(self.runner.result(key, "toy_decide"), LEFT)
        asked = {"component": "toy.choose", "point": "toy_choice", "ask": False, "answer": None}
        (decide,) = self.jobs.decides
        self.assertEqual(set(decide.pop("context")), {"sha256"})  # the run's RunContext document
        self.assertEqual(decide, {**asked, "input": {"schema_version": 1, "subject": "sides"}})

    def test_a_pending_decision_parks_the_step_on_the_gears_question(self):
        key = self.parked()
        pending = self.runner.pending_decision(key)
        declared = toy_document()["capabilities"]["gears"]["toy_gear"]["gear"]["decisions"]["toy_choice"]
        self.assertEqual(pending["step"], "toy_decide")
        self.assertEqual(pending["point"], "toy_choice")
        self.assertEqual(pending["question"], "Which side of sides?")
        self.assertEqual(pending["answer_schema"], declared["answer"])
        self.assertEqual(pending["recommendation"], LEFT)
        self.assertEqual(pending["context"], {"subject": "sides"})
        self.assertEqual([(decide["ask"], decide["answer"]) for decide in self.jobs.decides], [(True, None)])
        self.assertEqual(self.runner.status(key)["steps"]["toy_check"]["status"], "pending")

    def test_an_answer_resumes_the_step_with_the_same_job_and_the_answer_filled(self):
        key = self.parked()
        self.runner.answer_decision(key, "toy_decide", RIGHT)
        run = self.runner.resume(key)
        self.assertEqual(run["status"], "succeeded")
        self.assertEqual(self.runner.result(key, "toy_decide"), RIGHT)
        first, second = self.jobs.decides
        self.assertEqual(second, {**first, "answer": RIGHT})
        self.assertEqual(run["steps"]["toy_decide"]["attempt"], 1)
        self.assertEqual(run["steps"]["toy_check"]["status"], "completed")

    def test_an_answer_outside_the_gears_schema_is_refused_and_the_step_stays_parked(self):
        key = self.parked()
        with self.assertRaises(ValueError):
            self.runner.answer_decision(key, "toy_decide", {"schema_version": 1, "choice": "up"})
        self.assertEqual(self.runner.status(key)["status"], "awaiting_review")
        self.assertEqual(len(self.jobs.decides), 1)

    def test_a_parked_decision_is_cancelled_like_any_parked_step(self):
        key = self.parked()
        self.assertEqual(self.runner.cancel(key)["status"], "cancelled")
        self.assertIsNone(self.runner.pending_decision(key))
        with self.assertRaises(ValueError):
            self.runner.answer_decision(key, "toy_decide", RIGHT)
        self.assertEqual(len(self.jobs.decides), 1)

    def test_a_parked_decision_survives_a_crash_and_resumes_with_its_answer(self):
        key = self.parked()
        self.runner.close()
        after = self.open_runner()  # the process that picks the run up after the crash
        self.assertEqual(after.resume(key)["status"], "awaiting_review")
        self.assertEqual(after.pending_decision(key)["question"], "Which side of sides?")
        self.assertEqual(len(self.jobs.decides), 1)  # still parked: nothing was asked again
        after.answer_decision(key, "toy_decide", RIGHT)
        self.assertEqual(after.resume(key)["status"], "succeeded")
        self.assertEqual(after.result(key, "toy_decide"), RIGHT)

    def test_a_completed_decision_is_not_asked_again_when_the_run_resumes(self):
        key = self.runner.create(self.graph("toy_decision_flow"))
        self.runner.resume(key)
        self.assertEqual(self.runner.resume(key)["status"], "succeeded")
        self.assertEqual(len(self.jobs.decides), 1)

    def test_a_pending_answer_to_a_request_that_does_not_ask_fails_the_step(self):
        self.jobs.decisions["toy.choose"] = lambda decide: choose({**decide, "ask": True})
        key = self.runner.create(self.graph("toy_decision_flow"))
        with self.assertRaisesRegex(ValueError, "toy.choose returned a pending question although"):
            self.runner.resume(key)


class LayoutTests(ToyRun):
    def test_the_layout_job_returns_the_build_list_and_the_state_the_entries_read(self):
        graph = self.graph("toy_layout_flow")
        self.assertEqual([step["id"] for step in graph["steps"]], ["toy_layout", "toy_layout_again1"])
        for step in graph["steps"]:
            self.assertEqual(step["component"], "inspect.pool.remaining")
            self.assertEqual(step["input"]["exclude"], SEEN)  # stored before the entries resolved

    def test_the_decide_input_is_the_contracts(self):
        self.graph("toy_layout_flow", settings={"mode": "checks"})
        (decide,) = self.jobs.decides
        self.assertEqual(sorted(decide), ["ask", "component", "context", "input"])
        self.assertEqual((decide["component"], decide["ask"]), ("toy.layout", False))
        # ``context`` names the run's RunContext document (staged in the Job's inputs); the
        # run's own state members travel as the markers the image resolves from it.
        self.assertEqual(set(decide["context"]), {"sha256"})
        layout_input = decide["input"]
        self.assertEqual(sorted(layout_input), ["options", "schema_version", "state", "step_id"])
        self.assertEqual(layout_input["step_id"], "toy_layout")
        self.assertEqual(layout_input["options"], {"pool": "proxy", "mode": "checks"})
        state = layout_input["state"]
        # the engine's names, and every name an installed gear declares (the toy gear's among
        # them); ``evidence`` joins only when the plan already ran a bundle stage
        self.assertEqual(set(state), (LAYOUT_STATE - {"evidence"}) | declarations().state_names())
        self.assertIn("toy_seen", declarations().state_names())
        self.assertIsNone(state["toy_seen"])  # null until a step sets it
        self.assertEqual(state["model"], {"$context": "model"})
        self.assertEqual(state["binding"], {"$context": "binding"})
        self.assertEqual(state["configuration"], {"$context": "configuration"})
        self.assertEqual((state["round"], state["rounds"], state["part"]), (0, 0, "final"))
        self.assertEqual(state["answerer"], "policy")
        self.assertEqual(state["settings"], {"mode": "checks"})
        self.assertEqual(state["steps"], [{"step": "toy_layout", "options": layout_input["options"]}])
        self.assertEqual(sorted(state["datasets"]), ["proxy"])
        self.assertEqual(sorted(state["slots"]), ["checkpoint", "start"])
        self.assertEqual(state["defaults"]["checks"], 2)  # the gear.yaml defaults
        self.assertEqual(state["defaults"]["methods"], {"$context": "methods"})

    def test_the_laid_out_jobs_run(self):
        key = self.runner.create(self.graph("toy_layout_flow"))
        run = self.runner.resume(key)
        self.assertEqual(run["status"], "succeeded")
        self.assertEqual({state["status"] for state in run["steps"].values()}, {"completed"})
        ran = [request["operation"] for request in self.jobs.requests]
        self.assertEqual(ran, ["check_disjoint", "decide", "profile", "profile"])

    def test_the_same_step_options_and_state_reattach_the_layout_job(self):
        first = self.graph("toy_layout_flow")
        self.assertEqual(self.graph("toy_layout_flow"), first)
        self.assertEqual(len(self.jobs.decides), 1)

    def test_a_layout_that_sets_undeclared_state_is_refused(self):
        with self.assertRaises(ValueError) as refused:
            self.graph("toy_layout_flow", settings={"mode": "undeclared"})
        self.assertIn(
            "Step toy_layout (toy_layout): layout toy.layout returned state names ['toy_notes'], "
            "which no gear declares in gear.yaml state (declared: [",
            str(refused.exception),
        )
        self.assertEqual(len(self.jobs.requests), 2)  # the dataset check and the layout: no laid-out Job

    def test_a_layout_that_asks_is_refused(self):
        with self.assertRaises(ValueError) as refused:
            self.graph("toy_layout_flow", settings={"mode": "pending"})
        self.assertEqual(
            str(refused.exception),
            "Step toy_layout (toy_layout): layout toy.layout returned a pending question; "
            "a layout never asks",
        )

    def test_a_layouts_prepare_jobs_run_at_build_time_once_per_payload(self):
        """``prepare``: each dataset-service Job runs when the graph is built, before the
        entries are laid out; the same payload re-attaches its Job on a second build.
        """
        self.graph("toy_layout_flow", settings={"mode": "prepare"})
        (check,) = [r for r in self.jobs.requests if r["operation"] == "check_embeddings"]
        self.assertEqual(check["payload"]["options"]["space"], "toy-space")
        self.assertEqual(
            [r["operation"] for r in self.jobs.requests],
            ["check_disjoint", "decide", "check_embeddings"],
        )
        self.graph("toy_layout_flow", settings={"mode": "prepare"})
        self.assertEqual(
            len([r for r in self.jobs.requests if r["operation"] == "check_embeddings"]), 1
        )

    def test_a_prepare_job_that_fails_stops_the_build_with_its_error(self):
        """The error is the Job's own (code, category, details); its message names the step,
        the Job and the layout that asked for it, then the Job's cause."""
        cause = "proxy samples require embeddings in the pinned space toy-space"
        self.jobs.failing["check_embeddings"] = {"code": "op_failed", "message": cause}
        with self.assertRaises(OperationFailed) as raised:
            self.graph("toy_layout_flow", settings={"mode": "prepare"})
        self.assertEqual(raised.exception.code, "op_failed")
        self.assertEqual(
            raised.exception.message,
            f"Step toy_layout (toy_layout): prepare Job check_embeddings of layout toy.layout failed: "
            f"{cause}",
        )
        self.assertEqual(
            [r["operation"] for r in self.jobs.requests],
            ["check_disjoint", "decide", "check_embeddings"],
        )  # the laid-out entries were never added

    def test_a_prepare_job_the_backend_fails_is_named_the_same_way(self):
        self.jobs.failing["check_embeddings"] = "the worker was lost"
        with self.assertRaises(OperationFailed) as raised:
            self.graph("toy_layout_flow", settings={"mode": "prepare"})
        message = raised.exception.message
        self.assertTrue(
            message.startswith(
                "Step toy_layout (toy_layout): prepare Job check_embeddings of layout toy.layout failed: Job "
            ),
            message,
        )
        self.assertTrue(message.endswith("failed: the worker was lost"), message)

    def test_a_layout_input_the_gear_refuses_names_the_step_the_layout_and_the_first_issue(self):
        """What the gear's image reports for an input outside the layout's input schema
        (``khai.op.decisions.decide``: ``schema_violation``, the place and the keyword of the
        first issue in ``details``) reaches the caller with the step and the component named;
        the code and the details are the Job's."""
        refused = {
            "code": "schema_violation",
            "message": "Invalid input of decision toy.layout: Value does not match the schema",
            "category": "validation",
            "details": {"path": ["state", "toy_seen"], "validator": "type"},
        }
        self.jobs.failing["decide"] = refused
        with self.assertRaises(OperationFailed) as raised:
            self.graph("toy_layout_flow")
        error = raised.exception
        self.assertEqual((error.code, error.category.value), ("schema_violation", "validation"))
        self.assertEqual(dict(error.info.details), {"path": ("state", "toy_seen"), "validator": "type"})
        self.assertEqual(
            error.message,
            "Step toy_layout (toy_layout): the decide Job of layout toy.layout failed: Invalid input "
            "of decision toy.layout: Value does not match the schema (at state.toy_seen: type)",
        )
        self.assertEqual([r["operation"] for r in self.jobs.requests], ["check_disjoint", "decide"])

    def test_a_step_the_gear_refuses_keeps_the_gears_reason(self):
        """A rule that refuses the step (not its input's shape) has no schema issue to name."""
        reason = "Model siglip2-pas does not implement toy checks"
        self.jobs.failing["decide"] = {"code": "invalid_workflow", "message": reason}
        with self.assertRaises(OperationFailed) as raised:
            self.graph("toy_layout_flow")
        self.assertEqual(raised.exception.code, "invalid_workflow")
        self.assertEqual(
            raised.exception.message,
            f"Step toy_layout (toy_layout): the decide Job of layout toy.layout failed: {reason}",
        )


class DecisionOffersTests(unittest.TestCase):
    """``Offers`` over the toy document beside a second image that also runs ``decide`` Jobs."""

    def setUp(self):
        other = {"operations": {"decide": 1}, "capabilities": {"models": []}}
        documents = {"other": other, "toy": toy_document()}
        self.offers = Offers.from_documents(documents, ImageRouting("other", ("other", "toy")))

    def test_the_gear_yaml_mappings_are_read_by_gear_name(self):
        declared = toy_document()["capabilities"]["gears"]["toy_gear"]["gear"]
        self.assertEqual(self.offers.gears(), {"toy_gear": declared})
        self.assertEqual(self.offers.gear("toy_gear")["state"], ["toy_seen"])
        self.assertEqual(self.offers.gear("toy_gear")["decisions"]["toy_choice"]["guide"],
                         "Answer left unless the subject says otherwise.")
        with self.assertRaisesRegex(ValueError, "Unknown gear 'nope'; the declared gears are toy_gear"):
            self.offers.gear("nope")

    def test_a_decision_is_found_by_its_point_its_component_or_its_layout(self):
        answering = {"gear": "toy_gear", "image": "toy", "component": "toy.choose", "point": "toy_choice"}
        self.assertEqual(self.offers.decision("toy_choice"), answering)
        self.assertEqual(self.offers.decision("toy.choose"), answering)
        self.assertEqual(
            self.offers.decision("toy.layout"),
            {"gear": "toy_gear", "image": "toy", "component": "toy.layout", "point": None},
        )
        self.assertIsNone(self.offers.decision("toy.unknown"))

    def test_a_decide_job_runs_in_the_image_that_answers_its_component(self):
        for component in ("toy.choose", "toy.layout"):
            job = {"operation": "decide", "payload": {"options": {"component": component}}}
            self.assertEqual(self.offers.image_for(job), "toy")
        unknown = {"operation": "decide", "payload": {"options": {"component": "toy.unknown"}}}
        self.assertEqual(self.offers.image_for(unknown), "other")  # the configured tie-breaks


if __name__ == "__main__":
    unittest.main()
