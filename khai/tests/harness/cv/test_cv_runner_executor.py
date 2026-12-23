# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runner graph execution: validation, receipts, recovery, control, review and the wall-time budget."""

import json
import os
import tempfile
import time
import unittest
from copy import deepcopy
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import pytest
from compute_jobs import CV_IMAGE, NO_CV_IMAGE, ComputeJobs, sleeping
from harness_cv_support import SIMPLE, deft_runner, local_defaults, revision_operations

from khai.core.contracts.scope import AccessScope
from khai.core.cv.container import JobState, JobStatus
from khai.core.cv.run_states import EngineEvent
from khai.core.cv.schema import ComponentSchemas
from khai.core.errors import KhaiError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.runner import (
    ComponentDescriptor,
    ComponentRegistry,
    DecisionAsk,
    DecisionRequired,
    RecoveryRequired,
    Runner,
    output_of,
)
from khai.harness.cv.runner.engine import RunLimits, RunnerOptions
from khai.harness.cv.runner.operations import OPERATIONS_DIR, Job, OperationClient, job_id
from khai.harness.cv.runner.run_spec import no_gain_patience, run_revision
from khai.harness.cv.runner.steps import BoundRunner
from khai.harness.cv.runner.workspace import (
    WorkspaceProviders,
)
from khai.harness.cv.runner.workspace import (
    WorkspaceProviders as LocalProviders,
)
from khai.harness.cv.runner.workspace import (
    WorkspaceRunStore as SQLiteRunStore,
)

# A Job that sleeps on the worker (``compute_jobs.sleeping``): what a long GPU operation looks like to the
# runner.
SLEEPER_PAYLOAD = {
    "contract_version": 1,
    "operation": "probe",
    "model": "",
    "pack": "",
    "checkpoint": "",
    "config": {},
    "output": ".",
    "options": {},
}


def started(compute):
    """Whether a sleeping Job of ``compute`` runs on the worker."""
    return any((folder / "started").exists() for folder in compute.job_folders())


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.registry = ComponentRegistry()
        self.calls = []
        self.registry.register_function(
            ComponentDescriptor(id="increment", version="1", kind="checker"),
            lambda request: (
                self.calls.append(request["value"]) or {"schema_version": 1, "value": request["value"] + 1}
            ),
            ComponentSchemas(SIMPLE, SIMPLE),
        )
        self.runner = deft_runner(self.registry, self.root)
        self.graph = {
            "schema_version": 1,
            "steps": [
                {
                    "id": "first",
                    "component": "increment",
                    "version": "1",
                    "input": {"schema_version": 1, "value": 1},
                },
                {"id": "second", "component": "increment", "version": "1", "input": output_of("first")},
            ],
        }

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    def test_each_step_logs_its_start_and_its_end(self):
        with self.assertLogs("khai.harness.cv.runner.engine.runner", "INFO") as logs:
            run_id = self.runner.create(self.graph)
            self.runner.resume(run_id)
        events = [(record.getMessage(), record.khai_event_fields["step"]) for record in logs.records]
        self.assertEqual(
            events,
            [
                ("step.started", "first"),
                ("step.completed", "first"),
                ("step.started", "second"),
                ("step.completed", "second"),
            ],
        )
        started, completed = logs.records[0].khai_event_fields, logs.records[1].khai_event_fields
        self.assertEqual((started["run_id"], started["component"]), (run_id, "increment@1"))
        self.assertEqual(started["attempt"], completed["attempt"])
        workspace = Path(started["workspace"])  # <work>/<run>/<step>/<attempt>
        self.assertEqual((workspace.parent.parent.name, workspace.parent.name), (run_id, "first"))
        self.assertGreaterEqual(completed["seconds"], 0)

    def test_a_failed_step_logs_its_error_with_secrets_masked(self):
        def broken(request):
            raise ValueError("upload refused: api_key=hunter2")

        self.registry.register_function(
            ComponentDescriptor(id="broken", version="1", kind="checker"),
            broken,
            ComponentSchemas(SIMPLE, SIMPLE),
        )
        graph = {**self.graph, "steps": [{**self.graph["steps"][0], "component": "broken"}]}
        run_id = self.runner.create(graph)
        with (
            self.assertLogs("khai.harness.cv.runner.engine.runner", "INFO") as logs,
            self.assertRaises(ValueError),
        ):
            self.runner.resume(run_id)
        (failed,) = [record for record in logs.records if record.getMessage() == "step.failed"]
        fields = failed.khai_event_fields
        self.assertEqual(failed.levelname, "WARNING")
        self.assertEqual(
            (fields["step"], fields["outcome"], fields["error_code"], fields["tolerated"]),
            ("first", "failed", "ValueError", False),
        )
        self.assertEqual(fields["error"], "upload refused: api_key=[redacted]")

    def test_restart_resumes_the_same_saved_graph_without_replay(self):
        run_id = self.runner.create(self.graph)
        run = deft_runner(self.registry, self.root).resume(run_id)
        self.assertEqual(run["status"], "succeeded")
        self.assertEqual(self.runner.result(run_id, "second")["value"], 3)
        self.runner.resume(run_id)
        self.assertEqual(self.calls, [1, 2])
        self.assertEqual(run["graph"], self.graph)

    def test_preflight_rejects_bad_literal_unknown_output_and_forward_reference(self):
        for request in (
            {"schema_version": 1, "value": "wrong"},
            output_of("unknown"),
            output_of("first", "missing"),
        ):
            graph = deepcopy(self.graph)
            graph["steps"][1]["input"] = request
            with self.assertRaises(ValueError):
                self.runner.run(graph)
        self.assertEqual(self.calls, [])

    def test_an_analyze_steps_request_carries_the_round_it_runs_in(self):
        """The analyzer's stored report is the round's: the host stamps ``iteration`` into the
        ``AnalysisRequest`` a round step runs — the request may be the baseline evaluation's,
        which no round produced. A step outside the rounds sends none."""
        captured = []
        self.registry.register_function(
            ComponentDescriptor(id="analyze.toy.referring", version="1", kind="analyzer"),
            lambda request: captured.append(request) or {"schema_version": 1, "value": 0},
            ComponentSchemas({"type": "object"}, {"type": "object"}),
        )
        graph = {
            "schema_version": 1,
            "steps": [
                {
                    "id": "i1_gap",
                    "component": "analyze.toy.referring",
                    "version": "1",
                    "input": {"schema_version": 1, "task_profile": "toy.referring"},
                },
                {
                    "id": "gap",
                    "component": "analyze.toy.referring",
                    "version": "1",
                    "input": {"schema_version": 1, "task_profile": "toy.referring"},
                },
            ],
        }
        run_id = self.runner.create(graph)
        self.runner.resume(run_id)
        self.assertEqual(captured[0]["iteration"], 1)
        self.assertNotIn("iteration", captured[1])

    def test_stop_conditions_support_both_metric_directions(self):
        for op, value, expected in (
            ("gte", 2, "stopped"),
            ("lte", 2, "stopped"),
            ("lte", 1, "succeeded"),
        ):
            graph = deepcopy(self.graph)
            graph["steps"][0]["stop_if"] = [{"path": ["value"], "op": op, "value": value, "reason": "target"}]
            self.assertEqual(self.runner.run(graph)["status"], expected, (op, value))
        graph["steps"][0]["stop_if"][0]["value"] = "2"
        with self.assertRaisesRegex(ValueError, "numeric stop threshold"):
            self.runner.validate(graph)

    def test_an_all_condition_stops_only_when_every_comparison_holds(self):
        for second, expected in ((2, "stopped"), (3, "succeeded")):
            graph = deepcopy(self.graph)
            graph["steps"][0]["stop_if"] = [
                {
                    "all": [
                        {"path": ["value"], "op": "gte", "value": 2},
                        {"path": ["value"], "op": "gte", "value": second},
                    ],
                    "reason": "kpi_target_reached",
                }
            ]
            self.assertEqual(self.runner.run(graph)["status"], expected, second)

    def test_receipt_recovers_crash_between_artifact_commit_and_state_commit(self):
        class CrashState(SQLiteRunStore):
            def save(self, value, event):
                if event["event"] in {"step_completed", "step_failed"}:
                    raise RuntimeError("simulated host death")
                return super().save(value, event)

        providers = LocalProviders(self.root, defaults=local_defaults())
        providers.runs = CrashState(self.root, defaults=local_defaults())
        crashing = Runner(self.registry, providers)
        run_id = crashing.create(self.graph)
        with self.assertRaisesRegex(RuntimeError, "host death"):
            crashing.resume(run_id)
        self.assertEqual(self.calls, [1])
        self.assertEqual(self.runner.resume(run_id)["status"], "succeeded")
        self.assertEqual(self.calls, [1, 2])

    def test_uncertain_outcome_is_not_silently_replayed_and_retry_is_a_new_attempt(self):
        run_id = self.runner.create(self.graph)
        with patch.object(self.registry, "invoke", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.runner.resume(run_id)
        with self.assertRaises(RecoveryRequired):
            self.runner.resume(run_id)
        self.assertEqual(self.calls, [])
        self.runner.retry_step(run_id, "first")
        self.assertEqual(self.runner.resume(run_id)["steps"]["first"]["attempt"], 1)
        self.assertEqual(self.calls, [1, 2])
        with self.assertRaises(ValueError):
            self.runner.retry_step(run_id, "first")

    def test_an_interrupted_step_re_attaches_in_its_own_attempt(self):
        """The host stopped while the step ran (its gateway crashed): ``reattach_step`` runs it again in
        the same attempt, so its Job client finds that attempt's Job instead of submitting a new one;
        its interrupted scratch workspace is cleared."""
        run_id = self.runner.create(self.graph)
        with patch.object(self.registry, "invoke", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.runner.resume(run_id)
        with self.assertRaises(RecoveryRequired):
            self.runner.resume(run_id)
        self.runner.reattach_step(run_id, "first")
        run = self.runner.resume(run_id)
        self.assertEqual((run["status"], run["steps"]["first"]["attempt"]), ("succeeded", 0))
        self.assertEqual(self.calls, [1, 2])
        with self.assertRaises(ValueError):  # only an uncertain step re-attaches
            self.runner.reattach_step(run_id, "first")

    def test_artifact_corruption_and_changed_binding_prevent_reuse(self):
        run = self.runner.run(self.graph)
        self.runner.artifacts.path(run["steps"]["first"]["result"]).write_text("changed")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.runner.resume(run["id"])
        changed = ComponentRegistry()
        changed.register_function(
            ComponentDescriptor(id="increment", version="1", kind="checker", binding_digest="new"),
            lambda request: request,
            ComponentSchemas(SIMPLE, SIMPLE),
        )
        with self.assertRaisesRegex(ValueError, "bindings have changed"):
            deft_runner(changed, self.root).resume(run["id"])

    def test_concurrent_advancement_is_rejected(self):
        run_id = self.runner.create(self.graph)
        with self.runner.runs.lock(run_id):
            with self.assertRaisesRegex(RuntimeError, "another host"):
                deft_runner(self.registry, self.root).resume(run_id)
        self.assertEqual(self.calls, [])

    def test_lazy_registration_does_not_load_resources_and_cache_is_scope_owned(self):
        factories, closed = [], []
        info = ComponentDescriptor(id="cached", version="1", kind="checker")

        class Component:
            descriptor = info

            def invoke_with_context(self, request, context):
                context.resources.get(
                    "model-checkpoint-device-config",
                    lambda: factories.append(1) or object(),
                    close=closed.append,
                )
                return request

        self.registry.register_factory(
            info, lambda: factories.append("component") or Component(), ComponentSchemas(SIMPLE, SIMPLE)
        )
        self.runner.catalog()
        self.assertEqual(factories, [])
        graph = deepcopy(self.graph)
        for step in graph["steps"]:
            step["component"] = "cached"
        self.runner.run(graph)
        self.assertEqual(factories, ["component", 1])
        self.runner.close()
        self.assertEqual(len(closed), 1)


class RuntimeControlTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.registry = ComponentRegistry()
        self.calls = []
        self.registry.register_function(
            ComponentDescriptor(id="increment", version="1", kind="checker"),
            lambda r: self.calls.append(r["value"]) or {"schema_version": 1, "value": r["value"] + 1},
            ComponentSchemas(SIMPLE, SIMPLE),
        )
        self.runner = deft_runner(self.registry, self.root)
        self.graph = {
            "schema_version": 1,
            "steps": [
                {
                    "id": "first",
                    "component": "increment",
                    "version": "1",
                    "input": {"schema_version": 1, "value": 1},
                },
                {"id": "second", "component": "increment", "version": "1", "input": output_of("first")},
            ],
        }

    def tearDown(self):
        self.runner.close()
        self.temporary.cleanup()

    def test_paused_run_reconnects_and_events_have_ordered_timestamps(self):
        key = self.runner.create(self.graph)
        self.runner.pause(key)
        self.assertEqual(self.runner.resume(key)["status"], "paused")
        self.assertFalse(self.calls)
        second = deft_runner(self.registry, self.root)
        self.assertEqual(second.continue_run(key)["status"], "succeeded")
        self.assertEqual(self.calls, [1, 2])
        events = second.events(key, limit=2)
        rest = second.events(key, after=events[-1]["sequence"])
        self.assertTrue(rest)
        self.assertTrue(all("time" in e for e in events + rest))
        self.assertIsNone(second.status(key)["control"]["owner_pid"])
        self.assertGreaterEqual(second.status(key)["steps"]["first"]["duration_seconds"], 0)

    @unittest.skipUnless(CV_IMAGE, NO_CV_IMAGE)
    def test_cancel_stops_the_active_job_and_waits_for_its_confirmation(self):
        compute = ComputeJobs(self.root, argv=sleeping())

        class Worker:
            descriptor = ComponentDescriptor(id="worker", version="1", kind="checker")

            def invoke_with_context(inner, request, context):
                context.operations.run(Job(SLEEPER_PAYLOAD))
                return request

        self.registry.register(Worker(), ComponentSchemas(SIMPLE, SIMPLE))
        providers = LocalProviders(self.root, defaults=local_defaults())
        operations = revision_operations(providers, compute.site, ("plan_t", 7))
        self.runner = Runner(self.registry, providers, RunnerOptions(operations=operations))
        graph = deepcopy(self.graph)
        graph["steps"][0]["component"] = "worker"
        key = self.runner.create(graph)
        outcome, errors = [], []

        def advance():
            try:
                outcome.append(self.runner.resume(key))
            except BaseException as error:
                errors.append(error)

        thread = Thread(target=advance)
        thread.start()
        try:
            deadline = time.monotonic() + 300  # the first Job prepares its Project
            while not started(compute) and time.monotonic() < deadline:
                time.sleep(0.2)
            self.assertTrue(started(compute), errors)
            # Another process's runner over the same folders asks for the cancel
            Runner(self.registry, providers, RunnerOptions(operations=operations)).cancel(key)
            thread.join(60)
            self.assertFalse(thread.is_alive())
            self.assertFalse(errors)
            self.assertEqual(outcome[0]["status"], "cancelled")
            self.assertEqual(outcome[0]["steps"]["first"]["status"], "cancelled")
            self.assertEqual(compute.open_projects("plan_t"), [])  # its container stopped
            self.assertFalse(self.calls)
        finally:
            self.runner.runs.control(key, "cancel")
            thread.join(5)

    def parking_graph(self, default):
        """The fixture graph whose second step parks on a decision with ``default`` as its coded
        answer."""

        class Decision:
            descriptor = ComponentDescriptor(id="decision", version="1", kind="checker")

            def invoke_with_context(inner, request, context):
                if context.decision is None:
                    raise DecisionRequired(
                        "Choose the next value", DecisionAsk("next_value", SIMPLE, default, {"gaps": []})
                    )
                return context.decision

        self.registry.register(Decision(), ComponentSchemas(SIMPLE, SIMPLE))
        graph = deepcopy(self.graph)
        graph["steps"][1]["component"] = "decision"
        return graph

    def test_a_parked_answer_is_validated_persisted_and_used_without_replaying_prior_work(self):
        key = self.runner.create(self.parking_graph({"schema_version": 1, "value": 7}))
        self.assertEqual(self.runner.resume(key)["status"], "awaiting_review")
        self.assertEqual(self.calls, [1])
        parked = [e for e in self.runner.events(key) if e["event"] == "review_requested"][-1]
        self.assertEqual(
            (parked["step"], parked["point"], parked["question"], parked["recommendation"]["value"]),
            ("second", "next_value", "Choose the next value", 7),
        )
        self.assertEqual(parked["answer_schema"], SIMPLE)
        second = deft_runner(self.registry, self.root)
        with self.assertRaises(ValueError):
            second.answer_decision(key, "second", {"schema_version": 1, "value": "bad"})
        with self.assertRaises(ValueError):
            # Not the parked step
            second.answer_decision(key, "first", {"schema_version": 1, "value": 42})
        metadata = {"schema_version": 1, "source": "default", "reason": "provider_timeout"}
        second.answer_decision(key, "second", {"schema_version": 1, "value": 42}, metadata=metadata)
        restarted = deft_runner(self.registry, self.root)
        state = restarted.status(key)["steps"]["second"]
        self.assertEqual(state["decision_metadata"], [{"decision": state["decision"], "metadata": metadata}])
        self.assertEqual(second.resume(key)["status"], "succeeded")
        self.assertEqual(second.result(key, "second")["value"], 42)
        self.assertEqual(self.calls, [1])
        state = second.status(key)["steps"]["second"]
        self.assertEqual(state["attempt"], 1)
        self.assertEqual(len(state["decisions"]), 1)

    def test_a_parked_run_stays_parked_until_answered_unless_it_is_cancelled(self):
        key = self.runner.create(self.parking_graph({"schema_version": 1, "value": 7}))
        self.runner.resume(key)
        # Nothing to do without the answer
        self.assertEqual(self.runner.resume(key)["status"], "awaiting_review")
        self.runner.runs.control(key, "cancel")
        self.assertEqual(self.runner.resume(key)["status"], "cancelled")
        with self.assertRaises(ValueError):
            self.runner.answer_decision(key, "second", {"schema_version": 1, "value": 42})

    def test_a_step_whose_coded_default_is_not_an_answer_fails(self):
        key = self.runner.create(self.parking_graph({"schema_version": 1, "value": "seven"}))
        with self.assertRaisesRegex(ValueError, "recommendation"):
            self.runner.resume(key)
        self.assertEqual(self.runner.status(key)["steps"]["second"]["status"], "failed")

    def test_idempotent_creation_is_atomic_and_rejects_changed_graph(self):
        ids = []

        def create():
            ids.append(
                deft_runner(self.registry, self.root).create(self.graph, idempotency_key="one-experiment")
            )

        threads = [Thread(target=create) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(ids), 4)
        self.assertEqual(len(set(ids)), 1)
        bad = deepcopy(self.graph)
        bad["steps"][0]["input"]["value"] = 10
        with self.assertRaises(ValueError):
            self.runner.create(bad, idempotency_key="one-experiment")

    def test_wall_budget_is_durable_and_expiry_does_not_launch_pending_work(self):
        key = self.runner.create(self.graph, RunLimits(wall_time_seconds=0.01))
        self.runner.pause(key)
        self.runner.resume(key)
        time.sleep(0.02)
        self.assertEqual(self.runner.continue_run(key)["reason"], "wall_time_budget_exhausted")
        self.assertFalse(self.calls)

    def test_a_loop_limit_is_fixed_at_start_and_never_cancels_the_run(self):
        key = self.runner.create(self.graph, RunLimits(loop_seconds=0.01))
        self.assertEqual(self.runner.runs.get(key)["loop_seconds"], 0.01)
        self.assertNotIn("loop_deadline", self.runner.runs.get(key))
        self.runner.pause(key)
        self.runner.resume(key)
        self.assertIn("loop_deadline", self.runner.runs.get(key))
        time.sleep(0.02)
        run = self.runner.continue_run(key)
        # past its loop time the run still runs its steps and ends normally: only the checker reads it
        self.assertEqual(run["status"], "succeeded")
        self.assertTrue(self.calls)
        self.assertNotIn("deadline", run)

    def test_limits_must_be_finite_and_positive(self):
        for limits in (RunLimits(loop_seconds=0), RunLimits(loop_seconds=float("inf"))):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                self.runner.create(self.graph, limits)


class RevisionRunTests(unittest.TestCase):
    """One run per plan revision: ``run_revision`` keys the run by ``<plan_id>.r<revision>``, so a
    repeated call resumes the same run and another revision is another run."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.registry = ComponentRegistry()
        self.registry.register_function(
            ComponentDescriptor(id="increment", version="1", kind="checker"),
            lambda request: {"schema_version": 1, "value": request["value"] + 1},
            ComponentSchemas(SIMPLE, SIMPLE),
        )
        self.runner = deft_runner(self.registry, self.root)
        self.graph = {
            "schema_version": 1,
            "steps": [
                {
                    "id": "first",
                    "component": "increment",
                    "version": "1",
                    "input": {"schema_version": 1, "value": 1},
                }
            ],
        }

    def tearDown(self):
        self.runner.close()
        self.directory.cleanup()

    def bound(self):
        """The runner without a binding: ``run_graph`` is patched to this suite's increment graph."""
        return BoundRunner(self.runner, None)

    def spec(self, revision):
        return {"plan_id": "plan_t", "revision": revision}

    def test_calling_run_revision_again_finds_the_revision_one_run(self):
        with patch("khai.harness.cv.runner.run_spec.run_graph", return_value=self.graph):
            first = run_revision(self.bound(), self.spec(3))
            second = run_revision(self.bound(), self.spec(3))
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(self.runner.runs.count(), 1)

    def test_another_revision_is_another_run(self):
        with patch("khai.harness.cv.runner.run_spec.run_graph", return_value=self.graph):
            first = run_revision(self.bound(), self.spec(3))
            second = run_revision(self.bound(), self.spec(4))
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(self.runner.runs.count(), 2)

    def test_the_teachers_wall_time_bounds_the_runs_loop(self):
        spec = {**self.spec(3), "budget": {"gpu_hours": 1, "wall_clock_s": 3600}}
        with patch("khai.harness.cv.runner.run_spec.run_graph", return_value=self.graph):
            run = run_revision(self.bound(), spec)
            plain = run_revision(self.bound(), self.spec(4))
        self.assertEqual(run["loop_seconds"], 3600)
        self.assertNotIn("loop_seconds", plain)

    def test_a_spec_without_plan_and_revision_is_an_invalid_run_spec(self):
        for spec in ({"revision": 3}, {"plan_id": "plan_t"}, {}):
            with self.subTest(spec=spec), self.assertRaises(KhaiError) as caught:
                run_revision(self.bound(), spec)
            self.assertEqual(caught.exception.code, "invalid_run_spec")

    def test_the_no_gain_patience_is_one_unless_the_decisions_set_a_positive_integer(self):
        self.assertEqual(no_gain_patience({}), 1)
        self.assertEqual(no_gain_patience({"answerer": "agent", "no_gain_patience": 2}), 2)
        for wrong in (0, -1, 1.5, "2", True):
            with self.subTest(wrong=wrong), self.assertRaises(KhaiError) as caught:
                no_gain_patience({"no_gain_patience": wrong})
            self.assertEqual(caught.exception.code, "invalid_run_spec")


if __name__ == "__main__":
    unittest.main()


class DecisionDeadlineTests(RuntimeControlTests):
    """A parked decision's deadline: unanswered past it the run stops; pending_decision reports it."""

    def test_a_parked_decision_reports_pending_then_stops_unanswered_past_its_deadline(self):
        key = self.runner.create(self.parking_graph({"schema_version": 1, "value": 7}))
        self.runner.resume(key)
        pending = self.runner.pending_decision(key)
        self.assertEqual((pending["step"], pending["point"]), ("second", "next_value"))
        self.assertGreater(pending["decision_deadline"], time.time())
        self.assertEqual(pending["recommendation"]["value"], 7)
        # Force the deadline to pass
        run = self.runner.runs.get(key)
        run["steps"]["second"]["decision_deadline"] = time.time() - 1
        self.runner.runs.save(run, {"event": "note", "step": "second"})
        with self.assertRaisesRegex(ValueError, "deadline"):
            self.runner.answer_decision(key, "second", {"schema_version": 1, "value": 42})
        self.assertEqual(self.runner.resume(key)["status"], "stopped")
        self.assertEqual(self.runner.status(key)["reason"], "decision_unanswered")
        self.assertIsNone(self.runner.pending_decision(key))
        self.assertEqual(self.calls, [1])  # the parked step never ran


class RetrySubmissionTests(RuntimeControlTests):
    """A retried step submits a new Job: its attempt makes a new Job id, never re-attaching the
    failed one.
    """

    def test_a_retried_step_submits_a_new_job(self):
        submitted = []
        root = self.root

        class Jobs:
            def submit(self, request, control=None):
                submitted.append(job_id(request))

            def status(self, request):
                return JobStatus(JobState.FAILED, "boom") if job_id(request) in submitted else None

            def cancel(self, request):
                pass

            def stage(self, request, files):
                pass

            def outputs(self, request):
                return root

        class Worker:
            descriptor = ComponentDescriptor(id="job_worker", version="1", kind="checker")

            def invoke_with_context(inner, request, context):
                context.operations.run(Job(SLEEPER_PAYLOAD))
                return request

        self.registry.register(Worker(), ComponentSchemas(SIMPLE, SIMPLE))
        providers = WorkspaceProviders(self.root, defaults=local_defaults())
        operations = revision_operations(providers, Jobs(), ("plan_t", 7))
        runner = Runner(self.registry, providers, RunnerOptions(operations=operations))
        graph = deepcopy(self.graph)
        graph["steps"] = [graph["steps"][0] | {"component": "job_worker"}]
        key = runner.create(graph)
        with self.assertRaises(Exception):
            runner.resume(key)
        self.assertEqual(runner.status(key)["steps"]["first"]["status"], "failed")
        runner.retry_step(key, "first")
        with self.assertRaises(Exception):
            runner.resume(key)
        self.assertEqual(len(set(submitted)), 2, submitted)  # a new Job id, not the failed one


class AbandonedCancelTests(RuntimeControlTests):
    """Cancelling an abandoned run must not mark it CANCELLED while its Job still runs: the run
    reconciles the Job first (a request is not a confirmation).
    """

    def _abandoned(self, status):
        """A run whose first step is RUNNING with one live Job ``job-1`` on the fake backend."""
        jobs = {"job-1": status}
        root = self.root

        class Jobs:
            def submit(self, request, control=None):
                jobs.setdefault(request["job"], JobStatus(JobState.RUNNING))

            def status(self, request):
                return jobs.get(request["job"])

            def cancel(self, request):
                if jobs.get("cancel_fast"):
                    jobs[request["job"]] = JobStatus(JobState.CANCELLED)

            def stage(self, request, files):
                pass

            def outputs(self, request):
                return root

        providers = WorkspaceProviders(self.root, defaults=local_defaults())
        operations = revision_operations(providers, Jobs(), ("plan_t", 7))
        runner = Runner(self.registry, providers, RunnerOptions(operations=operations))
        key = runner.create(self.graph)
        run = runner.runs.get(key)
        run["steps"]["first"]["status"] = "running"
        runner.runs.save(run, {"event": "note"})
        record = providers.work / key / OPERATIONS_DIR / "rec.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(
            json.dumps(
                {
                    "job_id": "job-1",
                    "idempotency_key": "k",
                    "submitted_at": 0,
                    "request": {"run_id": key, "step_id": "first", "job": "job-1"},
                }
            )
        )
        return runner, key, jobs

    def test_cancel_waits_for_the_jobs_terminal_state_before_cancelling_the_run(self):
        runner, key, jobs = self._abandoned(JobStatus(JobState.RUNNING))
        tuned = local_defaults()
        tuned["runner"]["engine"]["terminate_grace_s"] = 0.01
        tuned["runner"]["engine"]["process_poll_s"] = 0.001
        tuned["execution"]["poll_s"] = 0.001
        runner.defaults = tuned
        outcome = runner.cancel(key)
        self.assertNotEqual(outcome["status"], "cancelled")  # Job still runs: no false CANCELLED
        jobs["cancel_fast"] = True  # the worker now honours the cancel
        outcome = runner.cancel(key)
        self.assertEqual(outcome["status"], "cancelled")
        self.assertEqual(outcome["steps"]["first"]["status"], "cancelled")
        self.assertEqual(jobs["job-1"].state, JobState.CANCELLED)  # the Job's stop was confirmed


def test_a_saved_run_event_emits_valid_telemetry(tmp_path):
    """The runner's ``deft.run_event`` telemetry carries the event's contract type as a plain
    string: ``EngineEvent`` members are ``Name`` enums, which the telemetry schema refuses as
    non-scalar attributes."""
    collected = []

    class Sink:
        def emit(self, event):
            collected.append(event)

    recorder = TelemetryRecorder(Sink(), AccessScope(user_id="u", workspace_id="w"))
    runs = SQLiteRunStore(tmp_path, defaults=local_defaults(), telemetry=recorder)
    run = runs.create({"status": "running"})
    runs.save(run, {"event": EngineEvent.STEP_STARTED, "step": "s1"})
    runs.save(run, {"event": EngineEvent.STEP_COMPLETED, "step": "s1"})
    assert recorder.failed_events == 0
    assert [event.attributes["event_type"] for event in collected] == [
        "StepStarted",
        "StepCompleted",
    ]


def test_run_key_is_not_visible_until_publication(tmp_path, monkeypatch):
    """A reader never sees the idempotency key file before its whole run id replaced it: a
    publication interrupted mid-write leaves ``find`` returning None, and the key still binds
    one run afterwards."""
    runs = SQLiteRunStore(tmp_path, defaults=local_defaults())
    key = 'concurrent-progress'

    def interrupt(source, target):
        if Path(target) == runs._key(key):
            assert runs.find(key) is None
            raise OSError('interrupted key publication')
        return replace(source, target)

    replace = os.replace
    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', interrupt)
        with pytest.raises(OSError, match='interrupted key publication'):
            runs.create({}, idempotency_key=key)
    assert runs.find(key) is None
    created = runs.create({}, idempotency_key=key)
    assert runs.find(key) == created
    assert runs.create({}, idempotency_key=key) == created


class OperationTimeoutTests(unittest.TestCase):
    """A re-attached Job times out from its submission, not its wait."""

    def test_a_reattached_job_times_out_from_its_submission(self):
        cancelled = []
        request = {"plan_id": "p", "project_id": "r1", "idempotency_key": "a" * 64}

        class Jobs:
            def status(self, request):
                return JobStatus(JobState.CANCELLED) if cancelled else JobStatus(JobState.RUNNING)

            def cancel(self, request):
                cancelled.append(request["idempotency_key"])

        with tempfile.TemporaryDirectory() as root:
            providers = WorkspaceProviders(root, defaults=local_defaults())
            defaults = local_defaults()
            client = OperationClient(Jobs(), providers, defaults)
            timeout = defaults["execution"]["timeout_s"]
            with self.assertRaisesRegex(Exception, "exceeded its timeout"):
                client._wait(request, None, None, time.time() - timeout - 10)
            self.assertEqual(cancelled, ["a" * 64])  # timed out from submission, not a fresh window
