# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's operation request identity: job ids, execution projects and run-result revisions, and a
Job's arguments as its log line shows them. The client tests that run real Jobs live in the system tier
(``tests/system``)."""

import json
import tempfile
import unittest
from pathlib import Path

from harness_cv_support import local_defaults

from khai.core.cv.container import JobState, JobStatus, Stage
from khai.harness.cv.runner.operations import (
    Job,
    OperationClient,
    OperationScope,
    RevisionOperations,
    Submission,
    job_id,
)
from khai.harness.cv.runner.results import ResultScope, run_result
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.masking import (
    LOGGED_LIST_ITEMS,
    LOGGED_STRING_CHARS,
    LOGGED_VALUE_CHARS,
    loggable,
)

SLEEPER_PAYLOAD = {
    "contract_version": 1,
    "operation": "probe",
    "model": "",
    "pack": "",
    "checkpoint": "",
    "config": {},
    "output": ".",
    "options": {"uri": "/nowhere"},
}


class LoggableTests(unittest.TestCase):
    """A Job's arguments in its log line: bounded, secrets masked, every top-level key kept."""

    def test_small_arguments_are_logged_as_they_are(self):
        self.assertEqual(loggable(SLEEPER_PAYLOAD), SLEEPER_PAYLOAD)

    def test_long_strings_and_lists_are_cut_and_secrets_masked(self):
        logged = loggable(
            {
                "options": {
                    "rows": list(range(LOGGED_LIST_ITEMS + 5)),
                    "note": "x" * (LOGGED_STRING_CHARS + 100),
                    "header": "Authorization: Bearer abc.def",
                    "uri": "https://store.example/data.tar?X-Amz-Signature=abc",
                }
            }
        )["options"]
        self.assertEqual(logged["rows"], [*range(LOGGED_LIST_ITEMS), "<5 more items>"])
        self.assertEqual(logged["note"], "x" * LOGGED_STRING_CHARS + f"…<{LOGGED_STRING_CHARS + 100} chars>")
        self.assertEqual(logged["header"], "Authorization: [redacted]")  # the token too, not just "Bearer"
        self.assertEqual(logged["uri"], "https://store.example/data.tar?[redacted]")

    def test_a_nested_value_still_too_long_is_replaced_by_its_size_and_the_top_keeps_its_keys(self):
        request = {str(key): "z" * LOGGED_STRING_CHARS for key in range(LOGGED_LIST_ITEMS)}
        request |= {f"more{key}": "z" * LOGGED_STRING_CHARS for key in range(2 * LOGGED_LIST_ITEMS)}
        size = len(json.dumps(request))
        self.assertGreater(size, LOGGED_VALUE_CHARS)
        logged = loggable({"operation": "analyze", "options": {"request": request, "component": "gap"}})
        self.assertEqual(logged["operation"], "analyze")
        self.assertEqual(logged["options"], {"request": f"<{size} chars>", "component": "gap"})


class JobIdTests(unittest.TestCase):
    def test_the_job_id_is_derived_from_the_key(self):
        request = {"plan_id": "p", "project_id": "r3", "idempotency_key": "a" * 64}
        self.assertEqual(job_id(request), f"p.r3.{'a' * 32}")


class JobRequestTests(unittest.TestCase):
    """A scope's revision becomes the Job's execution project (its compute container) and names it."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def request(self, revision, stage):
        providers = WorkspaceProviders(Path(self.directory.name), defaults=local_defaults())
        client = OperationClient(None, providers, local_defaults())
        scope = OperationScope("plan_ops", revision, "run_ops", stage)
        request, _ = client.request(Submission(scope, "step"), Job(SLEEPER_PAYLOAD))
        return request

    def test_a_revision_3_job_runs_in_its_execution_project(self):
        for stage, container in ((Stage.RUN, "r3"), (Stage.FINAL_BENCHMARK, "r3-final_benchmark")):
            with self.subTest(stage=stage.value):
                request = self.request(3, stage)
                self.assertEqual(request["project_id"], container)
                self.assertTrue(job_id(request).startswith(f"plan_ops.{container}."))

    def test_only_a_final_benchmark_job_carries_the_sealed_grant(self):
        for stage in Stage:
            with self.subTest(stage=stage.value):
                payload = self.request(3, stage)["payload"]
                granted = True if stage is Stage.FINAL_BENCHMARK else None
                self.assertEqual(payload.get("sealed_grant"), granted)

    def test_a_revisions_operations_scope_their_jobs_with_their_stage(self):
        providers = WorkspaceProviders(Path(self.directory.name), defaults=local_defaults())
        client = OperationClient(None, providers, local_defaults())
        for stage in (Stage.RUN, Stage.FINAL_BENCHMARK):
            with self.subTest(stage=stage.value):
                operations = RevisionOperations(client, "plan_ops", 3, stage)
                step = operations.step("run_ops", "final_benchmark", 0, None)
                self.assertEqual(step.submission.scope.stage, stage)

    def test_a_different_revision_is_a_different_job(self):
        self.assertNotEqual(job_id(self.request(3, Stage.RUN)), job_id(self.request(4, Stage.RUN)))


class RunResultIdentityTests(unittest.TestCase):
    def test_a_run_result_carries_the_spec_revision(self):
        run = {"id": "run-1", "status": "succeeded", "graph": {"steps": []}, "steps": {}}
        result = run_result(
            {}, run, ResultScope({"revision": 3}, "task.v1", None, defaults=local_defaults())
        )
        self.assertEqual(result["revision"], 3)


class TrialResultTests(unittest.TestCase):
    """An HPO run's ``RunResult`` carries the winning trial's ``hyperparameters``."""

    @staticmethod
    def _run(results, components):
        return {
            "id": "run-1",
            "status": "succeeded",
            "reason": "graph_completed",
            "graph": {
                "steps": [
                    {"id": key, "part": "round", "component": components[key]}
                    for key in results
                ]
            },
            "steps": {key: {"status": "completed"} for key in results},
        }

    @staticmethod
    def _scope():
        return ResultScope({}, "task", None, defaults=local_defaults())

    def test_the_winning_trials_values_land_in_the_run_result(self):
        winner = {"sha256": "a" * 64, "uri": "u://a", "schema": "checkpoint"}
        loser = {"sha256": "b" * 64, "uri": "u://b", "schema": "checkpoint"}
        results = {
            "i1_train": {
                "checkpoint": winner,
                "provenance": {"hyperparameters": {"lr": 0.001}},
            },
            "i1_evaluate": {
                "metrics": {"iou": 0.9},
                "provenance": {"dataset_role": "proxy", "checkpoint": winner},
            },
            "i2_train": {"checkpoint": loser, "provenance": {"hyperparameters": {"lr": 0.01}}},
            "i2_evaluate": {
                "metrics": {"iou": 0.5},
                "provenance": {"dataset_role": "proxy", "checkpoint": loser},
            },
        }
        components = {
            "i1_train": "train.mask-grounding-dino",
            "i1_evaluate": "evaluate.mask-grounding-dino",
            "i2_train": "train.mask-grounding-dino",
            "i2_evaluate": "evaluate.mask-grounding-dino",
        }
        result = run_result(results, self._run(results, components), self._scope())
        self.assertEqual(result["hyperparameters"], {"lr": 0.01})

    def test_a_later_keep_best_result_is_not_mistaken_for_the_winner(self):
        winner = {"sha256": "a" * 64, "uri": "u://a", "schema": "checkpoint"}
        results = {
            "i1_train": {
                "checkpoint": winner,
                "provenance": {"hyperparameters": {"lr": 0.001}},
            },
            "i1_evaluate": {
                "metrics": {"iou": 0.9},
                "provenance": {"dataset_role": "proxy", "checkpoint": winner},
            },
            # keep_best echoes the winning checkpoint but is not a train step
            "i1_best": {"checkpoint": winner, "accepted": True},
        }
        components = {
            "i1_train": "train.m",
            "i1_evaluate": "evaluate.m",
            "i1_best": "selector.m",
        }
        result = run_result(results, self._run(results, components), self._scope())
        self.assertEqual(result["hyperparameters"], {"lr": 0.001})


class KilledJobTests(unittest.TestCase):
    def test_a_job_its_host_killed_fails_its_step_with_job_killed_and_what_to_do(self):
        """Not its work's failure and not retried by itself: the plan fails and the user resumes it."""
        request = {"plan_id": "plan-a", "project_id": "r1.run", "idempotency_key": "a" * 64}
        status = JobStatus(JobState.FAILED, "job_killed: its host killed it", 0.0, "job_killed")
        error = OperationClient.__new__(OperationClient)._failed(request, status)
        self.assertEqual((error.info.code, error.info.retryable), ("job_killed", False))
        self.assertIn("its host killed it", error.info.message)
        self.assertIn("resume the plan", error.info.details["remediation"])

    def test_a_job_its_worker_stopped_fails_its_step_with_its_code_and_is_not_retried_by_itself(self):
        """The worker stopped it when its accounting database failed: the plan fails and resumes by itself."""
        request = {"plan_id": "plan-a", "project_id": "r1.run", "idempotency_key": "a" * 64}
        code = "worker_accounting_unavailable"
        status = JobStatus(JobState.FAILED, f"{code}: the worker stopped it", 0.0, code)
        error = OperationClient.__new__(OperationClient)._failed(request, status)
        self.assertEqual((error.info.code, error.info.retryable), (code, False))
        self.assertIn("resumes by itself", error.info.details["remediation"])

    def test_a_job_its_worker_stopped_on_the_gpu_allowance_stops_the_run_on_its_budget(self):
        """QAA-165: cancelled by its worker's budget stop, the step cancels the run with the budget's stop
        cause, not as a cancel request; any other cancelled Job stays a cancel request."""
        request = {"plan_id": "plan-a", "project_id": "r1.run", "idempotency_key": "a" * 64}
        client = OperationClient.__new__(OperationClient)
        budget = JobStatus(JobState.CANCELLED, "budget_exhausted: stopped", 0.0, "budget_exhausted")
        self.assertEqual(client._cancelled(request, budget).code, "budget_exhausted")
        self.assertEqual(client._cancelled(request, JobStatus(JobState.CANCELLED)).code, "cancel_requested")


if __name__ == "__main__":
    unittest.main()
