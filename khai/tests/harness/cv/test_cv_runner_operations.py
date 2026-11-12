# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runner's operation client (``runner.operations``) over the local backend (``runner.local``):
idempotent submission, reconciliation after a restart, confirmed cancellation, timeouts, typed
failures and what each Job stages. Real Jobs run ``KHAI_OP`` (the khai.cv environment's khai-op)."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from harness_cv_support import KHAI_OP, NO_KHAI_OP, local_defaults, mgd_datasets

from khai.core.cv.container import INPUTS_DIR, JobState, Stage
from khai.core.errors import KhaiError
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.runner.local import local_ports
from khai.harness.cv.runner.operations import (
    DatasetOperations,
    Job,
    OperationClient,
    OperationFailed,
    OperationPorts,
    OperationScope,
    Submission,
    job_id,
)
from khai.harness.cv.runner.results import ResultScope, run_result
from khai.harness.cv.runner.workspace import WorkspaceProviders

SCOPE = OperationScope("plan_ops", 3, "run_ops", Stage.PLANNING)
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


def sleeper(marker):
    """A ``khai-op`` stand-in whose Job writes its process id to ``marker`` and sleeps (a long GPU
    operation that never reads its cancel file)."""
    code = (
        f"import os,time; from pathlib import Path; Path({str(marker)!r}).write_text(str(os.getpid())); "
        "time.sleep(30)"
    )
    return [sys.executable, "-c", code]


class Recording:
    """An ExecutionPort that counts what it forwards; ``unreachable`` submits fail before reaching the
    backend."""

    def __init__(self, port, unreachable=0):
        self.port, self.unreachable = port, unreachable
        self.calls, self.requests = {"submit": 0, "status": 0}, []

    def submit(self, job_id, job):
        if self.unreachable:
            self.unreachable -= 1
            raise ConnectionError("backend unreachable")
        self.calls["submit"] += 1
        self.requests.append(job)
        return self.port.submit(job_id, job)

    def status(self, job_id):
        self.calls["status"] += 1
        return self.port.status(job_id)

    def result(self, job_id):
        return self.port.result(job_id)

    def cancel(self, job_id):
        return self.port.cancel(job_id)


class CancelWhen:
    """Run control that requests a cancel once ``marker`` exists (the Job is running)."""

    def __init__(self, marker):
        self.marker = marker

    def check_cancelled(self):
        if self.marker.exists():
            raise RunCancelled("cancel_requested", "The run was asked to stop")


@unittest.skipUnless(KHAI_OP, NO_KHAI_OP)
class OperationClientTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.providers = WorkspaceProviders(self.root / "state", defaults=local_defaults())
        # Snapshot Jobs under state/execution
        self.datasets = mgd_datasets(self.providers, self.root / "data")

    def tearDown(self):
        self.directory.cleanup()

    def ports(self, unreachable=0):
        """A recording ExecutionPort over a new local backend (``<root>/execution``) and that
        backend's files."""
        local = local_ports(self.root / "execution", [KHAI_OP])
        recording = Recording(local.execution, unreachable)
        return recording, OperationPorts(recording, local.files)

    def client(self, ports):
        return OperationClient(ports, self.providers, local_defaults())

    def jobs(self):
        folder = self.root / "execution"
        return sorted(folder.iterdir()) if folder.is_dir() else []

    def profile_job(self):
        payload = {
            **SLEEPER_PAYLOAD,
            "operation": "profile",
            "options": {"dataset": self.datasets["proxy"]},
        }
        return Job(payload, (self.datasets["proxy"],))

    def test_a_repeated_key_is_the_same_job(self):
        _, ports = self.ports()
        client, submission = self.client(ports), Submission(SCOPE, "planning.profile")
        answer = client.run(submission, self.profile_job()).document(client.cache)
        self.assertEqual((answer["role"], answer["sample_count"]), ("proxy", 2))
        self.assertEqual(client.run(submission, self.profile_job()).document(client.cache), answer)
        self.assertEqual(len(self.jobs()), 1)  # one Job for one key, ever

    def test_a_restart_reconciles_with_status_instead_of_resubmitting(self):
        first, ports = self.ports()
        submission = Submission(SCOPE, "planning.profile")
        answer = (
            self.client(ports).run(submission, self.profile_job()).document(self.providers.artifacts)
        )
        self.assertEqual(len(list((self.providers.work / SCOPE.run_id / "operations").iterdir())), 1)
        restarted, ports = self.ports()  # a new process: a new backend over the same folders
        rerun = self.client(ports).run(submission, self.profile_job()).document(self.providers.artifacts)
        self.assertEqual(rerun, answer)
        # Reconciled, not resubmitted
        self.assertEqual((first.calls["submit"], restarted.calls["submit"]), (1, 0))
        self.assertGreaterEqual(restarted.calls["status"], 1)
        self.assertEqual(len(self.jobs()), 1)

    def test_an_unconfirmed_submission_is_submitted_once(self):
        recording, ports = self.ports(unreachable=1)
        submission = Submission(SCOPE, "planning.profile")
        with self.assertRaises(ConnectionError):
            self.client(ports).run(submission, self.profile_job())  # the intent is persisted first
        self.client(ports).run(submission, self.profile_job())
        self.assertEqual(recording.calls["submit"], 1)

    def test_inputs_are_staged_by_sha256_and_a_cached_output_is_the_same_object(self):
        _, ports = self.ports()
        client = self.client(ports)
        first = client.run(Submission(SCOPE, "planning.profile"), self.profile_job())
        staged = {path.name for path in (self.jobs()[0] / INPUTS_DIR).iterdir()}
        self.assertIn(self.datasets["proxy"]["sha256"], staged)
        again = client.run(Submission(SCOPE, "planning.profile-again"), self.profile_job())
        self.assertEqual(len(self.jobs()), 2)  # another Job on the same inputs
        report = first.result["report"]
        self.assertEqual(again.files[report], first.files[report])  # the same cached object

    def test_a_planning_check_stages_each_snapshots_bundle_and_manifest_and_no_image(self):
        recording, ports = self.ports()
        services = DatasetOperations(self.client(ports), SCOPE)
        roles = {role: self.datasets[role] for role in ("proxy", "mining_pool")}
        services.check_disjoint(roles)
        services.check_embeddings(tuple(roles.values()), "fixture-v1")
        services.profile(roles["proxy"])
        bundles = {role: self.providers.artifacts.read_json(ref) for role, ref in roles.items()}
        images = {
            file["sha256"]
            for bundle in bundles.values()
            for name, file in bundle["files"].items()
            if name.startswith("images/")
        }
        read = {
            role: {roles[role]["sha256"], bundle["files"][bundle["manifest"]]["sha256"]}
            for role, bundle in bundles.items()
        }
        reads = {
            "check_disjoint": read["proxy"] | read["mining_pool"],
            "check_embeddings": read["proxy"] | read["mining_pool"],
            "profile": read["proxy"],
        }
        self.assertEqual(sorted(request["operation"] for request in recording.requests), sorted(reads))
        for request in recording.requests:
            staged = {ref["sha256"] for ref in request["inputs"]}
            self.assertLessEqual(reads[request["operation"]], staged, request["operation"])
            self.assertFalse(staged & images, request["operation"])

    def test_cancel_ends_in_a_confirmed_terminal_state(self):
        marker = self.root / "job.pid"
        ports = local_ports(self.root / "sleeper", sleeper(marker))
        with self.assertRaises(RunCancelled):
            self.client(ports).run(
                Submission(SCOPE, "run.sleep", control=CancelWhen(marker)), Job(SLEEPER_PAYLOAD)
            )
        intent = json.loads(
            next((self.providers.work / SCOPE.run_id / "operations").iterdir()).read_text()
        )
        self.assertEqual(ports.execution.status(intent["job_id"]).state, JobState.CANCELLED)  # confirmed
        with self.assertRaises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)  # the worker process is gone

    def test_a_cancel_reaches_a_staging_job_through_the_dataset_services(self):
        marker = self.root / "job.pid"
        ports = local_ports(self.root / "sleeper", sleeper(marker))
        services = DatasetOperations(self.client(ports), SCOPE, CancelWhen(marker))
        with self.assertRaises(RunCancelled):
            services.probe("/data/somewhere")  # a staging Job, stopped by the session's cancel
        with self.assertRaises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)  # the worker process is gone

    def test_a_job_past_its_timeout_is_cancelled_and_fails_retryably(self):
        marker = self.root / "job.pid"
        client = self.client(local_ports(self.root / "sleeper", sleeper(marker)))
        with self.assertRaises(OperationFailed) as raised:
            client.run(Submission(SCOPE, "run.sleep"), Job(SLEEPER_PAYLOAD, (), timeout_s=0.5))
        self.assertTrue(raised.exception.info.retryable)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)

    def test_a_failed_job_surfaces_the_workers_typed_error(self):
        _, ports = self.ports()
        services = DatasetOperations(self.client(ports), SCOPE)
        artifacts = self.providers.artifacts
        leaked = artifacts.put_json(
            {**artifacts.read_json(self.datasets["proxy"]), "role": "mining_pool"}, "khai.dataset.v1"
        )
        with self.assertRaises(OperationFailed) as raised:
            services.check_disjoint({"proxy": self.datasets["proxy"], "mining_pool": leaked})
        self.assertIsInstance(raised.exception, KhaiError)
        self.assertEqual(
            (raised.exception.code, raised.exception.category.value), ("role_overlap", "validation")
        )
        with self.assertRaises(OperationFailed) as missing:
            services.check_embeddings((self.datasets["proxy"],), "another-space")
        self.assertIn("another-space", missing.exception.message)

    def test_a_planning_job_that_failed_runs_again_and_a_run_job_that_failed_is_re_attached(self):
        kind = {"role": "proxy", "format": "mgd.referring"}
        _, ports = self.ports()
        for stage, again in ((Stage.PLANNING, True), (Stage.RUN, False)):
            with self.subTest(stage=stage.value):
                location = self.root / f"later-{stage.value}"
                location.mkdir()
                scope = OperationScope("plan_ops", 3, f"run_{stage.value}", stage)
                services = DatasetOperations(self.client(ports), scope)
                with self.assertRaises(OperationFailed):
                    services.snapshot(str(location), kind)  # not prepared yet: the same key later
                shutil.copytree(self.root / "data" / "proxy", location, dirs_exist_ok=True)
                if again:  # a later check sees the data (or code) now
                    self.assertEqual(
                        services.snapshot(str(location), kind)["profile"]["sample_count"], 2
                    )
                else:  # a run's failed step stays failed on resume
                    with self.assertRaises(OperationFailed):
                        services.snapshot(str(location), kind)
        self.assertEqual(len(self.jobs()), 3)  # two planning attempts, one run Job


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
        client = OperationClient(OperationPorts(None, None), providers, local_defaults())
        scope = OperationScope("plan_ops", revision, "run_ops", stage)
        request, _ = client.request(Submission(scope, "step"), Job(SLEEPER_PAYLOAD))
        return request

    def test_a_revision_3_job_runs_in_its_execution_project(self):
        for stage, container in ((Stage.RUN, "r3"), (Stage.FINAL_BENCHMARK, "r3-final_benchmark")):
            with self.subTest(stage=stage.value):
                request = self.request(3, stage)
                self.assertEqual(request["project_id"], container)
                self.assertTrue(job_id(request).startswith(f"plan_ops.{container}."))

    def test_a_different_revision_is_a_different_job(self):
        self.assertNotEqual(job_id(self.request(3, Stage.RUN)), job_id(self.request(4, Stage.RUN)))


class RunResultIdentityTests(unittest.TestCase):
    def test_a_run_result_carries_the_spec_revision(self):
        run = {"id": "run-1", "status": "succeeded", "graph": {"steps": []}, "steps": {}}
        result = run_result(
            {}, run, ResultScope({"revision": 3}, "task.v1", None, defaults=local_defaults())
        )
        self.assertEqual(result["revision"], 3)


if __name__ == "__main__":
    unittest.main()
