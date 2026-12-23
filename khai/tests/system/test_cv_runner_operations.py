# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The runner's operation client (``runner.operations``) over the compute backend, every Job through
ComputeController (``compute_jobs``): idempotent submission, reconciliation after a restart, confirmed
cancellation, timeouts, typed failures and what each Job stages."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from compute_jobs import CV_IMAGE, NO_CV_IMAGE, ComputeJobs, sleeping
from cv_support import local_defaults, mgd_datasets

from khai.core.cv.container import INPUTS_DIR, JobState, Stage
from khai.core.errors import KhaiError
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.runner.operations import (
    DatasetOperations,
    Job,
    OperationClient,
    OperationFailed,
    OperationScope,
    Submission,
)
from khai.harness.cv.runner.workspace import WorkspaceProviders

SCOPE = OperationScope("plan_ops", 3, "run_ops", Stage.PLANNING)
PROBE_PAYLOAD = {
    "contract_version": 1,
    "operation": "probe",
    "model": "",
    "pack": "",
    "checkpoint": "",
    "config": {},
    "output": ".",
    "options": {"uri": "nowhere"},
}


class Recording:
    """A site's Jobs, counting what it forwards; ``unreachable`` submits fail before reaching the
    controller."""

    def __init__(self, site, unreachable=0):
        self.site, self.unreachable = site, unreachable
        self.calls, self.requests = {"submit": 0, "status": 0}, []

    def submit(self, request, control=None):
        if self.unreachable:
            self.unreachable -= 1
            raise ConnectionError("controller unreachable")
        self.calls["submit"] += 1
        self.requests.append(request)
        return self.site.submit(request, control)

    def status(self, request):
        self.calls["status"] += 1
        return self.site.status(request)

    def stage(self, request, files):
        return self.site.stage(request, files)

    def outputs(self, request):
        return self.site.outputs(request)

    def cancel(self, request):
        return self.site.cancel(request)


class CancelWhenStarted:
    """Run control that requests a cancel once a Job of ``compute`` marked itself started (it runs)."""

    def __init__(self, compute):
        self.compute = compute

    def check_cancelled(self):
        if any((folder / "started").exists() for folder in self.compute.job_folders()):
            raise RunCancelled("cancel_requested", "The run was asked to stop")


@unittest.skipUnless(CV_IMAGE, NO_CV_IMAGE)
class OperationClientTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.providers = WorkspaceProviders(self.root / "state", defaults=local_defaults())
        # Snapshot Jobs on the fixture's own worker
        self.datasets = mgd_datasets(self.providers, self.root / "data")
        self.compute = None

    def tearDown(self):
        self.directory.cleanup()

    def ports(self, unreachable=0):
        """A new site's Jobs, recorded (on this test's worker and folders, as after a restart), twice:
        the recording and the Jobs the client runs on."""
        if self.compute is None:
            self.compute = ComputeJobs(self.root)
        recording = Recording(self.compute.new_site(), unreachable)
        return recording, recording

    def client(self, site):
        return OperationClient(site, self.providers, local_defaults())

    def jobs(self):
        return self.compute.job_folders() if self.compute is not None else []

    def sleeping(self):
        """Jobs that sleep on the worker until cancelled, and their compute instance."""
        compute = ComputeJobs(self.root, argv=sleeping())
        return compute, compute.site

    def assert_cancelled(self, ports, compute):
        """The Job's cancel was confirmed and its Project's container stopped."""
        intent = json.loads(next((self.providers.work / SCOPE.run_id / "operations").iterdir()).read_text())
        self.assertEqual(ports.status(intent["request"]).state, JobState.CANCELLED)
        self.assertEqual(compute.open_projects(SCOPE.plan_id), [])

    def profile_job(self):
        payload = {
            **PROBE_PAYLOAD,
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
        answer = self.client(ports).run(submission, self.profile_job()).document(self.providers.artifacts)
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
        compute, ports = self.sleeping()
        with self.assertRaises(RunCancelled):
            self.client(ports).run(
                Submission(SCOPE, "run.sleep", control=CancelWhenStarted(compute)), Job(PROBE_PAYLOAD)
            )
        self.assert_cancelled(ports, compute)

    def test_a_cancel_reaches_a_staging_job_through_the_dataset_services(self):
        compute, ports = self.sleeping()
        services = DatasetOperations(self.client(ports), SCOPE, CancelWhenStarted(compute))
        with self.assertRaises(RunCancelled):
            services.probe(str(self.root / "somewhere"))  # a staging Job, stopped by the session's cancel
        self.assert_cancelled(ports, compute)

    def test_a_job_past_its_timeout_is_cancelled_and_fails_retryably(self):
        compute, ports = self.sleeping()
        with self.assertRaises(OperationFailed) as raised:
            self.client(ports).run(Submission(SCOPE, "run.sleep"), Job(PROBE_PAYLOAD, (), timeout_s=5))
        self.assertTrue(raised.exception.info.retryable)
        self.assert_cancelled(ports, compute)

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
                    self.assertEqual(services.snapshot(str(location), kind)["profile"]["sample_count"], 2)
                else:  # a run's failed step stays failed on resume
                    with self.assertRaises(OperationFailed):
                        services.snapshot(str(location), kind)
        self.assertEqual(len(self.jobs()), 3)  # two planning attempts, one run Job


if __name__ == "__main__":
    unittest.main()
