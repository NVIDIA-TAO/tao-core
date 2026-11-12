# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A site's Jobs (``khai.harness.cv.runner.operations``: ``Compute``, ``ComputeSite``) over a fake
ComputeController whose worker runs each Job on the mounted folders (the controller's own wait and
dispatch retry, its Project generations and plan close / cancel), and the Job client on them."""

import asyncio
import hashlib
import json
import tempfile
import threading
import unittest
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from khai.core.contracts.compute_projects import ProjectState, project_handle, project_key
from khai.core.contracts.jobs import JobState as ComputeState
from khai.core.contracts.jobs import job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.cv.container import JobState, Stage
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.errors import ConflictError, ErrorCategory, ErrorInfo, ProviderError, ValidationError
from khai.harness.cv.loop.session import GearExecution
from khai.harness.cv.runner.operations import (
    ComputeSite,
    Job,
    OperationClient,
    OperationFailed,
    OperationScope,
    Submission,
    job_id,
)
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.stores import ContainerPaths, Stores
from khai.integrations.compute.backends.registered import ComputeTimings, RegisteredCompute
from khai.integrations.compute.controller import ComputeController

PYTORCH = "registry.example/tao-pytorch@sha256:" + "a" * 64
DATA_SERVICES = "registry.example/tao-data-services@sha256:" + "b" * 64
SCOPE = AccessScope(user_id="worker-user", workspace_id="worker-space")
TARGET = "gpu-server"
FAST = ComputeTimings(poll_seconds=0.01, project_ready_seconds=2, worker_wait_seconds=1, submit_seconds=2)
PAYLOAD = {"contract_version": 1, "operation": "probe", "model": "", "pack": "", "checkpoint": ""}
PAYLOAD |= {"config": {}, "output": ".", "options": {"uri": "s3://data/proxy"}}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class FakeJob:
    spec: object
    state: ComputeState = ComputeState.RUNNING
    exit_code: int | None = None
    error: ErrorInfo | None = None


@dataclass
class FakeProject:
    spec: object
    state: ProjectState = ProjectState.READY
    error: ErrorInfo | None = None


@dataclass
class FakeController:
    """A ComputeController whose worker runs each Job at once on the mounted Job folder, ending as
    ``outcome`` says (``succeed`` writes the Job's outputs)."""

    scope: object = SCOPE
    plugins: dict = field(default_factory=lambda: {TARGET: None})
    outcome: str = "succeed"
    busy: int = 0  # submits refused as not dispatched before one is accepted
    uncertain: bool = False
    hold: bool = False  # container Jobs stay running
    reject: int = 0  # submits rejected after their submission key was recorded (lookup finds none)
    used_keys: dict = field(default_factory=dict)  # submission key -> Job key: one per key, as the journal
    projects: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)
    mounted_requests: list = field(default_factory=list)

    async def prepare_project(self, spec):
        self.calls.append(("prepare_project", spec.key.project_id))
        handle = project_handle(spec)
        self.projects.setdefault(handle, FakeProject(spec))
        return handle

    async def lookup_project(self, key):
        return next((handle for handle in self.projects if handle.key == key), None)

    async def get_project(self, handle):
        return self.projects[handle]

    async def close_project(self, handle):
        self.calls.append(("close_project", handle.key.project_id))
        if any(not job.state.terminal for job in self._jobs_of(handle)):
            raise ConflictError("project_has_active_job", "Cannot close a Project with active Jobs")
        self.projects[handle].state = ProjectState.CLOSED
        return self.projects[handle]

    async def cancel_project(self, handle):
        self.calls.append(("cancel_project", handle.key.project_id))
        self.projects[handle].state = ProjectState.CANCELLED
        for job in self._jobs_of(handle):
            if not job.state.terminal:
                job.state, job.exit_code = ComputeState.CANCELLED, 137
        return self.projects[handle]

    async def submit(self, spec):
        if self.busy:
            self.busy -= 1
            raise ConflictError(
                "project_job_busy", "busy", {"request_admission": "not_dispatched"}, retryable=True
            )
        handle = job_handle(spec)
        if handle in self.jobs:
            return handle
        if self.used_keys.setdefault(spec.submission_key, spec.key) != spec.key:
            raise ConflictError("submission_key_conflict", "The submission key names another Job")
        if self.reject:
            self.reject -= 1
            raise ProviderError("job_rejected", "rejected")
        self.calls.append(("submit", spec.key.execution.job_id))
        project = next(p for h, p in self.projects.items() if h.key == project_key(spec.key))
        assert project.state is ProjectState.READY, "submitted to a Project that is not ready"
        self.jobs[handle] = job = FakeJob(spec)
        if not self.hold:
            self._run(job)
        return handle

    async def _open_plan_projects(self, plan_id):
        handles = sorted(
            (handle for handle in self.projects if handle.key.plan_id == plan_id),
            key=lambda handle: handle.key.project_id,
        )
        return [handle for handle in handles if not self.projects[handle].state.terminal]

    # the real controller's methods over this fake's Projects and Jobs
    wait_project_ready = ComputeController.wait_project_ready
    submit_when_dispatched = ComputeController.submit_when_dispatched
    start_job = ComputeController.start_job
    find_job = ComputeController.find_job
    cancel_generations = ComputeController.cancel_generations
    close_plan = ComputeController.close_plan
    cancel_plan = ComputeController.cancel_plan
    _generations = ComputeController._generations

    async def lookup(self, key, submission_key):
        if self.uncertain:
            raise ConflictError("job_submission_unknown", "Reconcile the previous submission attempt")
        return next((h for h in self.jobs if h.key == key and h.submission_key == submission_key), None)

    async def get(self, handle):
        return self.jobs[handle]

    async def logs(self, handle, *, tail, max_bytes):
        return SimpleNamespace(text="loading model\nTraceback: boom\napi_key=sk-secretsecret12345\n")

    def _jobs_of(self, handle):
        return [job for job in self.jobs.values() if project_key(job.spec.key) == handle.key]

    def _run(self, job):
        """Read the Job's request in the mounted Job folder; end as ``outcome`` says."""
        container = job.spec.container
        jobs = next(mount for mount in container.mounts if not mount.read_only)
        host = lambda path: Path(jobs.source) / Path(path).relative_to(jobs.target)  # noqa: E731
        argv = dict(zip(container.argv[2::2], container.argv[3::2]))
        request = json.loads(host(argv["--job"]).read_text())
        self.mounted_requests.append(request)
        if self.outcome in ("fail", "cancelled"):
            code = 20 if self.outcome == "fail" else 10
            job.state, job.exit_code = ComputeState.FAILED, code
            job.error = ErrorInfo(
                code="container_exit", message=f"exited {code}", category=ErrorCategory.PROVIDER
            )
            return
        report = json.dumps({"reachable": True}).encode()
        usage = {"gpu_seconds": 12.5, "wall_seconds": 12.5}
        result = {"contract_version": 1, "operation": request["operation"], "model": "", "task_profile": ""}
        result = json.dumps(
            {**result, "status": "succeeded", "report": "report.json", "usage": usage}
        ).encode()
        files = {"report.json": report, "result.json": result}
        entries = [
            {"path": n, "sha256": sha256(d), "schema": "json", "size": len(d)} for n, d in files.items()
        ]
        files["manifest.json"] = json.dumps({"files": entries}).encode()
        for name, data in files.items():
            (host(argv["--outputs"]) / name).write_bytes(data)
        job.state, job.exit_code = ComputeState.SUCCEEDED, 0


class LoopThread:
    """An event loop on its own thread, standing in for the gateway's."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.loop.close()


def request(operation="probe", plan_id="plan-a", project_id="r1", key="k" * 64, **options):
    return {
        "operation": operation,
        "payload_type": "khai.cv.operation",
        "payload": {**PAYLOAD, "operation": operation, **({"options": options} if options else {})},
        "plan_id": plan_id,
        "project_id": project_id,
        "run_id": "default",
        "step_id": f"planning.{operation}",
        "stage": "planning",
        "idempotency_key": key,
        "inputs": [],
    }


JOB = job_id(request())
IMAGES = GearExecution(
    {"pytorch": PYTORCH, "data_services": DATA_SERVICES}, "pytorch", {"probe": "data_services"}
)


def result_of(site, job):
    return json.loads((site.outputs(job) / "result.json").read_text())


class ComputeBackendTestCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.directory = Path(holder.name)
        self.controller = FakeController()
        self.loop = LoopThread()
        self.addCleanup(self.loop.stop)
        self.compute = self.make_compute()
        self.execution = replace(IMAGES, root=self.directory / "compute")
        self.site = ComputeSite(self.compute, self.execution, self.make_paths())

    def make_compute(self):
        async def connect():
            return self.controller

        compute = RegisteredCompute(connect, FAST)
        compute.start(self.loop.loop)
        return compute

    def make_paths(self):
        self.data, self.models = self.directory / "datasets", self.directory / "models"
        self.data.mkdir(exist_ok=True)
        self.models.mkdir(exist_ok=True)
        return ContainerPaths.of(
            Stores(self.data, self.models), load_cv_defaults()["packs"]["container"]["roots"]
        )

    def submitted(self, kind="submit"):
        return [name for call, name in self.controller.calls if call == kind]

    def state(self, job=None):
        return self.site.status(job or request()).state


class SubmissionTests(ComputeBackendTestCase):
    def test_a_job_runs_in_its_images_project_on_the_mounted_folders(self):
        path = self.directory / "input"
        path.write_bytes(b"weights")
        job = request("snapshot", location=str(self.data / "pas" / "proxy"))
        self.site.stage(job, {sha256(b"weights"): path})
        self.site.submit(job)

        status = self.site.status(job)
        self.assertEqual((status.state, status.gpu_seconds), (JobState.SUCCEEDED, 12.5))
        self.assertEqual(result_of(self.site, job)["report"], "report.json")
        folder = self.directory / "compute" / "jobs" / JOB
        self.assertEqual(self.site.outputs(job), folder / "outputs")
        self.assertEqual((folder / "inputs" / sha256(b"weights")).stat().st_ino, path.stat().st_ino)
        (sent,) = self.controller.mounted_requests
        self.assertEqual(sent["payload"]["options"]["location"], "/khai/data/pas/proxy")
        (project,) = self.controller.projects.values()
        container = project.spec.container
        self.assertEqual(project.spec.key.project_id, "r1.pytorch.1")
        self.assertEqual(container.argv, ("khai-op", "idle"))
        self.assertIsNone(container.data_dir_mount)
        self.assertEqual(container.docker_options, {"init": True})
        self.assertEqual(
            [(m.source, m.target, m.read_only) for m in container.mounts],
            [
                (str(folder.parent), "/khai/jobs", False),
                (str(self.data), "/khai/data", True),
                (str(self.models), "/khai/models", True),
            ],
        )
        (spec,) = [job.spec for job in self.controller.jobs.values()]
        inside = f"/khai/jobs/{JOB}"
        self.assertEqual(
            spec.container.argv,
            ("khai-op", "run", "--job", f"{inside}/job.json", "--inputs", f"{inside}/inputs")
            + ("--outputs", f"{inside}/outputs"),
        )
        self.assertEqual(spec.submission_key, JOB)

    def test_a_host_path_outside_the_stores_is_refused_before_the_job_is_submitted(self):
        with self.assertRaises(ValidationError) as raised:
            self.site.submit(request("snapshot", location="/home/someone/data"))
        self.assertEqual(raised.exception.code, "path_outside_stores")
        self.assertEqual(self.submitted(), [])

    def test_a_rejected_job_moved_to_the_next_generation_gets_its_own_submission_key(self):
        self.controller.reject = 1
        with self.assertRaises(ProviderError):
            self.site.submit(request())
        self.compute.call(lambda controller: controller.cancel_plan("plan-a"))
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        self.assertEqual(job.spec.submission_key, f"{JOB}.g2")
        self.assertEqual(self.state(), JobState.SUCCEEDED)

    def test_a_busy_worker_is_asked_again_and_a_repeated_submit_is_left_alone(self):
        self.controller.busy = 2
        self.site.submit(request())
        self.site.submit(request())
        self.assertEqual(self.submitted(), [JOB])

    def test_a_job_intended_but_never_accepted_is_unknown_and_submitted_again(self):
        compute_after_restart = self.make_compute()
        lost = ProviderError("lost", "lost")
        with mock.patch.object(FakeController, "submit", side_effect=lost), self.assertRaises(ProviderError):
            self.site.submit(request())
        self.assertTrue((self.directory / f"compute/jobs/{JOB}/job.json").is_file())
        site = ComputeSite(compute_after_restart, self.execution, self.make_paths())
        self.assertIsNone(site.status(request()))
        site.submit(request())
        self.assertEqual(site.status(request()).state, JobState.SUCCEEDED)

    def test_an_uncertain_submission_reports_running_and_is_never_repeated(self):
        self.site.submit(request())
        self.controller.uncertain = True
        self.assertEqual(self.state(), JobState.RUNNING)
        self.site.submit(request())
        self.assertEqual(self.submitted(), [JOB])

    def test_an_unknown_job_has_no_status(self):
        self.assertIsNone(self.site.status(request(key="u" * 64)))

    def test_a_project_that_never_becomes_ready_fails_the_submit(self):
        error = ErrorInfo(code="image_pull_failed", message="x", category=ErrorCategory.PROVIDER)

        async def failing(handle):
            return SimpleNamespace(state=ProjectState.FAILED, error=error)

        with mock.patch.object(FakeController, "get_project", side_effect=failing):
            with self.assertRaises(ProviderError) as raised:
                self.site.submit(request())
        self.assertEqual(raised.exception.code, "project_not_ready")
        self.assertIn("image_pull_failed", raised.exception.info.message)


class StatusTests(ComputeBackendTestCase):
    def test_a_failed_job_reports_the_error_and_its_masked_log_tail(self):
        self.controller.outcome = "fail"
        self.site.submit(request())
        status = self.site.status(request())
        self.assertEqual(status.state, JobState.FAILED)
        self.assertIn("container_exit: exited 20 (exit code 20)", status.error)
        self.assertIn("Traceback: boom", status.error)
        self.assertIn("api_key=[redacted]", status.error)
        self.assertNotIn("sk-secret", status.error)

    def test_khai_ops_cancelled_exit_is_a_cancel(self):
        self.controller.outcome = "cancelled"
        self.site.submit(request())
        self.assertEqual(self.state(), JobState.CANCELLED)

    def test_a_cancel_stops_the_project_counts_once_the_status_says_so_and_states_map(self):
        self.controller.hold = True
        self.site.submit(request())
        self.assertEqual(self.state(), JobState.RUNNING)
        self.site.cancel(request())
        self.assertEqual(self.submitted("cancel_project"), ["r1.data_services.1"])
        self.assertEqual(self.state(), JobState.CANCELLED)
        (job,) = self.controller.jobs.values()
        for compute, expected in (
            (ComputeState.SUBMITTED, JobState.QUEUED),
            (ComputeState.STARTING, JobState.QUEUED),
            (ComputeState.RUNNING, JobState.RUNNING),
            (ComputeState.UNKNOWN, JobState.RUNNING),
            (ComputeState.CANCELLED, JobState.CANCELLED),
        ):
            job.state = compute
            self.assertEqual(self.state(), expected, compute)


class ProjectLifecycleTests(ComputeBackendTestCase):
    def test_each_image_gets_its_own_project_prepared_on_its_first_job(self):
        for number, operation in enumerate(("probe", "profile", "snapshot")):
            self.site.submit(request(operation, key=str(number) * 64))
        images = sorted(p.spec.container.image for p in self.controller.projects.values())
        self.assertEqual(images, sorted([DATA_SERVICES, PYTORCH]))

    def test_closing_a_plan_closes_its_projects_and_cancels_one_still_running(self):
        self.site.submit(request("probe"))
        self.controller.hold = True
        self.site.submit(request("train", key="2" * 64))
        self.site.submit(request("probe", plan_id="plan-b", key="3" * 64))
        self.compute.call(lambda controller: controller.close_plan("plan-a"))
        self.assertEqual(self.submitted("close_project"), ["r1.data_services.1", "r1.pytorch.1"])
        self.assertEqual(self.submitted("cancel_project"), ["r1.pytorch.1"])
        states = {
            (p.spec.key.plan_id, p.spec.key.project_id): p.state for p in self.controller.projects.values()
        }
        self.assertEqual(states["plan-b", "r1.data_services.1"], ProjectState.READY)

    def test_cancelling_a_plan_cancels_its_open_projects(self):
        self.site.submit(request("probe"))
        self.compute.call(lambda controller: controller.cancel_plan("plan-a"))
        self.compute.call(lambda controller: controller.cancel_plan("plan-a"))
        self.assertEqual(self.submitted("cancel_project"), ["r1.data_services.1"])

    def test_a_later_stage_of_the_plan_prepares_the_next_generation(self):
        self.site.submit(request("probe"))
        self.compute.call(lambda controller: controller.close_plan("plan-a"))
        self.site.submit(request("probe", key="2" * 64))
        self.assertEqual(self.submitted("prepare_project"), ["r1.data_services.1", "r1.data_services.2"])
        self.assertEqual(self.state(request("probe", key="2" * 64)), JobState.SUCCEEDED)

    def test_closing_a_plan_finds_its_projects_in_the_controllers_journal(self):
        self.site.submit(request("probe"))
        # a new process, whatever images it configures
        self.make_compute().call(lambda controller: controller.close_plan("plan-a"))
        self.assertEqual(self.submitted("close_project"), ["r1.data_services.1"])


class OperationClientTests(ComputeBackendTestCase):
    """The harness's Job client on this backend, as a gear session drives it."""

    def setUp(self):
        super().setUp()
        defaults = load_cv_defaults()
        defaults["execution"]["poll_s"] = 0.01
        self.workspace = WorkspaceProviders(self.directory / "runner", defaults=defaults)
        self.client = OperationClient(self.site, self.workspace, defaults)
        self.submission = Submission(OperationScope("plan-a", 1, "default", Stage.PLANNING), "planning.probe")

    def test_a_job_runs_its_outputs_land_in_the_cache_and_its_id_names_its_folder(self):
        bundle = self.workspace.artifacts.put_json({"rows": 3})
        request_, _ = self.client.request(self.submission, Job(PAYLOAD, (bundle,)))
        outcome = self.client.run(self.submission, Job(PAYLOAD, (bundle,)))
        self.assertEqual(outcome.document(self.workspace.artifacts), {"reachable": True})
        folder = self.directory / "compute" / "jobs" / job_id(request_)
        self.assertTrue((folder / "inputs" / bundle["sha256"]).is_file())
        self.assertTrue((folder / "job.json").is_file())

    def test_a_failed_job_raises_with_the_workers_log(self):
        self.controller.outcome = "fail"
        with self.assertRaises(OperationFailed) as raised:
            self.client.run(self.submission, Job(PAYLOAD))
        self.assertIn("Traceback: boom", raised.exception.info.message)


if __name__ == "__main__":
    unittest.main()
