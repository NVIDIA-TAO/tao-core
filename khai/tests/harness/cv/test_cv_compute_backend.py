# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A gear site's Jobs (``khai.harness.cv.site.site.ExecutionSite``) over a fake ComputeController whose
worker runs each Job on the mounted folders, or with its transfers through a fake S3 bucket into its
data directory (the controller's own wait and dispatch retry, its Project generations and plan close /
cancel): the containers a session opens once it is known how the worker gets the site's files, and the
Job client on them."""

import asyncio
import grp
import hashlib
import json
import logging
import os
import pwd
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest import mock

from test_study_evaluation import _blind

from khai.core.contracts.compute_projects import ProjectState, project_handle, project_key
from khai.core.contracts.jobs import JobState as ComputeState
from khai.core.contracts.jobs import TransferDirection, job_handle
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.contracts.workers import MOUNT_CHECK_FILE
from khai.core.cv.container import (
    COLLECTED_FILE,
    INPUTS_DIR,
    RESULT_FILE,
    JobState,
    Stage,
)
from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.schema.code import (
    CodeBundle,
    bundle_digest,
    execution_identity,
    execution_key,
    source_digest,
)
from khai.core.cv.validation import canonical_json
from khai.core.errors import (
    ConflictError,
    ErrorCategory,
    ErrorInfo,
    KhaiError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.harness.cv import code_sessions
from khai.harness.cv.context import CvContext
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.loop.actions import run_action
from khai.harness.cv.loop.session import GearExecution, SessionConfig
from khai.harness.cv.offers import DescribeStore, Offers
from khai.harness.cv.offers.check import HOST
from khai.harness.cv.runner.operations import (
    Job,
    OperationClient,
    OperationFailed,
    OperationScope,
    Submission,
    job_execution,
    job_id,
    job_usage,
)
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.sessions.records import SessionCancel
from khai.harness.cv.site import files, placement, transfers
from khai.harness.cv.site import workers as readiness
from khai.harness.cv.site.describes import DESCRIBE_DIR, DESCRIBE_PLAN, KeptOffers
from khai.harness.cv.site.files import PUBLISH_PROGRAM, RUN_SCRIPT, _object_key
from khai.harness.cv.site.jobs import LOST_SUBMISSION_SECONDS, UNCONFIRMED_FILE, sweep_jobs
from khai.harness.cv.site.preflight import _uid_gid
from khai.harness.cv.site.replay import RegisteredReplay
from khai.harness.cv.site.sharing import _SHARING_LOCK
from khai.harness.cv.site.site import ExecutionSite
from khai.harness.cv.site.transfers import plan_project as _plan_project
from khai.harness.cv.stores import ContainerPaths, Stores
from khai.harness.cv.vlm_check import (
    EXIT_BUSY,
    EXIT_UNREACHABLE,
    VLM_CHECK_BASE_URL,
    VLM_CHECK_KEY_ENV,
    VLM_CHECK_MODEL,
    VLM_CHECK_RUN,
    VLM_PROBE,
)
from khai.integrations.compute.backends.registered import ComputeTimings, RegisteredCompute
from khai.integrations.compute.controller import ComputeController
from khai.integrations.compute.workers.transfers import WorkerTransfers
from khai.integrations.storage.s3_urls import parse_object_url

PYTORCH = "registry.example/tao-pytorch@sha256:" + "a" * 64
DATA_SERVICES = "registry.example/tao-data-services@sha256:" + "b" * 64
PYTORCH_DIGEST, DATA_DIGEST = "a" * 64, "b" * 64


def describe_documents() -> dict[str, dict]:
    """Minimal ``khai-op describe`` documents of the test's two fake images (``<digest>.json`` of the
    describe store): the pytorch image offers the model operations and a pack, the data image the
    dataset services and none; both state this host's contract versions (``offers.check``)."""
    versions = {"cv_contract": HOST.cv_contract, "khai.core": HOST.core_version}
    return {
        PYTORCH_DIGEST: {
            "container_contract": HOST.container_contract,
            "operations": {"probe": 1, "snapshot": 1, "train": 1, "run_code": 1},
            "capabilities": {
                "models": ["toy"], "stacks": {}, "versions": versions,
                "plugins": {"model": {"khai_api": {"op": 1, "core": 1}}},
            },
        },
        DATA_DIGEST: {
            "container_contract": HOST.container_contract,
            "operations": {"probe": 1, "snapshot": 1, "analyze": 1},
            "capabilities": {
                "models": [],
                "stacks": {"data": {"analyze": ["astra_attribute"]}},
                "methods": {"gap_analysis.astra_attribute": {"operation": "analyze", "built": True}},
                "versions": versions,
                "plugins": {"data": {"khai_api": {"op": 1, "core": 1}}},
            },
        },
    }
SCOPE = AccessScope(user_id="worker-user", workspace_id="worker-space")
TARGET = "gpu-server"
FAST = ComputeTimings(
    poll_seconds=0.01, project_ready_seconds=2, worker_wait_seconds=1, submit_seconds=2, reconnect_seconds=0
)
PAYLOAD = {"contract_version": 1, "operation": "probe", "model": "", "pack": "", "checkpoint": ""}
PAYLOAD |= {"config": {}, "output": ".", "options": {"uri": "s3://data/proxy"}}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class FakeWorker:
    """The worker's plugin as the gear site reaches it: its registration, its mount check, which reads
    each source's check file on this machine unless ``answers`` says what it reads there (another
    machine's folder) or why it cannot mount it (an error code), and its readiness check, which answers
    ``readiness`` (image -> failed check -> reason) and ``free_bytes`` (or raises ``readiness_error``)."""

    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    answers: dict = field(default_factory=dict)
    asked: list = field(default_factory=list)
    delay: float = 0.0  # seconds between being asked and reading the check files
    worker_id: str = TARGET
    readiness: dict = field(default_factory=dict)
    gpus: list | None = None
    machine_id: str | None = None
    free_bytes: int = 500 * 10**9
    readiness_error: Exception | None = None
    readiness_asked: list = field(default_factory=list)
    registered: bool = True
    target: str = TARGET

    @property
    def listener(self):
        return self

    async def wait_for_worker(self, worker_id, timeout_seconds):
        if not self.registered:
            raise ProviderError("worker_connection_unavailable", "The worker is not connected")
        return WorkerRegistration(
            worker_id=worker_id, instance_id=self.instance_id, scope=SCOPE, target_id=self.target
        )

    async def check_readiness(self, spec):
        self.readiness_asked.append(spec)
        if self.readiness_error is not None:
            raise self.readiness_error
        return (
            dict(self.readiness.get(spec.container.image, {})),
            self.free_bytes,
            self.gpus,
            None,
            self.machine_id,
        )

    async def check_mounts(self, spec):
        mounts = spec.container.mounts
        self.asked.append(mounts)
        await asyncio.sleep(self.delay)
        tokens, errors = {}, {}
        for mount in mounts:
            answer = self.answers.get(mount.source)
            if answer is None:
                tokens[mount.source] = (Path(mount.source) / MOUNT_CHECK_FILE).read_text()
            elif answer.startswith("mount_"):
                errors[mount.source] = answer
            else:
                tokens[mount.source] = answer
        return tokens, errors


@dataclass
class FakeJob:
    spec: object
    state: ComputeState = ComputeState.RUNNING
    exit_code: int | None = None
    error: ErrorInfo | None = None
    artifacts: list = field(default_factory=list)  # the objects its transfers uploaded, as its result says


@dataclass
class FakeProject:
    spec: object
    state: ProjectState = ProjectState.READY
    error: ErrorInfo | None = None
    stop_reason: str | None = None


def failed(code, exit_code=1):
    """A Job's end as the worker reports a failure: its state, exit code and error."""
    return ComputeState.FAILED, exit_code, ErrorInfo(code=code, message=code, category=ErrorCategory.PROVIDER)


@dataclass
class FakeController:
    """A ComputeController whose worker runs each Job at once: its transfers between ``bucket`` (object
    URL -> content) and its ``data_dir`` (at each URL's key), its container on the mounted Job folder or
    in the data directory, ending as ``outcome`` says (``succeed`` writes the Job's outputs, ``op_error``
    a failed op's ``result.json``)."""

    bucket: dict = field(default_factory=dict)
    data_dir: Path | None = None
    extra_outputs: int = 0  # more output objects a Job writes
    usage: dict = field(default_factory=lambda: {"gpu_seconds": 12.5, "wall_seconds": 12.5})  # its result's
    scope: object = SCOPE
    plugins: dict = field(default_factory=lambda: {TARGET: FakeWorker()})
    outcome: str = "succeed"
    capacity: int | None = None  # the worker's open Projects at most
    busy: int = 0  # submits refused as not dispatched before one is accepted
    uncertain: bool = False
    hold: bool = False  # container Jobs stay running
    reject: int = 0  # submits rejected after their submission key was recorded (lookup finds none)
    used_keys: dict = field(default_factory=dict)  # submission key -> Job key: one per key, as the journal
    projects: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)
    mounted_requests: list = field(default_factory=list)
    vlm_exit: int = 0  # how the VLM check's probe ends (``vlm_check``: 0 answered, else its exit code)
    vlm_checks: list = field(default_factory=list)  # the containers of the VLM check's Jobs
    undescribable: set = field(default_factory=set)  # image digests whose describe Job fails
    data_dirs: dict = field(default_factory=dict)  # target -> its worker's data directory (else data_dir)
    predictions: list = field(default_factory=lambda: [0])  # a run_code Job's predictions.json
    # run_code publications mutate before their bytes (and digests) are written
    run_code_mutate_workspace: object = None
    run_code_mutate_report: object = None

    async def prepare_project(self, spec):
        self.calls.append(("prepare_project", spec.key.project_id))
        handle = project_handle(spec)
        open_projects = sum(not project.state.terminal for project in self.projects.values())
        if handle not in self.projects and self.capacity is not None and open_projects >= self.capacity:
            raise ConflictError("worker_project_capacity", "Close a Project before preparing another")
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
        if project.state is not ProjectState.READY:
            raise ConflictError("project_not_ready", "Project container is not running")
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
    open_project = ComputeController.open_project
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

    async def result(self, handle):
        return SimpleNamespace(artifacts=tuple(self.jobs[handle].artifacts))

    async def logs(self, handle, *, tail, max_bytes):
        return SimpleNamespace(text="loading model\nTraceback: boom\napi_key=sk-secretsecret12345\n")

    def _jobs_of(self, handle):
        return [job for job in self.jobs.values() if project_key(job.spec.key) == handle.key]

    def _run(self, job):
        """Run the Job's phases in order, as the worker does, the first failure ending it: its pre
        transfers, its container, its post transfers."""
        spec = job.spec
        data_dir = self.data_dirs.get(spec.key.target_id, self.data_dir)
        ended = (
            self._transfer(spec.pre_transfers, job.artifacts, data_dir)
            or self._container(spec.container, data_dir)
            or self._transfer(spec.post_transfers, job.artifacts, data_dir)
        )
        job.state, job.exit_code, job.error = ended or (ComputeState.SUCCEEDED, 0, None)

    def _transfer(self, transfers, uploaded, data_dir=None):
        """Move each object between ``bucket`` and ``data_dir``, at its URL's key, each upload added to
        ``uploaded``; the failure that ends the Job, or None."""
        data_dir = data_dir or self.data_dir
        for transfer in transfers:
            local = data_dir / parse_object_url(transfer.url).key
            if transfer.direction is TransferDirection.DOWNLOAD:
                content = self.bucket.get(transfer.url)
                if content is None or transfer.sha256 not in (None, sha256(content)):
                    return failed("transfer_failed")
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(content)
                continue
            if transfer.is_prefix and local.is_dir():
                files = {transfer.url + path.relative_to(local).as_posix(): path for path in local.rglob("*")}
            elif local.is_file():
                files = {transfer.url: local}
            else:
                return failed("worker_path_unavailable")
            for url, path in files.items():
                if path.is_file():
                    self.bucket[url] = content = path.read_bytes()
                    uploaded.append(SimpleNamespace(uri=url, sha256=sha256(content), size_bytes=len(content)))
        return None

    def _container(self, container, data_dir=None):
        """Read the Job's request where the container sees its folder, check its inputs are there and
        end as ``outcome`` says; the failure that ends the Job, or None."""
        if container is None:
            return None
        if container.argv[:2] == ("python3", "-c"):  # the VLM check's probe
            self.vlm_checks.append(container)
            if self.vlm_exit:
                error = ErrorInfo(
                    code="container_exit",
                    message=f"exited {self.vlm_exit}",
                    category=ErrorCategory.PROVIDER,
                )
                return ComputeState.FAILED, self.vlm_exit, error
            return None
        if "khai-describe" in container.argv:
            return self._describe(container, data_dir)
        host = self._host(container, data_dir)
        published = container.argv[:3] == ("bash", "-c", RUN_SCRIPT)  # over S3: stage, khai-op, publish
        command = container.argv[8:] if published else container.argv
        argv = dict(zip(command[2::2], command[3::2]))
        request = json.loads(host(argv["--job"]).read_text())
        self.mounted_requests.append(request)
        if published:  # the real program, with the host paths of what the container sees
            folder, inputs = host(container.argv[5]), host(container.argv[6])
            stage = folder / "stage.json"
            if stage.is_file():
                parts = json.loads(stage.read_text())
                stage.write_text(
                    json.dumps(
                        {
                            sha: [str(host(part)) for part in names]
                            for sha, names in parts.items()
                        }
                    )
                )
            subprocess.run(
                [
                    "python3", "-c", PUBLISH_PROGRAM, "stage",
                    str(folder), str(inputs), container.argv[7],
                ],
                check=True,
            )
        if any(not (host(argv["--inputs"]) / ref["sha256"]).is_file() for ref in request.get("inputs", [])):
            return failed("input_missing")
        if self.outcome in ("fail", "cancelled"):
            code = 20 if self.outcome == "fail" else 10
            return ComputeState.FAILED, code, ErrorInfo(
                code="container_exit", message=f"exited {code}", category=ErrorCategory.PROVIDER
            )
        outputs = host(argv["--outputs"])
        outputs.mkdir(parents=True, exist_ok=True)
        if self.outcome == "op_error":
            error = {"code": "dataset", "message": "no images", "category": "validation", "retryable": False}
            (outputs / "result.json").write_text(json.dumps({"status": "failed", "error": error}))
            return failed("container_exit", 2)
        asked = ((request.get("payload") or {}).get("options") or {}).get("request") or {}
        bundle_sha = (asked.get("bundle") or {}).get("sha256")
        if (
            request["operation"] == "run_code"
            and isinstance(bundle_sha, str)
            and (host(argv["--inputs"]) / bundle_sha).is_file()
        ):
            return self._publish_run_code(request, host, argv, outputs, published, container)
        report = json.dumps({"reachable": True}).encode()
        result = {"contract_version": 1, "operation": request["operation"], "model": "", "task_profile": ""}
        result = json.dumps(
            {**result, "status": "succeeded", "report": "report.json", "usage": self.usage}
        ).encode()
        files = {"report.json": report, "result.json": result}
        files |= {f"objects/{n:04d}": f"object {n}".encode() for n in range(self.extra_outputs)}
        entries = [
            {"path": n, "sha256": sha256(d), "schema": "json", "size": len(d)} for n, d in files.items()
        ]
        files["manifest.json"] = json.dumps({"files": entries}).encode()
        for name, data in files.items():
            (outputs / name).parent.mkdir(parents=True, exist_ok=True)
            (outputs / name).write_bytes(data)
        if published:  # the real program publishes what khai-op wrote
            folder, inputs = host(container.argv[5]), host(container.argv[6])
            subprocess.run(
                [
                    "python3", "-c", PUBLISH_PROGRAM, "publish",
                    str(folder), str(inputs), container.argv[7],
                ],
                check=True,
            )
        return None

    def _publish_run_code(self, request, host, argv, outputs, published, container):
        """A ``run_code`` Job's publication, as ``khai.op.code`` writes it: the predictions the
        request's shape names, the ``khai.code-files.v1`` workspace manifest and the report whose
        refs point at both, all in ``manifest.json``."""
        asked = request["payload"]["options"]["request"]
        inputs = host(argv["--inputs"])
        parsed = CodeBundle.parse(
            json.loads((inputs / asked["bundle"]["sha256"]).read_text()), "bundle"
        )
        variants = asked.get("variants")
        image = container.image.rsplit("@", 1)[1]
        execution = {
            "source_sha256": source_digest(parsed.files),
            "execution_key": execution_key(
                execution_identity(
                    parsed, dict(asked.get("input") or {}), image,
                    asked.get("resources"), variants,
                )
            ),
            "image": image,
        }
        name = "variant-0/predictions.json" if variants else "predictions.json"
        predictions = json.dumps(self.predictions).encode()
        prediction_ref = {
            "uri": f"file:///outputs/{name}", "sha256": sha256(predictions),
            "schema": "dataset-file",
        }
        workspace = {
            "schema": "khai.code-files.v1",
            "bundle": asked["bundle"]["sha256"],
            "purpose": str(parsed.purpose),
            "summary": {"count": len(self.predictions)},
            "files": {name: prediction_ref},
            "execution": dict(execution),
        }
        if self.run_code_mutate_workspace is not None:
            self.run_code_mutate_workspace(workspace)
        workspace_bytes = json.dumps(workspace).encode()
        report = {
            "schema_version": 1,
            "bundle": asked["bundle"]["sha256"],
            "purpose": str(parsed.purpose),
            "summary": workspace["summary"],
            "files": {name: prediction_ref},
            "workspace": {
                "uri": "file:///outputs/objects/workspace.json",
                "sha256": sha256(workspace_bytes), "schema": "khai.code-files.v1",
            },
            "execution": execution,
        }
        if self.run_code_mutate_report is not None:
            self.run_code_mutate_report(report)
        report_bytes = json.dumps(report).encode()
        result = json.dumps({
            "contract_version": 1, "operation": request["operation"], "model": "",
            "task_profile": "", "status": "succeeded", "report": "report.json",
            "usage": self.usage,
        }).encode()
        files = {
            name: predictions, "objects/workspace.json": workspace_bytes,
            "report.json": report_bytes, "result.json": result,
        }
        schemas = {
            name: "dataset-file", "objects/workspace.json": "khai.code-files.v1",
            "report.json": "json", "result.json": "json",
        }
        entries = [
            {"path": n, "sha256": sha256(d), "schema": schemas[n], "size": len(d)}
            for n, d in files.items()
        ]
        files["manifest.json"] = json.dumps({"files": entries}).encode()
        for n, data in files.items():
            (outputs / n).parent.mkdir(parents=True, exist_ok=True)
            (outputs / n).write_bytes(data)
        if published:  # the real program publishes what khai-op wrote
            folder, inputs = host(container.argv[5]), host(container.argv[6])
            subprocess.run(
                ["python3", "-c", PUBLISH_PROGRAM, "publish",
                 str(folder), str(inputs), container.argv[7]], check=True)
        return None

    def _describe(self, container, data_dir=None):
        """The describe Job: ``khai-op describe --output`` writes the image's document where the Job
        folder's outputs are (the fake writes ``describe_documents()``' entry for the image's digest)."""
        host = self._host(container, data_dir)
        out_dir = host(PurePosixPath(container.argv[4]))
        target = host(PurePosixPath(container.argv[5]))
        out_dir.mkdir(parents=True, exist_ok=True)
        digest = container.image.rsplit("@sha256:", 1)[1]
        if digest in self.undescribable:
            return failed("container_exit", 2)
        target.write_text(json.dumps(describe_documents()[digest]))
        return None

    def _host(self, container, data_dir=None):
        """The host path of a container path: in ``data_dir`` where the container mounts it
        (``data_dir_mount``), else through the read-write mount it is under (the Job folders, the
        describe Jobs' folders)."""
        data_dir = data_dir or self.data_dir
        if container.data_dir_mount is not None:
            return lambda path: data_dir / PurePosixPath(path).relative_to(container.data_dir_mount)

        def host(path):
            path = PurePosixPath(path)
            writable = (mount for mount in container.mounts if not mount.read_only)
            mount = next(mount for mount in writable if path.is_relative_to(mount.target))
            return Path(mount.source) / path.relative_to(mount.target)

        return host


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


def astra_method(params):
    """A Job's ``gap_analysis`` method: ``astra_attribute`` with ``params`` (its endpoint)."""
    return {"name": "astra_attribute", "params": params}


JOB = job_id(request())
HERE = "a" * 64  # the gateway's machine (``machine_identity``)
IMAGES = GearExecution(
    {"pytorch": PYTORCH, "data_services": DATA_SERVICES}, "pytorch", {"probe": "data_services"}
)


def result_of(site, job):
    return json.loads((site.outputs(job) / "result.json").read_text())


class ComputeBackendTestCase(unittest.TestCase):
    TRANSFERS = "s3://bucket/khai/"

    def setUp(self):
        super().setUp()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.directory = Path(holder.name)
        self.bucket = {}  # the S3 bucket: object URL -> content
        self.uploaded = []  # every object URL the gateway uploaded, in order
        self.controller = FakeController(bucket=self.bucket, data_dir=self.directory / "worker")
        self.loop = LoopThread()
        self.addCleanup(self.loop.stop)
        self.compute = self.make_compute()
        self.execution = replace(IMAGES, root=self.directory / "compute")
        store = DescribeStore(self.execution.root)
        for digest, document in describe_documents().items():
            store.save(digest, document)
        self.site = self.make_site(self.compute)

    async def uploads(self, files):
        """The gateway's uploads into the bucket."""
        for url, path in files.items():
            self.bucket[url] = path.read_bytes()
            self.uploaded.append(url)

    async def downloads(self, files):
        """The gateway's downloads from the bucket."""
        for url, path in files.items():
            if url not in self.bucket:
                raise NotFoundError("storage_object_not_found", "The object does not exist")
            path.write_bytes(self.bucket[url])

    def make_compute(self, uploads=None, downloads=None):
        async def connect():
            return self.controller

        compute = RegisteredCompute(connect, FAST, uploads, downloads)
        compute.start(self.loop.loop)
        return compute

    def make_site(self, compute, execution=None):
        execution = execution or self.execution
        return ExecutionSite(CvContext(None), self.directory, compute, execution, self.make_paths())

    def transfers_site(self, uploads=None):
        """A site with the S3 location ``TRANSFERS``, its objects moved by ``uploads`` (default: into the
        bucket) and the gateway's downloads."""
        execution = replace(self.execution, transfers_url=self.TRANSFERS)
        return self.make_site(self.make_compute(uploads or self.uploads, self.downloads), execution)

    def worker(self):
        return self.controller.plugins[TARGET]

    def folders(self):
        compute = self.directory / "compute"
        return [compute / "jobs", compute / DESCRIBE_DIR, self.data, self.models]

    def unshare(self):
        """The worker sees none of the site's folders: it runs on another machine."""
        self.worker().answers = {str(folder): "mount_source_not_allowed" for folder in self.folders()}

    def make_paths(self):
        self.data, self.models = self.directory / "datasets", self.directory / "models"
        self.data.mkdir(exist_ok=True)
        self.models.mkdir(exist_ok=True)
        return ContainerPaths.of(
            Stores(self.data, self.models), load_cv_defaults()["packs"]["container"]["roots"]
        )

    def describe_jobs(self):
        """The describe Jobs the controller ran (``khai-op describe --output`` in an image's container)."""
        return [job for job in self.controller.jobs.values() if "khai-describe" in job.spec.container.argv]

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
        # a packless snapshot runs in the CPU image the describe documents offer it on
        self.assertEqual(project.spec.key.project_id, "r1.data_services.1")
        self.assertEqual(container.argv, ("khai-op", "idle"))
        self.assertIsNone(container.data_dir_mount)
        self.assertEqual(container.docker_options, {"init": True})
        self.assertEqual(
            [(m.source, m.target, m.read_only) for m in container.mounts],
            [
                (str(folder.parent), "/khai/jobs", False),
                (str(folder.parent.parent / DESCRIBE_DIR), "/khai/describe-jobs", False),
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

    def test_a_submit_reports_where_the_placement_decision_put_the_job(self):
        # ``{"worker", "image"}`` from the decision itself — the registered worker (the site names
        # none: the one that registered) and the pinned image — not read back from a record.
        self.site.stage(request(), {})
        self.assertEqual(
            self.site.submit(request()), {"worker": TARGET, "image": DATA_SERVICES}
        )

    def test_a_submit_fetches_the_describe_documents_the_store_lacks_once(self):
        # a site the worker check never opened fills the describe store through describe Jobs, so
        # ``image_for`` sees every image's offers; a second submit fetches nothing again.
        execution = replace(self.execution, root=self.directory / "unchecked")
        site = self.make_site(self.compute, execution)

        site.submit(request())
        store = DescribeStore(execution.root)
        for digest, document in describe_documents().items():
            self.assertEqual(store.load(digest), document)
        self.assertEqual(len(self.describe_jobs()), 2)
        self.assertEqual(site.status(request()).state, JobState.SUCCEEDED)

        site.submit(request("snapshot", key="l" * 64))
        self.assertEqual(len(self.describe_jobs()), 2)

    def test_the_describe_jobs_keep_their_folders_beside_the_job_folders(self):
        # ``jobs/`` holds one folder per run Job and nothing else: what lists it counts Jobs
        execution = replace(self.execution, root=self.directory / "unchecked")
        site = self.make_site(self.compute, execution)
        site.submit(request())
        site.submit(request("snapshot", key="l" * 64))

        def folders(parent):
            return sorted(path.name for path in parent.iterdir() if path.is_dir())

        self.assertEqual(site.jobs, execution.root / "jobs")
        self.assertEqual(folders(site.jobs), sorted([JOB, job_id(request("snapshot", key="l" * 64))]))
        self.assertEqual(site.describes, execution.root / DESCRIBE_DIR)
        self.assertEqual(site.describes.parent, site.jobs.parent)
        described = [f"describe-data_services-{'b' * 12}", f"describe-pytorch-{'a' * 12}"]
        self.assertEqual(folders(site.describes), described)
        for name in described:
            self.assertTrue((site.describes / name / "outputs" / "describe.json").is_file())
        # the containers see both folders read-write, each at its own root
        container = next(iter(self.controller.projects.values())).spec.container
        writable = {mount.source: mount.target for mount in container.mounts if not mount.read_only}
        self.assertEqual(
            writable, {str(site.jobs): "/khai/jobs", str(site.describes): "/khai/describe-jobs"}
        )

    def test_a_status_or_a_cancel_of_a_site_without_the_documents_fetches_them_first(self):
        # a new process over a describe store that was emptied: the Job is found again, in its image
        self.site.submit(request())
        for ask in (ExecutionSite.status, ExecutionSite.cancel):
            with self.subTest(ask=ask.__name__):
                shutil.rmtree(self.execution.root / "state" / "describe")
                ask(self.make_site(self.compute), request())
                self.assertEqual(Offers.configured(self.execution).undescribed, ())

    def test_a_job_whose_method_calls_the_gateways_llm_gets_its_key_as_a_credential(self):
        site = replace(self.site, credentials={"KHAI_LLM_API_KEY": "https://llm.example/v1"})
        astra = {"model": "vlm", "base_url": "https://llm.example/v1/", "api_key_env": "KHAI_LLM_API_KEY"}
        other = {**astra, "api_key_env": "NVIDIA_API_KEY"}
        jobs = {
            "with": request("analyze", key="a" * 64, methods={"gap_analysis": astra_method(astra)}),
            "other": request("analyze", key="b" * 64, methods={"gap_analysis": astra_method(other)}),
            "none": request("analyze", key="c" * 64),
        }
        for job in jobs.values():
            site.submit(job)
            self.assertEqual(site.status(job).state, JobState.SUCCEEDED)
        submitted = self.controller.jobs.values()
        declared = {job.spec.submission_key: job.spec.container.credentials for job in submitted}
        self.assertEqual(
            {name: declared[job_id(job)] for name, job in jobs.items()},
            {"with": ("KHAI_LLM_API_KEY",), "other": (), "none": ()},
        )
        # Only the Job's operation gets it: the image's container declares none.
        projects = self.controller.projects.values()
        self.assertTrue(all(not project.spec.container.credentials for project in projects))

    def test_saved_astra_jobs_must_match_the_current_deft_profile_before_dispatch(self):
        profile = {"model": "plan", "base_url": "https://plan.example/v1", "api_key_env": "KHAI_DEFT_API_KEY"}
        site = replace(self.site, context=replace(self.site.context, vlm_endpoint=profile))
        for changed in ({"model": "chat"}, {"api_key_env": "KHAI_LLM_API_KEY"}, {"base_url": "https://other.example"}):
            params = {**profile, **changed}
            job = request("analyze", key="b" * 64, methods={"gap_analysis": astra_method(params)})
            with self.assertRaises(ValidationError) as refused:
                site.submit(job)
            self.assertEqual(refused.exception.code, "deft_profile_changed")
        self.assertFalse(self.controller.jobs)

    def test_each_gateway_endpoint_key_goes_only_to_the_jobs_that_ask_that_endpoint(self):
        """With the gap analysis' own VLM endpoint, a Job gets the key of the endpoint its method asks;
        a VLM endpoint whose key is empty is not among the credentials, and its Jobs get none."""
        vlm = {"model": "qwen3-vl", "base_url": "http://vlm.local:8000/v1", "api_key_env": "KHAI_VLM_API_KEY"}
        llm = {"model": "gpt", "base_url": "https://llm.example/v1", "api_key_env": "KHAI_LLM_API_KEY"}
        both = {"KHAI_LLM_API_KEY": "https://llm.example/v1", "KHAI_VLM_API_KEY": "http://vlm.local:8000/v1"}
        cases = [
            (both, vlm, "d", ("KHAI_VLM_API_KEY",)),
            (both, llm, "e", ("KHAI_LLM_API_KEY",)),
            ({"KHAI_LLM_API_KEY": "https://llm.example/v1"}, vlm, "f", ()),  # the VLM's key is empty
        ]
        for credentials, params, key, expected in cases:
            site = replace(self.site, credentials=credentials)
            job = request("analyze", key=key * 64, methods={"gap_analysis": astra_method(params)})
            site.submit(job)
            submitted = {found.spec.submission_key: found.spec for found in self.controller.jobs.values()}
            self.assertEqual(submitted[job_id(job)].container.credentials, expected)
        # The LLM's key never goes to the VLM endpoint, nor the VLM's to the LLM's.
        swapped = replace(self.site, credentials=both)
        swaps = ({**vlm, "api_key_env": "KHAI_LLM_API_KEY"}, {**llm, "api_key_env": "KHAI_VLM_API_KEY"})
        for params in swaps:
            mixed = request("analyze", key="9" * 64, methods={"gap_analysis": astra_method(params)})
            with self.assertRaises(ValidationError) as raised:
                swapped.submit(mixed)
            self.assertEqual(raised.exception.code, "credential_endpoint_mismatch")

    def test_a_job_that_would_send_the_gateways_key_elsewhere_is_refused_before_it_is_submitted(self):
        site = replace(self.site, credentials={"KHAI_LLM_API_KEY": "https://llm.example/v1"})
        astra = {"model": "vlm", "base_url": "https://other.example/v1", "api_key_env": "KHAI_LLM_API_KEY"}
        with self.assertRaises(ValidationError) as raised:
            site.submit(request("analyze", methods={"gap_analysis": astra_method(astra)}))
        self.assertEqual(raised.exception.code, "credential_endpoint_mismatch")
        self.assertEqual(self.submitted(), [])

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
        site = self.make_site(compute_after_restart)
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


SINGLE_STEP_TASK = {
    "schema_version": 1,
    "workflow": {"step": "export", "options": {}},
    "task": "embedding.retrieval.v1",
    "model": {"id": "siglip2-pas"},
    "data": {"proxy": "data/proxy"},
    "kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.5}]},
}


class PlanningDescribeTests(ComputeBackendTestCase):
    """Planning on a fresh install: the task and plan actions read the offers before any worker check
    ran, so the site fetches the describe documents its store lacks outside any plan."""

    def setUp(self):
        super().setUp()
        self.fresh = replace(self.execution, root=self.directory / "fresh")  # an empty describe store
        self.site = self.make_site(self.compute, self.fresh)

    def open_describe_projects(self):
        return self.compute.call(lambda controller: controller._open_plan_projects(DESCRIBE_PLAN))

    def write_config(self, domain):
        """A khai-cv config in a folder of its own with the test's two images and its stores; its path."""
        root = self.directory / domain
        for folder in ("data", "models"):
            (root / folder).mkdir(parents=True)
        stores = {name: {"backend": "local", "root": name} for name in ("data", "models")}
        (root / "site.json").write_text(json.dumps({"bindings": [], "stores": stores}))
        (root / "scenario.json").write_text(json.dumps({}))
        execution = {"images": dict(IMAGES.images), "default_image": IMAGES.default_image}
        config = {
            "db": "state/loop.sqlite",
            "workspace": "state/work",
            "site": "site.json",
            "domain": domain,
            "data_gear": {"root": "gears", "execution": execution},
            "execution": {"backend": "scripted", "scenario": "scenario.json", "state": "state/jobs"},
        }
        (root / "khai-cv.json").write_text(json.dumps(config))
        return root / "khai-cv.json"

    def test_the_documents_are_fetched_in_containers_of_their_own_closed_after(self):
        self.assertEqual(self.site.fetch_describes_for_planning(), [])
        self.assertEqual(Offers.configured(self.fresh).undescribed, ())
        self.assertEqual(len(self.describe_jobs()), 2)
        plans = {job.spec.key.execution.plan_id for job in self.describe_jobs()}
        self.assertEqual(plans, {DESCRIBE_PLAN})
        self.assertEqual(self.open_describe_projects(), [])
        self.assertEqual(len(self.submitted("close_project")), 2)
        # a store that describes every image: no Job, no container, nothing to close
        calls = list(self.controller.calls)
        self.assertEqual(self.site.fetch_describes_for_planning(), [])
        self.assertEqual(self.controller.calls, calls)

    def test_an_image_whose_describe_job_fails_stays_undescribed_and_its_container_closes(self):
        self.controller.undescribable = {PYTORCH_DIGEST}
        self.assertEqual(self.site.fetch_describes_for_planning(), ["pytorch"])
        self.assertEqual(Offers.configured(self.fresh).undescribed, ("pytorch",))
        self.assertEqual(self.open_describe_projects(), [])

    def test_an_image_left_undescribed_is_asked_again_by_the_next_plan_project_that_needs_it(self):
        # the controller keeps one Job per submission key, whatever its Project: each plan Project
        # runs a describe Job of its own, so one that failed elsewhere does not stand for it
        self.controller.undescribable = {PYTORCH_DIGEST}
        self.assertEqual(self.site.fetch_describes_for_planning(), ["pytorch"])
        self.controller.undescribable = set()
        self.site.submit(request())
        self.assertEqual(Offers.configured(self.fresh).undescribed, ())
        self.assertEqual(self.state(), JobState.SUCCEEDED)
        keys = [job.spec.submission_key for job in self.describe_jobs()]
        self.assertEqual(len(keys), len(set(keys)))
        folders = sorted(path.name for path in self.site.describes.iterdir() if path.is_dir())
        self.assertEqual(folders, [f"describe-data_services-{'b' * 12}", f"describe-pytorch-{'a' * 12}"])

    def test_a_worker_that_cannot_be_reached_is_the_error_and_nothing_is_fetched(self):
        self.worker().registered = False
        with self.assertRaises(ProviderError) as raised:
            self.site.fetch_describes_for_planning()
        self.assertEqual(raised.exception.code, "worker_connection_unavailable")
        self.assertEqual(self.describe_jobs(), [])

    def test_task_draft_on_a_fresh_install_fetches_the_documents_then_reads_the_offers(self):
        path = self.write_config("production")
        with self.assertRaises(KhaiError) as raised:
            run_action(
                path, "owner", "task-draft",
                {"task": SINGLE_STEP_TASK, "provided": []}, compute=self.compute,
            )
        # the fetched documents declare no gear: this site's catalog knows no ``export`` step type
        self.assertEqual(raised.exception.code, "invalid_task")
        (issue,) = raised.exception.detail["issues"]
        self.assertIn("Unknown step type 'export'", issue)
        execution = SessionConfig.load(path).gear_execution
        self.assertEqual(Offers.configured(execution).undescribed, ())
        self.assertEqual(len(self.describe_jobs()), 2)
        self.assertEqual(self.open_describe_projects(), [])

    def test_task_draft_without_a_compute_names_the_images_and_how_to_fetch_their_documents(self):
        path = self.write_config("scripted")
        with self.assertRaises(KhaiError) as raised:
            run_action(path, "owner", "task-draft", {"task": SINGLE_STEP_TASK, "provided": []})
        self.assertEqual(raised.exception.code, "undescribed_image")
        for text in ("pytorch", "data_services", "khai-op describe --output"):
            self.assertIn(text, raised.exception.message)
        self.assertEqual(self.describe_jobs(), [])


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


class LostJobTests(ComputeBackendTestCase):
    def test_a_job_its_restarted_worker_lost_fails_with_a_retryable_code_not_running_forever(self):
        """A restarted worker that cannot say how a Job's execution ended reports it UNKNOWN with
        ``job_execution_uncertain``: the Job is lost, its status failed with that code (a step runs it
        again); any other UNKNOWN stays running."""
        self.controller.hold = True
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        job.state = ComputeState.UNKNOWN
        self.assertEqual(self.state(), JobState.RUNNING)
        job.error = ErrorInfo(
            code="job_execution_uncertain",
            message="Job execution requires reconciliation",
            category=ErrorCategory.PROVIDER,
        )
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, "job_execution_uncertain"))

    def test_a_job_sent_as_its_worker_went_away_runs_until_it_stays_unconfirmed_then_is_lost(self):
        """The worker restarted while a Job was sent and holds no record of it: the submit is not the
        step's failure, the Job is never sent again, and once its worker leaves it unconfirmed for
        ``LOST_SUBMISSION_SECONDS`` it is lost (the step runs again as a new attempt)."""
        unknown = ConflictError("job_submission_unknown", "Reconcile the previous submission attempt")
        with mock.patch.object(FakeController, "submit_when_dispatched", side_effect=unknown):
            self.site.submit(request())
        self.controller.uncertain = True
        self.assertEqual(self.state(), JobState.RUNNING)
        since = self.directory / f"compute/jobs/{JOB}/{UNCONFIRMED_FILE}"
        first_seen = since.stat().st_mtime - LOST_SUBMISSION_SECONDS
        os.utime(since, (first_seen, first_seen))
        self.site.submit(request())
        self.assertEqual(self.submitted(), [])
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, "job_execution_uncertain"))
        self.assertEqual(since.stat().st_mtime, first_seen)  # asking again does not restart the wait

    def test_a_dead_container_is_lost_but_one_killed_in_a_live_container_is_killed(self):
        """The worker reports a Job whose container exited (a reboot, a killed container) failed, with
        its Project stopped ``container_failed``: lost. Killed inside a live container (exit code 137:
        the host's OOM killer took the work itself) it is ``job_killed``, not its work's failure; any
        other exit code is the Job's own failure."""
        self.controller.hold = True
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        job.state, job.exit_code, job.error = failed("operation_failed", 1)
        self.assertEqual(self.site.status(request()).error_code, None)
        job.state, job.exit_code, job.error = failed("operation_failed", 137)
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, "job_killed"))
        self.assertIn("most likely out of memory", status.error)
        (project,) = self.controller.projects.values()
        project.state, project.stop_reason = ProjectState.FAILED, "container_failed"
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, "job_execution_uncertain"))

    def test_a_job_its_worker_stopped_on_an_accounting_failure_is_not_killed_and_resumes_by_itself(self):
        """The worker stopped every Project when its accounting database failed (their stop reason
        ``accounting_unavailable``; the Job's exit code 137 comes from that stop, not from the host):
        the Job fails with ``worker_accounting_unavailable``, cancelled or failed, so its plan resumes
        by itself."""
        self.controller.hold = True
        self.site.submit(request())
        (job,) = self.controller.jobs.values()
        (project,) = self.controller.projects.values()
        STOPPED = "worker_accounting_unavailable"
        project.state, project.stop_reason = ProjectState.CANCELLED, "accounting_unavailable"
        job.state, job.exit_code = ComputeState.CANCELLED, 137
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, STOPPED))
        self.assertIn("accounting database was unavailable", status.error)
        job.state, job.exit_code, job.error = failed("operation_failed", 137)
        status = self.site.status(request())
        self.assertEqual((status.state, status.error_code), (JobState.FAILED, STOPPED))
        project.stop_reason = "cancel"  # a Job cancelled for any other reason stays cancelled
        job.state, job.exit_code, job.error = ComputeState.CANCELLED, 137, None
        self.assertEqual(self.site.status(request()).state, JobState.CANCELLED)


class ProjectLifecycleTests(ComputeBackendTestCase):
    def test_each_image_gets_its_own_project_prepared_on_its_first_job(self):
        # the dataset services run on the CPU image, train on the model image
        for number, operation in enumerate(("probe", "train", "snapshot")):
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


class OpenTests(ComputeBackendTestCase):
    """The containers a session opens, once it is known how the worker gets the site's files."""

    def test_a_session_opens_a_container_of_every_image_at_once_once_its_folders_are_shared(self):
        self.assertFalse(self.folders()[0].exists())  # the gateway's Job folders exist before their check
        self.site.open("plan-a", "r1")
        projects = sorted(project.spec.key.project_id for project in self.controller.projects.values())
        self.assertEqual(projects, ["r1.data_services.1", "r1.pytorch.1"])
        (asked,) = self.worker().asked
        self.assertEqual([mount.source for mount in asked], [str(folder) for folder in self.folders()])
        for folder in self.folders():
            token = folder / MOUNT_CHECK_FILE
            self.assertEqual((len(token.read_text()), token.stat().st_mode & 0o777), (64, 0o644))
        self.site.submit(request())
        self.assertEqual(len(self.controller.projects), 2)  # the Job ran in an open container

    def test_a_plan_that_names_its_gpus_gets_containers_and_jobs_with_only_those_gpus(self):
        """``gpu_devices`` (host indexes) become the containers' Docker device IDs, which the container
        numbers 0..n-1 (``CUDA_VISIBLE_DEVICES``); the readiness check asks for the same GPUs."""
        site = replace(self.site, gpu_devices=(4, 5), gpus=2)
        site.preflight("plan-a", "r1")
        for spec in self.worker().readiness_asked:
            self.assertEqual(spec.container.resources.gpu_devices, ("4", "5"))
        site.open("plan-a", "r1")
        site.submit(request())
        containers = [project.spec.container for project in self.controller.projects.values()]
        containers += [job.spec.container for job in self.controller.jobs.values()]
        self.assertEqual(len(containers), 3)
        for container in containers:
            self.assertEqual(container.resources.gpu_devices, ("4", "5"))
            self.assertEqual(container.environment["CUDA_VISIBLE_DEVICES"], "0,1")

    def test_a_plan_that_names_no_gpus_gets_every_gpu_as_before(self):
        self.site.open("plan-a", "r1")
        self.site.submit(request())
        containers = [project.spec.container for project in self.controller.projects.values()]
        containers += [job.spec.container for job in self.controller.jobs.values()]
        for container in containers:
            self.assertEqual(container.resources.gpu_devices, ("all",))
            self.assertNotIn("CUDA_VISIBLE_DEVICES", container.environment)

    def test_the_preflight_check_and_the_opening_log_their_durations(self):
        with self.assertLogs("khai.harness", level="INFO") as logged:
            self.site.preflight("plan-a", "r1")
            self.site.open("plan-a", "r1")
        events = {record.getMessage(): record.khai_event_fields for record in logged.records}
        for event in ("gear.preflight", "gear.containers_opened"):
            self.assertIsInstance(events[event]["duration_ms"], int)
            self.assertGreaterEqual(events[event]["duration_ms"], 0)

    def test_opening_logs_the_pinned_reference_and_digest_of_each_image(self):
        with self.assertLogs("khai.harness.cv.site.site", "INFO") as logs:
            self.site.open("plan-a", "r1")
        (opened,) = [record for record in logs.records if record.getMessage() == "gear.containers_opened"]
        fields = opened.khai_event_fields
        self.assertEqual(fields["images"], {"data_services": DATA_SERVICES, "pytorch": PYTORCH})
        self.assertEqual(
            fields["digests"], {"data_services": "sha256:" + "b" * 64, "pytorch": "sha256:" + "a" * 64}
        )

    def test_opening_again_keeps_the_containers_and_the_decided_mode_until_the_worker_restarts(self):
        self.site.open("plan-a", "r1")
        self.site.open("plan-a", "r1")
        self.assertEqual((len(self.controller.projects), len(self.worker().asked)), (2, 1))
        self.worker().instance_id = "restarted"
        self.site.open("plan-a", "r1")
        self.assertEqual(len(self.worker().asked), 2)

    def test_a_job_of_a_decided_worker_waits_for_no_check_running_for_another(self):
        self.site.open("plan-a", "r1")
        submitted = threading.Event()

        def submit():
            self.site.submit(request())
            submitted.set()

        with _SHARING_LOCK:  # another worker's check runs
            threading.Thread(target=submit, daemon=True).start()
            self.assertTrue(submitted.wait(5))

    def test_two_sessions_opening_at_once_check_one_after_the_other(self):
        """Each check writes new tokens: two at once would overwrite each other's and both fail."""
        self.worker().delay = 0.05
        outcomes = []

        def open_plan(plan_id):
            try:
                self.site.open(plan_id, "r1")
                outcomes.append("opened")
            except ProviderError as error:
                outcomes.append(error.code)

        threads = [threading.Thread(target=open_plan, args=(plan,)) for plan in ("plan-a", "plan-b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual((outcomes, len(self.worker().asked)), (["opened", "opened"], 1))

    def test_a_worker_seeing_other_folders_is_refused_with_each_folders_reason(self):
        self.worker().answers = {str(self.data): "mount_source_not_allowed", str(self.models): "f" * 64}
        with self.assertRaises(ProviderError) as raised:
            self.site.open("plan-a", "r1")
        error = raised.exception
        self.assertEqual(error.code, "worker_files_unshared")
        self.assertIn(f"{self.data}: outside the worker's allowed mount roots", error.info.message)
        self.assertIn(f"{self.models}: not shared (the worker sees another folder there)", error.info.message)
        self.assertIn("no S3 location is configured", error.info.message)
        self.assertEqual(self.controller.projects, {})
        self.worker().answers = {}  # a refusal is not kept: once the worker sees the folders, it opens
        self.site.open("plan-a", "r1")
        self.assertEqual(len(self.controller.projects), 2)

    def test_a_folder_the_gateway_cannot_write_is_unshared_without_asking_the_worker_about_it(self):
        self.models.chmod(0o555)
        self.addCleanup(self.models.chmod, 0o755)
        with self.assertRaises(ProviderError) as raised:
            self.site.open("plan-a", "r1")
        message = raised.exception.info.message
        self.assertIn(f"{self.models}: the gateway cannot write its check file there", message)
        (asked,) = self.worker().asked
        self.assertNotIn(str(self.models), [mount.source for mount in asked])
        self.assertEqual([path.name for path in self.models.iterdir()], [])  # no temporary file left

    def test_a_worker_sharing_no_folder_but_moving_objects_gets_containers_over_s3_until_it_restarts(self):
        """A worker on another machine: the mount check fails, the S3 check passes."""
        self.unshare()
        site = self.transfers_site()
        self.assertEqual(site.open("plan-a", "r1").files.mode, "transfers")
        site.open("plan-a", "r2")
        (probe,) = self.bucket
        self.assertTrue(probe.startswith(f"{self.TRANSFERS}khai-probe/"))
        self.assertEqual(len(self.worker().asked), 1)  # the second session uses the kept mode
        projects = {project.spec.key.project_id: project for project in self.controller.projects.values()}
        self.assertEqual(
            sorted(projects),
            ["r1.data_services.1", "r1.pytorch.1", "r1.transfers-probe.1"]
            + ["r2.data_services.1", "r2.pytorch.1"],
        )
        checked = projects["r1.transfers-probe.1"]
        self.assertEqual((checked.spec.container.mounts, checked.state), ((), ProjectState.CANCELLED))
        for name in ("r1.pytorch.1", "r2.data_services.1"):
            container = projects[name].spec.container
            self.assertEqual((container.mounts, container.data_dir_mount), ((), "/khai/data"))
        self.worker().instance_id = "restarted"
        site.open("plan-a", "r3")
        self.assertEqual(len(self.worker().asked), 2)

    def vlm_site(self, credentials=None):
        site = self.site.open("plan-a", "r1")
        return replace(site, credentials=credentials or {})

    def on_the_gateways_machine(self, machine=HERE):
        """The worker's last readiness reply names ``machine``; the gateway is on ``HERE``."""
        worker = WorkerRegistration(
            worker_id=TARGET,
            instance_id=self.worker().instance_id,
            scope=SCOPE,
            target_id=TARGET,
        )
        readiness.record_readiness(
            self.execution.root, worker, ["NVIDIA A100 80GB PCIe"], None, machine
        )
        return mock.patch("khai.harness.cv.site.site.machine_identity", return_value=HERE)

    def test_the_vlm_check_asks_the_vlm_from_the_gap_analysis_container_with_its_key(self):
        site = self.vlm_site({"KHAI_DEFT_API_KEY": "http://10.0.0.5:8000/v1/"})
        url = "http://10.0.0.5:8000/v1"
        endpoint = {"model": "qwen-vl", "base_url": url, "api_key_env": "KHAI_DEFT_API_KEY"}

        site.check_vlm("plan-a", "r1", endpoint)

        (container,) = self.controller.vlm_checks
        (job,) = [
            job.spec for job in self.controller.jobs.values() if job.spec.container is container
        ]
        gap_image = self.execution.key_for("analyze")
        self.assertEqual(job.key.execution.project_id, f"r1.{gap_image}.1")  # its open container
        self.assertEqual(job.key.execution.run_id, VLM_CHECK_RUN)
        self.assertEqual(container.argv, ("python3", "-c", VLM_PROBE))
        self.assertEqual(container.credentials, ("KHAI_DEFT_API_KEY",))
        asked = (VLM_CHECK_BASE_URL, VLM_CHECK_MODEL, VLM_CHECK_KEY_ENV)
        self.assertEqual(
            [container.environment[name] for name in asked], [url, "qwen-vl", "KHAI_DEFT_API_KEY"]
        )
        project = site.project(_plan_project(self.controller, "plan-a", "r1"), gap_image).container
        self.assertEqual((container.image, container.mounts), (project.image, project.mounts))

    def test_a_vlm_endpoint_without_a_key_is_checked_without_one(self):
        endpoint = {"model": "m", "base_url": "http://h:1/v1", "api_key_env": "K"}
        self.vlm_site().check_vlm("plan-a", "r1", endpoint)
        (container,) = self.controller.vlm_checks
        self.assertEqual((container.credentials, container.environment[VLM_CHECK_KEY_ENV]), ((), ""))

    def test_an_unreachable_localhost_vlm_fails_the_preflight_check_saying_what_to_set(self):
        self.controller.vlm_exit = EXIT_UNREACHABLE
        endpoint = {"model": "qwen-vl", "base_url": "http://localhost:8000/v1", "api_key_env": ""}
        with self.assertRaises(ProviderError) as raised:
            self.vlm_site().check_vlm("plan-a", "r1", endpoint)

        self.assertEqual(raised.exception.code, "worker_preflight_failed")
        message = raised.exception.info.message
        unreachable = "the endpoint cannot be reached from the gear container (http://localhost:8000/v1)"
        self.assertIn(f"- VLM: {unreachable}", message)
        self.assertIn("names the gateway's machine, which gear containers reach only when", message)
        self.assertIn(f"worker {TARGET} is not on the gateway's machine", message)
        self.assertIn("(exit code 11)", message)
        self.assertNotIn("sk-secretsecret12345", message)  # the Job's output is masked
        details = raised.exception.info.to_dict()["details"]
        self.assertEqual(details["vlm"], {"model": "qwen-vl", "base_url": "http://localhost:8000/v1"})

    def test_a_localhost_vlm_is_checked_as_the_host_from_a_worker_on_the_gateways_machine(self):
        site = self.vlm_site({"KHAI_DEFT_API_KEY": "http://localhost:8000/v1/"})
        url = "http://localhost:8000/v1/"
        endpoint = {"model": "qwen-vl", "base_url": url, "api_key_env": "KHAI_DEFT_API_KEY"}
        with self.on_the_gateways_machine():
            site.check_vlm("plan-a", "r1", endpoint)

        (container,) = self.controller.vlm_checks
        self.assertEqual(
            container.environment[VLM_CHECK_BASE_URL], "http://host.docker.internal:8000/v1/"
        )
        self.assertEqual(container.credentials, ("KHAI_DEFT_API_KEY",))  # to the same machine

    def test_a_localhost_vlm_the_container_cannot_reach_on_the_gateways_machine_says_what_to_check(self):
        self.controller.vlm_exit = EXIT_UNREACHABLE
        endpoint = {"model": "qwen-vl", "base_url": "http://127.0.0.1:8000/v1", "api_key_env": ""}
        with self.on_the_gateways_machine(), self.assertRaises(ProviderError) as raised:
            self.vlm_site().check_vlm("plan-a", "r1", endpoint)

        message = raised.exception.info.message
        self.assertIn(
            "(http://127.0.0.1:8000/v1, asked as http://host.docker.internal:8000/v1)", message
        )
        self.assertIn("must listen on all interfaces (0.0.0.0), not only 127.0.0.1", message)
        self.assertIn("host firewall must accept connections from Docker's networks", message)

    def test_a_worker_on_another_machine_gets_the_localhost_vlm_unchanged(self):
        endpoint = {"model": "qwen-vl", "base_url": "http://localhost:8000/v1", "api_key_env": ""}
        for machine in ("b" * 64, None):  # another machine, or one the worker did not name
            self.controller.vlm_checks.clear()
            with self.on_the_gateways_machine(machine):
                self.vlm_site().check_vlm("plan-a", "r1", endpoint)
            (container,) = self.controller.vlm_checks
            self.assertEqual(container.environment[VLM_CHECK_BASE_URL], "http://localhost:8000/v1")

    def test_a_jobs_localhost_endpoint_is_sent_as_the_host_only_to_a_worker_on_the_gateways_machine(self):
        """Only the ``job.json`` the worker gets changes: the credential check and the request keep
        the URL as configured, and a worker on another machine gets it unchanged."""
        astra = {"model": "vlm", "base_url": "http://localhost:8000/v1", "api_key_env": "KHAI_DEFT_API_KEY"}
        site = replace(
            self.site, credentials={"KHAI_DEFT_API_KEY": "http://localhost:8000/v1"}
        ).open("plan-a", "r1")
        sent = {}
        logged = []
        handler = logging.Handler()
        handler.emit = logged.append
        logger = logging.getLogger("khai.harness.cv.site.site")
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        self.addCleanup(logger.removeHandler, handler)
        for machine, key in ((HERE, "a"), ("b" * 64, "b")):
            job = request("analyze", key=key * 64, methods={"gap_analysis": astra_method(astra)})
            with self.on_the_gateways_machine(machine):
                site.submit(job)
            written = json.loads((site.folder(job) / "job.json").read_text())
            sent[machine] = written["payload"]["options"]["methods"]["gap_analysis"]["params"][
                "base_url"
            ]
            self.assertEqual(
                job["payload"]["options"]["methods"]["gap_analysis"]["params"], astra
            )
            rewritten = [
                record for record in logged if record.getMessage() == "gear.endpoint_rewritten"
            ]
            self.assertEqual(len(rewritten), 1 if machine == HERE else 0)
            logged.clear()
        self.assertEqual(sent[HERE], "http://host.docker.internal:8000/v1")
        self.assertEqual(sent["b" * 64], "http://localhost:8000/v1")
        declared = [job.spec.container.credentials for job in self.controller.jobs.values()]
        self.assertEqual(declared, [("KHAI_DEFT_API_KEY",)] * 2)

    def test_a_busy_vlm_was_reached_so_the_check_passes(self):
        self.controller.vlm_exit = EXIT_BUSY
        with self.assertLogs("khai.harness.cv.site.site", "WARNING"):
            self.vlm_site().check_vlm("plan-a", "r1", {"model": "m", "base_url": "http://h:1/v1"})

    def test_the_vlm_check_never_sends_a_key_to_another_endpoint(self):
        site = self.vlm_site({"KHAI_DEFT_API_KEY": "http://10.0.0.5:8000/v1"})
        endpoint = {
            "model": "m",
            "base_url": "http://elsewhere:1/v1",
            "api_key_env": "KHAI_DEFT_API_KEY",
        }
        with self.assertRaises(ValidationError) as raised:
            site.check_vlm("plan-a", "r1", endpoint)
        self.assertEqual(raised.exception.code, "credential_endpoint_mismatch")
        self.assertEqual(self.controller.vlm_checks, [])

    def test_the_transfers_check_downloads_a_new_probe_object_by_its_size_and_sha256(self):
        site = self.transfers_site()
        project = site.project(_plan_project(self.controller, "plan-a", "r1"), "data_services")
        self.assertIsNone(site.check_transfers(project, self.TRANSFERS))
        ((url, content),) = self.bucket.items()
        self.assertTrue(url.startswith(f"{self.TRANSFERS}khai-probe/"))
        (job,) = [job.spec for job in self.controller.jobs.values()]
        (download,) = job.pre_transfers
        self.assertEqual((job.container, job.post_transfers, download.url), (None, (), url))
        self.assertEqual((download.sha256, download.size_bytes), (sha256(content), len(content)))

    def test_a_probe_job_that_does_not_end_in_time_is_a_failed_check(self):
        self.controller.hold = True
        site = self.transfers_site()
        project = site.project(_plan_project(self.controller, "plan-a", "r1"), "data_services")
        with mock.patch.object(transfers, "PROBE_SECONDS", 0.05):
            self.assertEqual(site.check_transfers(project, self.TRANSFERS), "transfers_timeout")

    def test_a_failed_transfers_check_names_why_the_worker_cannot_move_objects_each_time(self):
        async def refused(files):
            raise ProviderError("storage_endpoint_unknown", "no credentials for that endpoint")

        site = self.transfers_site(refused)
        self.worker().answers = {str(self.data): "mount_token_missing"}
        for plan_project in ("r1", "r2"):  # a refusal is not kept: the second session checks again
            with self.assertRaises(ProviderError) as raised:
                site.open("plan-a", plan_project)
            message = raised.exception.info.message
            self.assertIn(f"{self.data}: not shared (the worker sees another folder there)", message)
            self.assertIn(f"it cannot move objects at {self.TRANSFERS} (storage_endpoint_unknown)", message)
        self.assertEqual(len(self.worker().asked), 2)
        self.assertEqual(self.controller.jobs, {})  # nothing was uploaded, so no probe Job ran
        execution = replace(self.execution, transfers_url=self.TRANSFERS)
        no_uploads = self.make_site(self.make_compute(), execution)
        project = no_uploads.project(_plan_project(self.controller, "plan-a", "r1"), "data_services")
        self.assertEqual(no_uploads.check_transfers(project, self.TRANSFERS), "transfers_unsupported")

    def test_a_worker_short_of_containers_is_told_the_setting_to_raise(self):
        self.controller.capacity = 1
        with self.assertRaises(ConflictError) as raised:
            self.site.open("plan-a", "r1")
        self.assertEqual(raised.exception.code, "worker_project_capacity")
        self.assertIn("raise it to at least 2", raised.exception.info.message)
        self.assertIn("KHAI_MAX_ACTIVE_PROJECTS", raised.exception.info.message)


class SweepTests(ComputeBackendTestCase):
    """The retention sweep of a site's Job folders (``site.sweep_jobs`` / ``jobs.sweep_jobs``)."""

    RETENTION = {"jobs_days": 7, "margin_gb": 20}

    def ended_job(self, name, age_days=0, collected=True):
        folder = self.directory / "compute" / "jobs" / name
        (folder / "outputs").mkdir(parents=True)
        (folder / "outputs" / "result.json").write_text("{}")
        if collected:
            (folder / "collected").touch()  # the runner's mark that every output reached its cache
        when = time.time() - age_days * 86400
        os.utime(folder, (when, when))
        return folder

    def test_ended_jobs_older_than_the_retention_days_are_removed(self):
        old = self.ended_job("plan-a.r1.train", age_days=8)
        fresh = self.ended_job("plan-a.r2.train", age_days=1)
        running = self.directory / "compute" / "jobs" / "plan-a.r3.train"
        running.mkdir()  # no outputs/result.json: not terminal, never touched
        removed = sweep_jobs(
            running.parent, self.RETENTION, 200, free_bytes=lambda path: 500 * 1e9
        )
        self.assertEqual(removed, [old])
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists() and running.exists())

    def test_a_terminal_job_whose_outputs_were_not_collected_survives(self):
        uncollected = self.ended_job("plan-a.r1.train", age_days=30, collected=False)
        for retention, free in ((self.RETENTION, 500 * 1e9), ({"jobs_days": 30, "margin_gb": 20}, 0.0)):
            removed = sweep_jobs(
                uncollected.parent, retention, 200, free_bytes=lambda path: free
            )
            self.assertEqual(removed, [])
            self.assertTrue(uncollected.exists())

    def test_the_oldest_ended_jobs_go_until_the_margin_is_free(self):
        first, second, third = (
            self.ended_job("plan-a.r1.train", 3),
            self.ended_job("plan-a.r2.train", 2),
            self.ended_job("plan-a.r3.train", 1),
        )
        frees = iter([0.0, 0.0, 500 * 1e9])  # each removal frees space; two are enough
        removed = sweep_jobs(
            self.directory / "compute" / "jobs",
            {"jobs_days": 30, "margin_gb": 20},
            200,
            free_bytes=lambda path: next(frees),
        )
        self.assertEqual(removed, [first, second])  # the third survives: free is rechecked
        self.assertFalse(first.exists() or second.exists())
        self.assertTrue(third.exists())

    def test_nothing_is_removed_when_the_disk_has_the_margin(self):
        kept = self.ended_job("plan-a.r1.train", age_days=1)
        removed = sweep_jobs(
            self.directory / "compute" / "jobs",
            {"jobs_days": 30, "margin_gb": 20},
            200,
            free_bytes=lambda path: 500 * 1e9,
        )
        self.assertEqual(removed, [])
        self.assertTrue(kept.exists())


class PreflightTests(ComputeBackendTestCase):
    """The worker's preflight check when a plan Project starts there: every check again, each time."""

    LOGIN = "registry_login_required: registry.example refuses the registry login of account khai"

    def preflight_error(self, site=None, project_id="r1"):
        with self.assertRaises(ProviderError) as raised:
            (site or self.site).preflight("plan-a", project_id)
        self.assertEqual(raised.exception.code, "worker_preflight_failed")
        return raised.exception

    def test_a_worker_passing_every_check_is_recorded_and_no_container_opens(self):
        checked = self.site.preflight("plan-a", "r1")
        self.assertEqual(
            {key: checked[key] for key in ("worker_id", "free_gb", "sharing")},
            {"worker_id": TARGET, "free_gb": 500.0, "sharing": "mounts"},
        )
        self.assertEqual(checked["instance_id"], self.worker().instance_id)
        asked = {spec.key.project_id: spec.container for spec in self.worker().readiness_asked}
        self.assertEqual(sorted(asked), ["r1.data_services", "r1.pytorch"])
        self.assertEqual(asked["r1.pytorch"].image, PYTORCH)
        for container in asked.values():  # the containers as they would run, their files checked apart
            self.assertEqual((container.mounts, container.resources.gpu_devices), ((), ("all",)))
        self.assertEqual(len(self.worker().asked), 1)  # the mount check
        self.assertEqual(self.controller.projects, {})

    def test_the_jobs_user_names_resolve_to_their_uid_and_gid(self):
        me = pwd.getpwuid(os.getuid())
        group = grp.getgrgid(me.pw_gid)
        self.assertEqual(_uid_gid(f"{me.pw_name}:{group.gr_name}"), (me.pw_uid, me.pw_gid))
        self.assertEqual(_uid_gid(me.pw_name), (me.pw_uid, me.pw_gid))
        self.assertIsNone(_uid_gid("not-a-user-name"))

    def test_a_container_user_other_than_the_work_roots_owner_is_a_warning(self):
        # a user name this host cannot resolve skips the file_access check; the warning still fires
        execution = replace(self.execution, container_user="not-a-user-name", owner_user="3:4")
        checked = self.make_site(self.make_compute(), execution).preflight("plan-a", "r1")
        (warning,) = checked["warnings"]
        self.assertIn("container_user_mismatch", warning)
        self.assertIn("not-a-user-name", warning)
        self.assertIn("3:4", warning)
        self.assertIn(str(execution.root), warning)

    def test_a_container_user_equal_to_the_work_roots_owner_warns_nothing(self):
        me = f"{os.getuid()}:{os.getgid()}"
        execution = replace(self.execution, container_user=me, owner_user=me)
        checked = self.make_site(self.make_compute(), execution).preflight("plan-a", "r1")
        self.assertEqual(checked["warnings"], [])

    def test_a_path_the_jobs_user_cannot_use_is_one_file_access_failure(self):
        self.data.chmod(0o700)  # owned by this user: another uid falls back to "other" (no access)
        execution = replace(
            self.execution,
            container_user="987654:987654",
            root=self.directory / "private",
        )
        (self.directory / "private").mkdir(mode=0o500)
        error = self.preflight_error(self.make_site(self.make_compute(), execution))
        message = error.info.message
        self.assertIn("file_access", message)
        self.assertIn(f"{self.data} (read)", message)
        self.assertIn(f"{execution.root} (write)", message)
        self.assertNotIn(str(self.models), message)  # the readable store is not listed

    def test_every_check_runs_again_each_time_a_plan_project_starts(self):
        """Nothing an earlier check found is trusted: the worker machine can change."""
        self.site.open("plan-a", "r1")  # decides the worker's mode and keeps it for the Jobs
        self.site.preflight("plan-a", "r2")
        self.site.preflight("plan-a", "r3")
        self.assertEqual(len(self.worker().asked), 3)
        self.assertEqual(len(self.worker().readiness_asked), 4)

    def test_failed_checks_are_reported_each_with_its_reason_and_what_passed(self):
        self.worker().readiness = {PYTORCH: {"image": self.LOGIN}}
        self.worker().free_bytes = 150 * 10**9
        error = self.preflight_error()
        message = error.info.message
        self.assertTrue(
            message.startswith(
                f"Worker {TARGET} failed the preflight check, so plan plan-a's gear cannot run there"
                " (2 checks failed):\n"
            )
        )
        self.assertIn(f"\n- image pytorch (registry.example/tao-pytorch): {self.LOGIN}\n", message)
        self.assertIn(
            "\n- disk: 150.0 GB free on the disk of the worker's root folder; a plan needs at least 200 GB"
            " free there (gears.data.execution.min_free_gb)",
            message,
        )
        self.assertIn("\nPassed: image data_services (registry.example/tao-data-services); GPU.", message)
        self.assertTrue(message.endswith("\nNot checked until the checks above pass: files."))
        self.assertEqual(self.worker().asked, [])  # the files are checked once the rest passed
        self.assertEqual(self.controller.projects, {})
        details = error.info.details
        self.assertEqual((details["free_bytes"], details["min_free_bytes"]), (150 * 10**9, 200 * 10**9))
        self.assertEqual(sorted(details["failed"]), ["disk", "image pytorch (registry.example/tao-pytorch)"])

    def test_a_gpu_the_containers_cannot_use_is_reported_once(self):
        reason = "nvidia_runtime_not_configured: Configure the NVIDIA runtime for Docker and recheck"
        self.worker().readiness = {image: {"gpu": reason} for image in (PYTORCH, DATA_SERVICES)}
        message = self.preflight_error().info.message
        self.assertIn("(1 check failed)", message)
        needs = "(the containers need the NVIDIA driver, the NVIDIA Container"
        self.assertIn(f"\n- GPU: {reason} {needs}", message)

    def test_unshared_files_fail_the_check_and_no_job_uses_the_mode_kept_before(self):
        self.site.open("plan-a", "r1")
        self.worker().answers = {str(self.data): "mount_source_not_allowed"}
        message = self.preflight_error(project_id="r2").info.message
        self.assertIn(
            f"\n- files: Worker {TARGET} does not share the gear's folders with the gateway"
            f" ({self.data}: outside the worker's allowed mount roots); no S3 location is configured",
            message,
        )
        self.assertIn("Passed: image data_services", message)
        with self.assertRaises(ProviderError) as raised:  # the kept mode is gone: the next open checks
            self.site.open("plan-a", "r2")
        self.assertEqual(raised.exception.code, "worker_files_unshared")

    def test_a_worker_sharing_no_folder_passes_over_s3(self):
        self.unshare()
        site = self.transfers_site()
        self.assertEqual(site.preflight("plan-a", "r1")["sharing"], "transfers")
        projects = self.controller.projects.values()
        probe = next(p for p in projects if "transfers-probe" in p.spec.key.project_id)
        self.assertIs(probe.state, ProjectState.CANCELLED)

    def test_a_worker_that_cannot_be_checked_fails_the_check(self):
        self.worker().readiness_error = ProviderError("worker_disk_unreadable", "Cannot read the disk")
        message = self.preflight_error().info.message
        self.assertIn(
            f"\n- worker: Worker {TARGET} could not be checked: worker_disk_unreadable: Cannot read the disk",
            message,
        )
        self.assertTrue(message.endswith("\nNot checked until the checks above pass: GPU, disk, files."))

    def test_no_worker_to_check_fails_the_check(self):
        self.worker().registered = False
        message = self.preflight_error().info.message
        self.assertTrue(message.startswith("No worker could be checked for plan plan-a:"))
        self.assertIn("worker_connection_unavailable", message)

    def test_the_free_space_a_plan_needs_is_the_sites_setting(self):
        self.worker().free_bytes = 150 * 10**9
        site = self.make_site(self.compute, replace(self.execution, min_free_gb=100))
        self.assertEqual(site.preflight("plan-a", "r1")["free_gb"], 150.0)


class TransfersTests(ComputeBackendTestCase):
    """Jobs on a worker that shares none of the site's folders but moves objects at its S3 location."""

    def setUp(self):
        super().setUp()
        self.unshare()
        self.site = self.transfers_site()
        self.weights = self.directory / "weights"
        self.weights.write_bytes(b"weights")
        self.dataset = self.data / "pas" / "proxy"
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / "images" / "a.jpg").write_bytes(b"a")
        (self.dataset / "labels.json").write_text("{}")

    def snapshot(self, key="k" * 64, site=None):
        """Submit a snapshot of the dataset that reads the weights."""
        site = site or self.site
        job = request("snapshot", key=key, location=str(self.dataset))
        site.stage(job, {sha256(b"weights"): self.weights})
        site.submit(job)
        return job

    def deliveries(self):
        """What each Job that gave the worker files downloaded, by object URL."""
        return [
            sorted(transfer.url for transfer in job.spec.pre_transfers)
            for job in self.controller.jobs.values()
            if job.spec.key.execution.job_id.startswith("deliver-")
        ]

    def reports(self):
        """The Jobs that brought a failed op's report back."""
        jobs = self.controller.jobs.values()
        return [job for job in jobs if job.spec.key.execution.job_id.endswith(".report")]

    def tree(self):
        """The content tree the last Job read the dataset from (its digest)."""
        return self.controller.mounted_requests[-1]["payload"]["options"]["location"].rsplit("/", 1)[1]

    def worker_files(self, tree):
        """The files of a content tree in the worker's data directory."""
        folder = self.directory / "worker" / "khai" / "trees" / tree
        return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())

    def test_a_job_gets_its_files_runs_in_the_workers_data_directory_and_its_outputs_come_back(self):
        job = self.snapshot()

        status = self.site.status(job)
        self.assertEqual((status.state, status.gpu_seconds), (JobState.SUCCEEDED, 12.5))
        self.assertEqual(result_of(self.site, job)["report"], "report.json")
        listing = [["images/a.jpg", sha256(b"a")], ["labels.json", sha256(b"{}")]]
        tree = hashlib.sha256(json.dumps(listing).encode()).hexdigest()  # the folder by its content
        weights, base = sha256(b"weights"), self.TRANSFERS
        dataset = [f"{base}trees/{tree}/images/a.jpg", f"{base}trees/{tree}/labels.json"]
        self.assertEqual(self.deliveries(), [[f"{base}inputs/{weights}", *dataset]])
        self.assertEqual((self.directory / "worker" / "khai" / "inputs" / weights).read_bytes(), b"weights")
        self.assertEqual(self.worker_files(tree), ["images/a.jpg", "labels.json"])
        (sent,) = self.controller.mounted_requests
        self.assertEqual(sent["payload"]["options"]["location"], f"/khai/data/khai/trees/{tree}")
        (spec,) = [job.spec for job in self.controller.jobs.values() if job.spec.container is not None]
        inside = f"/khai/data/khai/jobs/{JOB}"
        run = ("khai-op", "run", "--job", f"{inside}/job.json", "--inputs", "/khai/data/khai/inputs")
        script = ("bash", "-c", RUN_SCRIPT, "khai-run", PUBLISH_PROGRAM, inside, "/khai/data/khai/inputs",
                  str(1 << 30))
        self.assertEqual(spec.container.argv, (*script, *run, "--outputs", f"{inside}/outputs"))
        self.assertEqual((spec.container.mounts, spec.container.data_dir_mount), ((), "/khai/data"))
        (download,) = spec.pre_transfers
        local_request = (self.directory / "compute" / "jobs" / JOB / "job.json").read_bytes()
        job_file = f"{base}jobs/{JOB}/job.json"
        self.assertEqual((download.url, download.sha256), (job_file, sha256(local_request)))
        publish, report = f"{base}jobs/{JOB}/publish/", f"{base}jobs/{JOB}/report/"
        self.assertEqual(
            [(upload.direction, upload.url) for upload in spec.post_transfers],
            [(TransferDirection.UPLOAD, publish), (TransferDirection.UPLOAD, report)],
        )
        # every output by its content in the bucket, and in the inputs the worker's Jobs share
        for name in ("report.json", "result.json"):
            content = (self.site.outputs(job) / name).read_bytes()
            self.assertEqual(self.bucket[publish + sha256(content)], content)
            self.assertEqual(
                (self.directory / "worker" / "khai" / "inputs" / sha256(content)).read_bytes(), content)
        self.assertFalse((self.directory / "compute" / "jobs" / JOB / "report").exists())

    def test_a_describe_document_comes_back_over_s3_beside_the_job_objects(self):
        execution = replace(self.site.execution, root=self.directory / "unchecked")
        site = self.make_site(self.site.compute, execution)
        self.assertEqual(site.fetch_describes_for_planning(), [])
        self.assertEqual(Offers.configured(execution).undescribed, ())
        name = f"describe-pytorch-{'a' * 12}"
        url = f"{self.TRANSFERS}{DESCRIBE_DIR}/{name}/outputs/describe.json"
        self.assertEqual(json.loads(self.bucket[url]), describe_documents()[PYTORCH_DIGEST])
        self.assertTrue((execution.root / DESCRIBE_DIR / name / "outputs" / "describe.json").is_file())
        self.assertFalse(any(url.startswith(f"{self.TRANSFERS}jobs/") for url in self.bucket))
        self.assertEqual([path.name for path in (execution.root / "jobs").iterdir() if path.is_dir()], [])

    def test_outputs_of_any_number_of_files_come_back_by_their_content(self):
        self.controller.extra_outputs = 40
        job = self.snapshot()
        self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)
        outputs = self.site.outputs(job)
        entries = json.loads((outputs / "manifest.json").read_text())["files"]
        self.assertEqual(len(entries), 42)
        for entry in entries:
            self.assertEqual(sha256((outputs / entry["path"]).read_bytes()), entry["sha256"])
        self.assertEqual(json.loads((outputs / "published.json").read_text())["files"], {})  # all small

    def test_a_large_output_stays_in_the_store_and_the_gateway_downloads_only_the_small_ones(self):
        self.controller.extra_outputs = 2
        downloaded = []
        gateway = self.site.compute.downloads

        async def counted(files_):
            downloaded.extend(files_)
            await gateway(files_)

        self.site.compute.downloads = counted
        with mock.patch.object(files, "SMALL_OUTPUT_BYTES", 7), mock.patch.object(files, "PART_BYTES", 4):
            job = self.snapshot()
            self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)
        outputs, publish = self.site.outputs(job), f"{self.TRANSFERS}jobs/{JOB}/publish/"
        remote = json.loads((outputs / "published.json").read_text())["files"]
        self.assertEqual(sorted(remote), ["objects/0000", "objects/0001", "report.json"])
        record = remote["objects/0000"]
        self.assertEqual((record["sha256"], record["size"]), (sha256(b"object 0"), 8))
        self.assertEqual(  # beyond the part size: two parts, each checked by its own digest
            [(part["url"], part["size"]) for part in record["parts"]],
            [(f"{publish}{record['sha256']}.part-00000", 4), (f"{publish}{record['sha256']}.part-00001", 4)],
        )
        self.assertFalse((outputs / "objects").exists())
        self.assertTrue(all(url.startswith(f"{self.TRANSFERS}jobs/{JOB}/report/") for url in downloaded))
        kept = json.loads((self.execution.root / transfers.OBJECTS_FILE).read_text())
        self.assertEqual(kept["uploaded"][record["parts"][0]["url"]], record["parts"][0]["sha256"])

    def test_the_run_script_keeps_the_ops_exit_code_and_publishes_only_after_it_succeeded(self):
        job, inputs = self.directory / "job", self.directory / "inputs"
        (job / "outputs").mkdir(parents=True)
        (job / "outputs" / "result.json").write_text("{}")
        entry = {"path": "result.json", "sha256": sha256(b"{}"), "schema": "json", "size": 2}
        (job / "outputs" / "manifest.json").write_text(json.dumps({"files": [entry]}))
        for command, code in ((("sh", "-c", "exit 10"), 10), (("true",), 0)):
            with self.subTest(command=command):
                run = ["bash", "-c", RUN_SCRIPT, "khai-run", PUBLISH_PROGRAM, str(job), str(inputs), "64",
                       *command]
                self.assertEqual(subprocess.run(run).returncode, code)
                self.assertEqual((job / "publish" / sha256(b"{}")).is_file(), code == 0)
        index = json.loads((job / "report" / "publish.json").read_text())["files"]
        self.assertEqual(index["result.json"]["parts"],
                         [{"name": sha256(b"{}"), "sha256": sha256(b"{}"), "size": 2}])

    def test_a_published_output_other_than_the_one_the_worker_uploaded_is_refused(self):
        job = self.snapshot()
        content = json.dumps({"reachable": True}).encode()
        self.bucket[f"{self.TRANSFERS}jobs/{JOB}/publish/{sha256(content)}"] = b"tampered"
        with self.assertRaises(ProviderError) as raised:
            self.site.status(job)
        self.assertEqual(raised.exception.code, "worker_output_invalid")
        self.assertFalse((self.site.outputs(job) / "manifest.json").exists())

    def test_a_job_reads_exactly_the_files_its_folder_has_now(self):
        self.snapshot("1" * 64)
        first = self.tree()
        (self.dataset / "images" / "a.jpg").unlink()
        (self.dataset / "images" / "z.jpg").write_bytes(b"z")
        self.snapshot("2" * 64)
        self.assertNotEqual(self.tree(), first)
        self.assertEqual(self.worker_files(self.tree()), ["images/z.jpg", "labels.json"])

    def test_files_the_bucket_and_the_worker_hold_move_again_only_when_changed_or_the_worker_restarts(self):
        self.snapshot("1" * 64)
        stored = len(self.uploaded)
        self.snapshot("2" * 64)
        second = job_id(request("snapshot", key="2" * 64))
        self.assertEqual(self.uploaded[stored:], [f"{self.TRANSFERS}jobs/{second}/job.json"])
        self.assertEqual(len(self.deliveries()), 1)  # the worker holds the files the second Job reads

        (self.dataset / "labels.json").write_text('{"changed": true}')
        self.snapshot("3" * 64)
        tree = f"{self.TRANSFERS}trees/{self.tree()}/"
        self.assertEqual(self.deliveries()[-1], [f"{tree}images/a.jpg", f"{tree}labels.json"])

        self.worker().instance_id = "restarted"
        moved = len(self.uploaded)
        self.snapshot("4" * 64)
        self.assertEqual(len(self.deliveries()[-1]), 3)  # a new instance gets every file again
        self.assertFalse(any("/trees/" in url or "/inputs/" in url for url in self.uploaded[moved:]))

    def test_files_the_bucket_lost_are_uploaded_again_and_tried_once_more(self):
        self.snapshot("1" * 64)
        for url in [url for url in self.bucket if "/trees/" in url or "/inputs/" in url]:
            del self.bucket[url]  # expired by a lifecycle rule
        self.worker().instance_id = "restarted"
        job = self.snapshot("2" * 64)
        self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)
        self.assertEqual(len(self.deliveries()), 3)  # the first Job's, then a failed one and its retry

    def test_more_files_than_one_job_carries_go_in_several_deliveries(self):
        with mock.patch.object(transfers, "MAX_JOB_TRANSFERS", 2):
            job = self.snapshot()
        self.assertEqual([len(delivery) for delivery in self.deliveries()], [2, 1])
        self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)

    def test_links_in_a_store_are_delivered_as_the_files_they_name_one_out_of_it_is_refused(self):
        (self.dataset / "images" / "b.jpg").symlink_to("a.jpg")
        self.snapshot("1" * 64)
        tree = self.directory / "worker" / "khai" / "trees" / self.tree()
        self.assertEqual((tree / "images" / "b.jpg").read_bytes(), b"a")

        outside = self.directory / "elsewhere.jpg"
        outside.write_bytes(b"x")
        (self.dataset / "images" / "c.jpg").symlink_to(outside)
        with self.assertRaises(ValidationError) as raised:
            self.snapshot("2" * 64)
        self.assertEqual(raised.exception.code, "path_outside_stores")
        self.assertFalse(any(url.endswith("c.jpg") for url in self.bucket))

    def test_a_store_file_an_object_url_cannot_name_is_refused_with_its_path(self):
        (self.dataset / "images" / "a#b.jpg").write_bytes(b"x")
        with self.assertRaises(ValidationError) as raised:
            self.snapshot()
        self.assertEqual(raised.exception.code, "untransferable_store_file")
        self.assertIn(str(self.dataset / "images" / "a#b.jpg"), raised.exception.info.message)

    def test_records_of_a_newer_schema_are_refused(self):
        self.site.open("plan-a", "r1")
        (self.directory / "compute" / "objects.json").write_text(json.dumps({"schema_version": 2}))
        with self.assertRaises(SchemaVersionError) as raised:
            self.snapshot()
        self.assertEqual(raised.exception.code, "unsupported_schema_version")

    def test_a_path_style_location_works_like_an_s3_one_and_maps_as_the_worker_does(self):
        execution = replace(self.execution, transfers_url="http://s3.local:9000/bucket/khai/")
        site = self.make_site(self.make_compute(self.uploads, self.downloads), execution)
        job = self.snapshot("p" * 64, site)
        self.assertEqual(site.status(job).state, JobState.SUCCEEDED)
        self.assertIn(f"http://s3.local:9000/bucket/khai/inputs/{sha256(b'weights')}", self.bucket)
        worker = WorkerTransfers(self.directory / "data-dir")
        for url in ("s3://bucket/khai/x/y", "s3://bucket/z", "http://s3.local:9000/bucket/a/b", "https://h/bucket/c"):
            with self.subTest(url=url):
                where = worker._local_path(parse_object_url(url))
                self.assertEqual(where, self.directory / "data-dir" / _object_key(url))

    def test_a_delivery_the_worker_cannot_download_fails_the_submit_and_is_uploaded_again_next_time(self):
        async def losing_the_image(files):
            await self.uploads({url: path for url, path in files.items() if not url.endswith("a.jpg")})

        with self.assertRaises(ProviderError) as raised:
            self.snapshot(site=self.transfers_site(losing_the_image))
        self.assertEqual(raised.exception.code, "worker_delivery_failed")
        self.assertIn(f"from {self.TRANSFERS} (transfer_failed)", raised.exception.info.message)
        self.assertNotIn(JOB, self.submitted())
        job = self.snapshot()
        self.assertTrue(any(url.endswith("images/a.jpg") for url in self.bucket))
        self.assertEqual(self.site.status(job).state, JobState.SUCCEEDED)

    def test_a_failed_op_brings_its_own_error_back_from_the_worker_once(self):
        self.controller.outcome = "op_error"
        job = self.snapshot()
        self.assertEqual(self.site.status(job).state, JobState.FAILED)
        self.assertEqual(result_of(self.site, job)["error"]["code"], "dataset")
        self.site.status(job)
        self.assertEqual(len(self.reports()), 1)

    def test_a_job_that_left_no_report_fails_with_the_workers_error_and_log(self):
        self.controller.outcome = "fail"
        job = self.snapshot()
        status = self.site.status(job)
        self.assertEqual(status.state, JobState.FAILED)
        self.assertIn("container_exit: exited 20 (exit code 20)", status.error)
        self.assertFalse((self.site.outputs(job) / "result.json").exists())

    def test_a_job_never_accepted_over_s3_then_submitted_on_shared_folders_forgets_its_transfers(self):
        start_job = FakeController.start_job

        async def losing_the_job(controller, project, job, **waits):
            if job.container is not None:
                raise ProviderError("lost", "The submission was lost")
            return await start_job(controller, project, job, **waits)

        with mock.patch.object(FakeController, "start_job", losing_the_job), self.assertRaises(ProviderError):
            self.snapshot()
        folder = self.directory / "compute" / "jobs" / JOB
        self.assertTrue((folder / "transfers.json").is_file())
        self.worker().answers, self.worker().instance_id = {}, "restarted"  # now it shares the folders
        self.controller.outcome = "fail"
        job = request("snapshot", location=str(self.dataset))
        self.site.submit(job)
        self.assertEqual(self.site.status(job).state, JobState.FAILED)
        self.assertFalse((folder / "transfers.json").exists())
        self.assertEqual(self.reports(), [])

    def test_a_run_cancelled_while_the_worker_gets_the_files_submits_no_job(self):
        self.site.open("plan-a", "r1")
        self.controller.hold = True  # the delivery never ends
        cancelled = SessionCancel(lambda: bool(self.deliveries()))  # once the worker is getting the files
        with self.assertRaises(RunCancelled):
            self.site.submit(request("snapshot", location=str(self.dataset)), cancelled)
        self.assertEqual(len(self.deliveries()), 1)
        self.assertNotIn(JOB, self.submitted())

    def test_a_run_cancelled_while_the_gateway_uploads_keeps_what_it_uploaded(self):
        self.site.open("plan-a", "r1")
        checks = iter((False, False, True))  # the folder, the first upload, then cancelled
        cancel = SessionCancel(lambda: next(checks))
        with mock.patch.object(transfers, "MAX_JOB_TRANSFERS", 1), self.assertRaises(RunCancelled):
            self.site.submit(request("snapshot", location=str(self.dataset)), cancel)
        record = json.loads((self.directory / "compute" / "objects.json").read_text())
        self.assertEqual((len(record["uploaded"]), self.deliveries()), (1, []))

    def test_the_report_of_a_job_whose_container_ended_opens_no_new_one(self):
        self.controller.outcome = "op_error"
        job = self.snapshot()
        self.compute.call(lambda controller: controller.cancel_plan("plan-a"))
        prepared = self.submitted("prepare_project")
        status = self.site.status(job)
        self.assertEqual(status.state, JobState.FAILED)
        self.assertIn("container_exit", status.error)
        self.assertEqual(self.submitted("prepare_project"), prepared)
        self.assertFalse((self.site.outputs(job) / "result.json").exists())

    def test_the_job_client_collects_the_outputs_of_a_job_over_s3_and_times_it_from_its_start(self):
        defaults = load_cv_defaults()
        defaults["execution"]["poll_s"] = 0.01
        workspace = WorkspaceProviders(self.directory / "runner", defaults=defaults)
        client = OperationClient(self.site, workspace, defaults)
        submission = Submission(OperationScope("plan-a", 1, "default", Stage.PLANNING), "planning.probe")
        bundle = workspace.artifacts.put_json({"rows": 3})
        deliver = transfers.deliver

        def slowly(site, *args, **kwargs):
            time.sleep(0.2)
            return deliver(site, *args, **kwargs)

        started = time.time()
        with mock.patch.object(transfers, "deliver", slowly):
            outcome = client.run(submission, Job(PAYLOAD, (bundle,)))
        self.assertEqual(outcome.document(workspace.artifacts), {"reachable": True})
        self.assertIn(f"{self.TRANSFERS}inputs/{bundle['sha256']}", self.bucket)
        (intent,) = [json.loads(path.read_text()) for path in Path(workspace.work).rglob("*.json")]
        self.assertGreaterEqual(intent["submitted_at"], started + 0.2)  # the files' time is not the Job's


class SandboxTests(ComputeBackendTestCase):
    """A ``run_code`` Job (agent-written code) runs in a container of its own that the worker
    enforces: no network, a read-only root, the memory limit, no GPU, no credentials, only its own
    Job's folder mounted."""

    def test_an_interactive_code_job_binds_its_session_at_submit(self):
        """A ``run_code`` Job whose request carries ``interactive``: ``specs`` binds the
        session's host-side ``job.json`` to this Job's folder — plan, bundle and bounds must
        match the binding the service wrote, and the binding lives beside the Job folders,
        never inside the Job's mount."""
        session_id, sha256 = "a1" * 16, "9" * 64
        job = request(
            "run_code",
            request={
                "bundle": {"sha256": sha256},
                "interactive": {"session_id": session_id, "max_turns": 4, "idle_s": 60},
            },
        )
        code_sessions.bind_session(
            self.site.jobs, session_id=session_id, plan_id=job["plan_id"],
            owner="agent", sha256=sha256, max_turns=4, idle_s=60,
        )
        self.site.stage(job, {})
        self.site.submit(job)
        folder = self.site.jobs.parent / "code-sessions" / session_id
        self.assertEqual(json.loads((folder / "job.json").read_text()), {"job_id": job_id(job)})
        self.assertNotIn("code-sessions", str(self.site.folder(job)))  # outside the Job's mount

        code_sessions.bind_job(  # the same Job again (a submit's retry) binds fine
            self.site.jobs, session_id, plan_id=job["plan_id"], sha256=sha256,
            job_id=job_id(job), max_turns=4, idle_s=60,
        )
        with self.assertRaises(KhaiError) as raised:  # other bounds never bind
            code_sessions.bind_job(
                self.site.jobs, session_id, plan_id=job["plan_id"], sha256=sha256,
                job_id=job_id(job), max_turns=8, idle_s=60,
            )
        self.assertEqual(raised.exception.code, "code_session_mismatch")

    def test_a_code_job_runs_in_its_own_sandboxed_container(self):
        job = request("run_code", key="5" * 64)
        self.site.stage(job, {})
        self.site.submit(job)
        (spec,) = [
            handle for handle in self.controller.projects if ".code-" in handle.key.project_id
        ]
        container = self.controller.projects[spec].spec.container
        self.assertEqual(container.docker_options["network_mode"], "none")
        self.assertIs(container.docker_options["read_only"], True)
        self.assertEqual(container.resources.memory_bytes, 16384 * 1024 * 1024)
        self.assertEqual((container.resources.gpu_devices, container.credentials), ((), ()))
        # the Job's folder writable; its staged inputs — the approved workspace — read-only inside it
        self.assertEqual(
            [(mount.source, mount.read_only) for mount in container.mounts],
            [
                (str(self.site.folder(job)), False),
                (str(self.site.folder(job) / INPUTS_DIR), True),
            ],
        )
        self.assertEqual(self.controller.projects[spec].spec.execution_budget_seconds, 1800.0)
        (ran,) = [j for j in self.controller.jobs.values() if j.spec.key.execution.job_id == job_id(job)]
        self.assertEqual(ran.spec.container.credentials, ())

    def test_a_code_jobs_inputs_are_private_copies_not_cache_links(self):
        """A ``run_code`` Job's inputs are staged as its own files — never the cache's inode —
        so the workspace the sandbox mounts read-only is the bytes it was approved on; a normal
        Job's inputs stay hard links."""
        source = self.directory / "object"
        source.write_bytes(b"workspace")
        job = request("run_code", key="b" * 64)
        self.site.stage(job, {sha256(b"workspace"): source})
        staged = self.site.folder(job) / INPUTS_DIR / sha256(b"workspace")
        self.assertEqual(staged.read_bytes(), b"workspace")
        self.assertNotEqual(staged.stat().st_ino, source.stat().st_ino)

        ordinary = request("snapshot", location=str(self.data / "pas" / "proxy"))
        self.site.stage(ordinary, {sha256(b"workspace"): source})
        kept = self.site.folder(ordinary) / INPUTS_DIR / sha256(b"workspace")
        self.assertEqual(kept.stat().st_ino, source.stat().st_ino)  # still the cache's inode

    def test_a_code_jobs_staged_input_is_verified_on_every_stage(self):
        """Each ``stage`` re-verifies what is there: staged bytes that drifted, a source whose
        bytes moved on, and a leftover partial file all refuse or are replaced — a retried stage
        never keeps drift."""
        source = self.directory / "object"
        source.write_bytes(b"workspace")
        job = request("run_code", key="c" * 64)
        self.site.stage(job, {sha256(b"workspace"): source})
        staged = self.site.folder(job) / INPUTS_DIR / sha256(b"workspace")

        staged.write_bytes(b"drifted")  # the staged file no longer digests to its name
        with self.assertRaises(ConflictError) as raised:
            self.site.stage(job, {sha256(b"workspace"): source})
        self.assertEqual(raised.exception.code, "code_input_changed")

        staged.unlink()
        source.write_bytes(b"changed source")  # the source's bytes moved on after publication
        with self.assertRaises(ConflictError) as raised:
            self.site.stage(job, {sha256(b"workspace"): source})
        self.assertEqual(raised.exception.code, "code_input_changed")

        staged.with_name(f"{staged.name}.tmp").write_bytes(b"leftover")  # a partial earlier stage
        source.write_bytes(b"workspace")
        self.site.stage(job, {sha256(b"workspace"): source})
        self.assertEqual(staged.read_bytes(), b"workspace")

    def test_a_code_jobs_inputs_must_be_regular_files(self):
        object_ = self.directory / "object"
        object_.write_bytes(b"workspace")
        linked = self.directory / "link"
        linked.symlink_to(object_)
        pipe = self.directory / "pipe"
        os.mkfifo(pipe)
        for index, source in enumerate((linked, pipe)):
            job = request("run_code", key=f"{index + 1}" * 64)
            with self.assertRaises(ValidationError, msg=source) as raised:
                self.site.stage(job, {sha256(b"workspace"): source})
            self.assertEqual(raised.exception.code, "code_input_not_regular")

    def gpu_site(self, devices=(1, 3)):
        """A site whose sandbox policy allows one GPU and whose plan allocates ``devices``."""
        defaults = load_cv_defaults({"code": {"sandbox": {"gpus": 1}}})
        return replace(self.site, context=CvContext(None, defaults=defaults), gpu_devices=devices)

    def code_container(self, site, key="7" * 64, **options):
        """The container spec of a submitted ``run_code`` Job whose request carries ``options``."""
        job = request("run_code", key=key, **options)
        site.stage(job, {})
        site.submit(job)
        (handle,) = [h for h in self.controller.projects if ".code-" in h.key.project_id]
        return self.controller.projects[handle]

    def test_a_cpu_sandbox_keeps_every_gpu_out(self):
        project = self.code_container(self.site)
        container = project.spec.container
        environment = container.environment
        self.assertEqual(container.resources.gpu_devices, ())
        self.assertEqual(environment["NVIDIA_VISIBLE_DEVICES"], "void")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "")
        # the read-only root leaves no writable scratch: libraries write inside the mounted job folder
        self.assertEqual(environment["TMPDIR"], container.mounts[0].target)
        self.assertEqual(environment["HOME"], container.mounts[0].target)
        self.assertTrue(container.docker_options["read_only"])

    def test_a_gpu_request_pins_one_of_the_plans_devices(self):
        site = self.gpu_site()
        project = self.code_container(site, request={"resources": {"gpu": 1}})
        container = project.spec.container
        # the first of the plan's gpu_devices, never "all"; the container numbers it 0
        self.assertEqual(container.resources.gpu_devices, ("1",))
        self.assertEqual(container.environment["CUDA_VISIBLE_DEVICES"], "0")
        self.assertNotIn("NVIDIA_VISIBLE_DEVICES", container.environment)
        self.assertEqual(container.environment["TMPDIR"], container.mounts[0].target)
        self.assertEqual(container.environment["HOME"], container.mounts[0].target)
        self.assertTrue(container.docker_options["read_only"])

    def test_a_cuda_request_auto_selects_the_gpu(self):
        site = self.gpu_site()
        project = self.code_container(site, request={"resources": {"requires_cuda": True}})
        self.assertEqual(project.spec.container.resources.gpu_devices, ("1",))
        self.assertEqual(project.spec.container.environment["CUDA_VISIBLE_DEVICES"], "0")

    def test_a_requests_own_memory_and_time_stay_below_the_policy(self):
        site = self.gpu_site()
        project = self.code_container(site, request={"resources": {"memory_mb": 512, "time_s": 60}})
        self.assertEqual(project.spec.container.resources.memory_bytes, 512 * 1024 * 1024)
        self.assertEqual(project.spec.execution_budget_seconds, 60.0)

    def test_the_default_request_caps_the_policy_at_the_plans_devices(self):
        project = self.code_container(self.gpu_site())
        container = project.spec.container
        # policy gpus 1 of the plan's (1, 3): the first, never "all" nor a host index it did not name
        self.assertEqual(container.resources.gpu_devices, ("1",))
        self.assertEqual(container.environment["CUDA_VISIBLE_DEVICES"], "0")

    def test_a_gpu_request_the_policy_or_the_plan_does_not_allow_is_refused(self):
        job = request("run_code", key="8" * 64, request={"resources": {"gpu": 1}})
        self.site.stage(job, {})  # policy gpus 0
        with self.assertRaises(ValidationError) as raised:
            self.site.submit(job)
        self.assertEqual(raised.exception.code, "code_gpu_denied")

        site = self.gpu_site(devices=None)  # the plan pins no GPU; "all" is never substituted
        unallocated = request("run_code", key="9" * 64, request={"resources": {"requires_cuda": True}})
        site.stage(unallocated, {})
        with self.assertRaises(ValidationError) as raised:
            site.submit(unallocated)
        self.assertEqual(raised.exception.code, "code_gpu_denied")

    def test_resources_above_the_policy_or_contradictory_are_refused(self):
        site = self.gpu_site()
        for options, error in (
            ({"resources": {"memory_mb": 16385}}, "code_resources_above_policy"),
            ({"resources": {"time_s": 3600}}, "code_resources_above_policy"),
            ({"resources": {"gpu": True}}, "invalid_arguments"),
            ({"resources": {"gpu": 0, "requires_cuda": True}}, "invalid_arguments"),
        ):
            job = request("run_code", key="a" * 64, request=options)
            site.stage(job, {})
            with self.assertRaises(ValidationError, msg=options) as raised:
                site.submit(job)
            self.assertEqual(raised.exception.code, error)

    def test_a_worker_that_moves_objects_runs_no_code(self):
        self.unshare()
        site = self.transfers_site()
        job = request("run_code", key="6" * 64)
        site.stage(job, {})
        with self.assertRaises(ValidationError) as raised:
            site.submit(job)
        self.assertEqual(raised.exception.code, "sandbox_needs_shared_folders")


class SeveralWorkersTests(ComputeBackendTestCase):
    """A site of two labelled workers: the pytorch image on the training machine, the data image on
    the device (``placement``). Each opens its own images, a Job runs where its image is placed, and an
    output of one worker reaches a Job on the other straight from the store, never through the gateway."""

    TRAIN, DEVICE = "trainer", "device"

    def setUp(self):
        super().setUp()
        self.controller.plugins = {
            "t-train": FakeWorker(worker_id=self.TRAIN, target="t-train"),
            "t-device": FakeWorker(worker_id=self.DEVICE, target="t-device"),
        }
        self.controller.data_dirs = {target: self.directory / f"worker-{target}"
                                     for target in self.controller.plugins}
        workers = (placement.Worker(self.TRAIN, {"role": "train"}),
                   placement.Worker(self.DEVICE, {"device": "dgx-h100"}))
        self.execution = replace(
            self.execution,
            operation_images={},
            workers=workers,
            placement={"pytorch": {"role": "train"}, "data_services": {"device": "dgx-h100"}},
        )
        self.site = self.make_site(self.compute)

    def unshare(self):
        """Neither worker sees the site's folders: each runs on another machine."""
        for worker in self.controller.plugins.values():
            worker.answers = {str(folder): "mount_source_not_allowed" for folder in self.folders()}

    def opened(self):
        """``(target, image key)`` of every container Project prepared."""
        return sorted((handle.key.target_id, handle.key.project_id.split(".")[1])
                      for handle in self.controller.projects)

    def test_each_worker_opens_only_the_images_placed_on_it(self):
        self.site.open("plan-a", "r1")
        self.assertEqual(self.opened(), [("t-device", "data_services"), ("t-train", "pytorch")])

    def test_each_worker_is_checked_for_its_own_images(self):
        checked = self.site.preflight("plan-a", "r1")
        self.assertEqual(sorted(checked["workers"]), [self.DEVICE, self.TRAIN])
        asked = {
            target: sorted(spec.container.image for spec in worker.readiness_asked)
            for target, worker in self.controller.plugins.items()
        }
        self.assertEqual(asked, {"t-device": [DATA_SERVICES], "t-train": [PYTORCH]})

    def test_a_job_runs_on_the_worker_its_image_is_placed_on_and_stays_there(self):
        train, analyze = request("train", key="1" * 64), request("analyze", key="2" * 64)
        placed = {}
        for job in (train, analyze):
            self.site.stage(job, {})
            placed[job["step_id"]] = self.site.submit(job)
        targets = {job.spec.key.execution.job_id: job.spec.key.target_id
                   for job in self.controller.jobs.values()}
        self.assertEqual((targets[job_id(train)], targets[job_id(analyze)]), ("t-train", "t-device"))
        self.assertEqual(
            placed,
            {
                "planning.train": {"worker": self.TRAIN, "image": PYTORCH},
                "planning.analyze": {"worker": self.DEVICE, "image": DATA_SERVICES},
            },
        )
        self.assertEqual(placement.kept(self.site.folder(analyze)), self.DEVICE)
        self.assertEqual(self.site.status(analyze).state, JobState.SUCCEEDED)

    def test_an_output_of_one_worker_reaches_a_job_on_the_other_straight_from_the_store(self):
        self.unshare()
        execution = replace(self.execution, transfers_url=self.TRANSFERS)
        site = self.make_site(self.make_compute(self.uploads, self.downloads), execution)
        self.controller.extra_outputs = 1
        train = request("train", key="1" * 64)
        site.stage(train, {})
        with mock.patch.object(files, "SMALL_OUTPUT_BYTES", 4):
            site.submit(train)
            self.assertEqual(site.status(train).state, JobState.SUCCEEDED)
        record = json.loads((site.outputs(train) / "published.json").read_text())["files"]["objects/0000"]
        cache = site.providers.artifacts
        cache.put_remote(record, "file")
        uploaded_before = list(self.uploaded)
        analyze = request("analyze", key="2" * 64)
        analyze["inputs"] = [{"sha256": record["sha256"], "schema": "file"}]
        site.stage(analyze, {record["sha256"]: cache.remote(record["sha256"])})
        site.submit(analyze)
        self.assertEqual(site.status(analyze).state, JobState.SUCCEEDED)
        device = self.directory / "worker-t-device" / "khai" / "inputs" / record["sha256"]
        self.assertEqual(device.read_bytes(), b"object 0")  # joined on the device from the store
        self.assertFalse(
            any(record["parts"][0]["url"] == url for url in self.uploaded[len(uploaded_before):]))
        self.assertIsNotNone(cache.remote(record["sha256"]))  # the gateway never fetched it

    def test_a_published_output_a_worker_sharing_the_folders_reads_is_brought_to_the_gateway_once(self):
        content = b"a published checkpoint"
        record = {"sha256": sha256(content), "size": len(content), "parts": [
            {"url": f"{self.TRANSFERS}jobs/x/publish/a", "sha256": sha256(content[:10]), "size": 10},
            {"url": f"{self.TRANSFERS}jobs/x/publish/b", "sha256": sha256(content[10:]),
             "size": len(content) - 10},
        ]}
        self.bucket.update({record["parts"][0]["url"]: content[:10], record["parts"][1]["url"]: content[10:]})
        site = self.make_site(self.make_compute(self.uploads, self.downloads))
        site.providers.artifacts.put_remote(record, "file")
        job = {**request("analyze", key="3" * 64), "inputs": [{"sha256": record["sha256"], "schema": "file"}]}
        site.stage(job, {record["sha256"]: site.providers.artifacts.remote(record["sha256"])})
        site.submit(job)
        self.assertEqual(site.status(job).state, JobState.SUCCEEDED)
        self.assertEqual((site.folder(job) / "inputs" / record["sha256"]).read_bytes(), content)
        self.assertIsNone(site.providers.artifacts.remote(record["sha256"]))  # held here now

    def test_with_shared_folders_an_output_of_one_worker_is_read_in_place_by_the_other(self):
        train = request("train", key="1" * 64)
        self.site.stage(train, {})
        self.site.submit(train)
        self.assertEqual(self.site.status(train).state, JobState.SUCCEEDED)
        weights = self.directory / "weights"
        weights.write_bytes(b"weights")
        analyze = request("analyze", key="2" * 64)
        analyze["inputs"] = [{"sha256": sha256(b"weights"), "schema": "file"}]
        self.site.stage(analyze, {sha256(b"weights"): weights})
        self.site.submit(analyze)
        self.assertEqual(self.site.status(analyze).state, JobState.SUCCEEDED)
        self.assertEqual(self.uploaded, [])  # nothing moved through the store
        staged = self.site.folder(analyze) / "inputs" / sha256(b"weights")
        self.assertEqual(os.stat(staged).st_ino, os.stat(weights).st_ino)  # a link, not a copy

    def test_of_two_workers_with_the_image_the_one_holding_the_inputs_wins(self):
        execution = replace(self.execution, placement={})
        both = (self.TRAIN, self.DEVICE)
        held = {self.TRAIN: {}, self.DEVICE: {"c" * 64: 10}}
        job = {**request("train"), "inputs": [{"sha256": "c" * 64, "schema": "file"}]}
        self.assertEqual(placement.workers_of(execution, "pytorch"), both)
        self.assertEqual(placement.choose(execution, job, "pytorch", held.get), self.DEVICE)
        self.assertEqual(placement.choose(execution, request("decide"), "pytorch", held.get), self.TRAIN)
        self.assertEqual(placement.choose(execution, request("train"), "pytorch", held.get), self.TRAIN)

    def test_a_placement_no_worker_can_serve_is_refused_at_load(self):
        section = {"images": {"pytorch": PYTORCH}, "default_image": "pytorch",
                   "workers": [{"id": "a", "labels": {"gpu": "a100"}}],
                   "placement": {"pytorch": {"gpu": "h100"}}}
        with self.assertRaises(ValidationError) as raised:
            placement.site_workers(section)
        self.assertEqual(list(raised.exception.info.details["images"]), ["pytorch"])
        for broken in ({**section, "worker_id": "a"}, {**section, "workers": [section["workers"][0]] * 2},
                       {**section, "placement": {"ghost": {}}}):
            with self.assertRaises(ValidationError):
                placement.site_workers(broken)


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

    def _receipt(self):
        """The one Job receipt (submission record) of the run so far."""
        (path,) = Path(self.workspace.work).rglob("*.json")
        return path

    def test_a_jobs_receipt_keeps_its_gpu_seconds_and_the_time_the_budget_counts_once_for_all_its_gpus(self):
        self.controller.usage = {"gpu_seconds": 100.0, "wall_seconds": 12.5}  # 12.5 s on 8 GPUs
        request_, _ = self.client.request(self.submission, Job(PAYLOAD))
        self.client.run(self.submission, Job(PAYLOAD))
        usage = json.loads(self._receipt().read_text())["usage"]
        self.assertEqual(usage, {"gpu_s": 100.0, "execution_s": 12.5})
        run_id = request_["run_id"]
        self.assertEqual(job_usage(self.workspace.work, run_id), {"planning.probe": 100.0})
        self.assertEqual(job_execution(self.workspace.work, run_id), {"planning.probe": 12.5})

    def test_a_job_without_a_gpu_or_that_failed_counts_no_budget_time(self):
        self.controller.usage = {"gpu_seconds": 0.0, "wall_seconds": 5.0}
        self.client.run(self.submission, Job(PAYLOAD))
        usage = json.loads(self._receipt().read_text())["usage"]
        self.assertEqual(usage, {"gpu_s": 0.0, "execution_s": 0.0})
        self.controller.outcome = "fail"
        failing = Submission(OperationScope("plan-b", 1, "default", Stage.PLANNING), "planning.probe")
        request_, _ = self.client.request(failing, Job(PAYLOAD))
        with self.assertRaises(OperationFailed):
            self.client.run(failing, Job(PAYLOAD))
        self.assertEqual(job_execution(self.workspace.work, request_["run_id"]), {"planning.probe": 0.0})

    def test_a_step_with_a_receipt_written_before_the_budget_time_was_kept_has_unknown_budget_time(self):
        self.controller.usage = {"gpu_seconds": 100.0, "wall_seconds": 12.5}
        request_, _ = self.client.request(self.submission, Job(PAYLOAD))
        self.client.run(self.submission, Job(PAYLOAD))
        path = self._receipt()
        path.write_text(json.dumps({**json.loads(path.read_text()), "usage": {"gpu_s": 100.0}}))
        run_id = request_["run_id"]
        self.assertEqual(job_usage(self.workspace.work, run_id), {"planning.probe": 100.0})
        self.assertEqual(job_execution(self.workspace.work, run_id), {"planning.probe": None})

    def test_a_jobs_submission_and_end_are_logged_with_its_command_image_and_arguments(self):
        bundle = self.workspace.artifacts.put_json({"rows": 3})
        request_, _ = self.client.request(self.submission, Job(PAYLOAD, (bundle,)))
        with self.assertLogs("khai.harness.cv", "INFO") as logs:
            self.client.run(self.submission, Job(PAYLOAD, (bundle,)))
        events = {record.getMessage(): record for record in logs.records}
        submitted, finished = events["job.submitted"].khai_event_fields, events["job.finished"]
        name = job_id(request_)
        self.assertEqual(
            (submitted["job_id"], submitted["step"], submitted["operation"]),
            (name, "planning.probe", "probe"),
        )
        self.assertEqual((submitted["image"], submitted["digest"]), (DATA_SERVICES, "sha256:" + "b" * 64))
        self.assertTrue(submitted["command"].startswith("khai-op run --job "), submitted["command"])
        self.assertIn(f"/{name}/job.json", submitted["command"])
        self.assertEqual(submitted["folder"], str(self.directory / "compute" / "jobs" / name))
        self.assertEqual((submitted["inputs"], submitted["arguments"]["options"]), (1, PAYLOAD["options"]))
        self.assertEqual(finished.levelname, "INFO")
        fields = finished.khai_event_fields
        self.assertEqual(
            (fields["job_id"], fields["state"], fields["gpu_seconds"]), (name, "succeeded", 12.5)
        )
        self.assertNotIn("error", fields)

    def test_a_failed_jobs_end_is_logged_as_a_warning_with_its_error(self):
        self.controller.outcome = "fail"
        with (
            self.assertLogs("khai.harness.cv.runner.job_client", "INFO") as logs,
            self.assertRaises(OperationFailed),
        ):
            self.client.run(self.submission, Job(PAYLOAD))
        (finished,) = [record for record in logs.records if record.getMessage() == "job.finished"]
        self.assertEqual((finished.levelname, finished.khai_event_fields["state"]), ("WARNING", "failed"))
        self.assertIn("Traceback: boom", finished.khai_event_fields["error"])

    def test_a_collected_job_whose_folder_the_sweep_removed_answers_from_its_record(self):
        bundle = self.workspace.artifacts.put_json({"rows": 3})
        request_, _ = self.client.request(self.submission, Job(PAYLOAD, (bundle,)))
        first = self.client.run(self.submission, Job(PAYLOAD, (bundle,)))
        folder = self.directory / "compute" / "jobs" / job_id(request_)
        self.assertTrue((folder / COLLECTED_FILE).is_file())
        shutil.rmtree(folder)  # the retention sweep removes a collected Job's folder
        submitted = self.submitted()
        again = self.client.run(self.submission, Job(PAYLOAD, (bundle,)))
        self.assertEqual((again.result, again.files), (first.result, first.files))
        self.assertEqual(again.document(self.workspace.artifacts), {"reachable": True})
        self.assertEqual(self.submitted(), submitted)  # nothing is submitted again

    def test_a_collected_job_the_cache_lost_an_output_of_reruns_instead_of_reusing(self):
        bundle = self.workspace.artifacts.put_json({"rows": 3})
        request_, _ = self.client.request(self.submission, Job(PAYLOAD, (bundle,)))
        first = self.client.run(self.submission, Job(PAYLOAD, (bundle,)))
        folder = self.directory / "compute" / "jobs" / job_id(request_)
        (self.workspace.artifacts.root / first.files[RESULT_FILE]["sha256"]).unlink()
        shutil.rmtree(folder)
        with self.assertRaises(FileNotFoundError):  # the recorded outcome is unusable: today's path
            self.client.run(self.submission, Job(PAYLOAD, (bundle,)))

    def test_a_collected_jobs_record_keeps_its_outcome_before_the_sweep_marker_is_set(self):
        request_, _ = self.client.request(self.submission, Job(PAYLOAD))
        marker = self.directory / "compute" / "jobs" / job_id(request_) / COLLECTED_FILE
        original, checked = Path.touch, []

        def collecting(path, *args, **kwargs):
            if path == marker:
                checked.append("collected" in json.loads(self._receipt().read_text()))
            return original(path, *args, **kwargs)

        with mock.patch.object(Path, "touch", collecting):
            outcome = self.client.run(self.submission, Job(PAYLOAD))
        self.assertEqual(checked, [True])
        self.assertEqual(json.loads(self._receipt().read_text())["collected"], outcome.files)


class RegisteredReplayTests(ComputeBackendTestCase):
    """``khai.harness.cv.site.replay.RegisteredReplay`` — a locked evaluation turn rerun as one
    fresh ``run_code`` Job on the real site and client, over this fake controller."""

    def _bundle(self):
        doc = {
            "schema": "khai.code-bundle.v1",
            "files": {
                "work.py": (
                    "class Work:\n"
                    "    def run(self, inputs, outputs):\n"
                    "        return {}\n"
                    "    def run_variant(self, inputs, variant_dir, settings):\n"
                    "        return {}\n"
                )
            },
            "entry": "work:Work",
            "purpose": "analysis",
            "lineage": {"author": "agent", "reason": "replay"},
        }
        folder = self.directory / "bundles"
        folder.mkdir(exist_ok=True)
        (folder / f"{bundle_digest(doc)}.json").write_bytes(canonical_json(doc).encode())
        return bundle_digest(doc), folder

    def _request(self, bundle_sha, features_sha, variants=None, time_s=60, **extra):
        return {
            "schema_version": 1,
            "resources": {"gpu": 0, "time_s": time_s},
            "input": {"features.json": {"sha256": features_sha, "schema": "dataset-file"}},
            "bundle": {"sha256": bundle_sha, "schema": "khai.code-bundle.v1"},
            **({"variants": variants} if variants is not None else {}),
            **extra,
        }

    def _features(self):
        return self.site.providers.artifacts.put_json([1, 0, 1], "dataset-file")

    def _replay(self, bundle_dir, image=PYTORCH_DIGEST, control=None):
        return RegisteredReplay(self.site, "plan-a", 1, bundle_dir, f"sha256:{image}", control)

    def test_registered_evaluation_from_study_to_verified_score(self):
        """The service selects a real trial; the controller simulates only the worker."""
        self._registered_evaluation(interrupt=False)

    def test_a_host_crash_after_collection_does_not_submit_another_job(self):
        """Recover the worker's durable output, not an unconfirmed or guessed result."""
        self._registered_evaluation(interrupt=True)

    def _registered_evaluation(self, *, interrupt):
        harness, data, _, sid, _ = _blind(self.directory)
        service = harness.service
        features = self._features()
        self.controller.predictions = [1, 1, 2]
        evaluator = service.registered_evaluator(
            self.site, sid, 3, dataset_key=data.dataset_key,
            workspace_sha256=data.workspace_sha256, features_sha256=features["sha256"],
            image="sha256:" + PYTORCH_DIGEST, time_s=10, classes=data.classes,
            baseline=data.baseline, labels_sha256=data.labels_sha256, labels=data.labels,
        )
        preview = evaluator.preview(sid, 3)
        pin = preview["digest"]
        evaluator.lock("approve", sid, 3, pin)
        if interrupt:
            with mock.patch.object(service._state.store, "record_replay", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    evaluator.replay("submit", sid, pin)
            self.assertIsNone(evaluator.status(sid)["replay"]["receipt"])
            with mock.patch.object(OperationClient, "run", side_effect=AssertionError):
                replay = evaluator.recover_replay("recover", sid, pin)
                self.assertEqual(evaluator.recover_replay("recover", sid, pin), replay)
        else:
            replay = evaluator.replay("submit", sid, pin)
        self.assertEqual(evaluator.replay("submit", sid, pin), replay)
        data.labels.assert_not_called()
        job = replay["receipt"]["worker_job"]
        self.assertEqual(self.submitted(), [job["job_id"]])
        self.assertEqual(job["revision"], preview["preview"]["registered_revision"])
        self.assertEqual(job["plan_id"], preview["preview"]["plan_id"])
        self.assertEqual(evaluator.score("score", sid, pin)["correct"], 3)
        data.labels.assert_called_once()
        self.assertEqual(evaluator.status(sid)["replay"], replay)

    def test_a_registered_replay_reruns_the_locked_request_as_one_fresh_job(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        replay = self._replay(bundle_dir)

        report = replay("d" * 64, self._request(bundle_sha, features["sha256"]))

        self.assertEqual(report["bundle"], bundle_sha)
        self.assertEqual(report["execution"]["image"], "sha256:" + PYTORCH_DIGEST)
        self.assertIn("predictions.json", report["files"])
        workspace = self.site.providers.artifacts.read_json(report["workspace"])
        self.assertEqual(workspace["bundle"], bundle_sha)
        self.assertEqual(workspace["execution"], report["execution"])
        job = report["worker_job"]
        run_id = "replay-" + hashlib.sha256(
            canonical_json({"replay": "d" * 64}).encode()
        ).hexdigest()
        self.assertEqual(
            (job["plan_id"], job["revision"], job["run_id"]),
            ("plan-a", 1, run_id),
        )
        self.assertNotIn("d" * 64, job["run_id"])  # the lock digest never names the run
        self.assertEqual([job["job_id"]], self.submitted())
        (wire,) = self.controller.mounted_requests
        self.assertEqual(
            (wire["stage"], wire["project_id"], wire["run_id"]),
            ("run", job["project_id"], job["run_id"]),
        )
        self.assertNotIn("sealed_grant", wire["payload"])
        options = wire["payload"]["options"]
        self.assertEqual(options["component"], "khai.code.run")
        self.assertEqual(options["request"]["resources"], {"gpu": 0, "time_s": 60})
        self.assertNotIn("interactive", options["request"])
        self.assertEqual(
            {ref["sha256"] for ref in wire["inputs"]},
            {bundle_sha, features["sha256"]},
        )

    def test_a_locked_turn_reruns_under_its_own_variant_name(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        replay = self._replay(bundle_dir)

        report = replay(
            "d" * 64, self._request(bundle_sha, features["sha256"], variants=[{"n": 2}])
        )

        self.assertIn("variant-0/predictions.json", report["files"])
        (wire,) = self.controller.mounted_requests
        self.assertEqual(wire["payload"]["options"]["request"]["variants"], [{"n": 2}])

    def test_a_malformed_or_drifted_request_never_submits(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        replay = self._replay(bundle_dir)
        lock = "d" * 64
        good = self._request(bundle_sha, features["sha256"])
        for bad in (
            {**good, "schema_version": 2},
            {**good, "schema_version": True},
            {**good, "schema_version": 1.0},
            {**good, "variants": None},
            {**good, "interactive": {"max_turns": 2, "idle_s": 1, "session_id": "a" * 32}},
            {**good, "bundle": {**good["bundle"], "uri": "file:///x"}},
            {**good, "resources": {"gpu": True, "time_s": 60}},
            {**good, "resources": {"gpu": 1, "time_s": 60}},
            {**good, "variants": [{}, {}]},
            {**good, "lock": "x"},
            self._request(bundle_sha.upper(), features["sha256"]),
        ):
            with self.assertRaises(ValidationError):
                replay(lock, bad)
        (bundle_dir / f"{bundle_sha}.json").write_bytes(b"{}")  # the file drifted
        with self.assertRaises(ValidationError):
            replay(lock, good)
        with self.assertRaises(ValidationError):  # no bundle file at all
            replay(lock, self._request("0" * 64, features["sha256"]))
        self.assertEqual(self.submitted(), [])

    def test_a_replay_pinned_to_another_image_never_submits(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        replay = self._replay(bundle_dir, image="c" * 64)
        with self.assertRaises(OperationFailed):
            replay("d" * 64, self._request(bundle_sha, features["sha256"]))
        self.assertEqual(self.submitted(), [])

    def test_a_report_or_manifest_the_job_did_not_publish_is_refused(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        cache = self.site.providers.artifacts
        # a file held by the cache but never among this Job's published outputs
        unrelated = cache.put_json([9], "dataset-file")
        self.controller.run_code_mutate_report = lambda doc: doc["files"].__setitem__(
            "predictions.json",
            {"uri": "file:///x", "sha256": unrelated["sha256"], "schema": "dataset-file"},
        )
        replay = self._replay(bundle_dir)
        with self.assertRaises(OperationFailed):
            replay("d" * 64, self._request(bundle_sha, features["sha256"]))
        self.controller.run_code_mutate_report = None

    def test_a_workspace_manifest_disagreeing_with_the_report_is_refused(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        self.controller.run_code_mutate_workspace = lambda doc: doc["execution"].__setitem__(
            "execution_key", "0" * 64
        )
        replay = self._replay(bundle_dir)
        with self.assertRaises(OperationFailed):
            replay("d" * 64, self._request(bundle_sha, features["sha256"]))
        self.controller.run_code_mutate_workspace = None
        self.controller.run_code_mutate_workspace = lambda doc: doc.__setitem__(
            "schema", "json"
        )  # a manifest that is no khai.code-files.v1
        with self.assertRaises(OperationFailed):
            replay("e" * 64, self._request(bundle_sha, features["sha256"]))
        self.controller.run_code_mutate_workspace = None

    def test_a_report_naming_another_image_is_refused(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        self.controller.run_code_mutate_report = lambda doc: doc["execution"].__setitem__(
            "image", "sha256:" + "c" * 64
        )
        replay = self._replay(bundle_dir)
        with self.assertRaises(OperationFailed):
            replay("d" * 64, self._request(bundle_sha, features["sha256"]))
        self.controller.run_code_mutate_report = None

    def test_a_cancel_before_submit_and_a_timeout_propagate(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        with self.assertRaises(RunCancelled):
            self._replay(bundle_dir, control=SessionCancel(lambda: True))(
                "d" * 64, self._request(bundle_sha, features["sha256"])
            )
        self.assertEqual(self.submitted(), [])
        self.controller.hold = True  # the Job never ends: its own time_s ends the wait
        with self.assertRaises(OperationFailed):
            self._replay(bundle_dir)(
                "d" * 64, self._request(bundle_sha, features["sha256"], time_s=1)
            )

    def test_a_lock_whose_job_already_ran_is_never_rerun(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        replay = self._replay(bundle_dir)
        report = replay("d" * 64, self._request(bundle_sha, features["sha256"]))
        with self.assertRaises(OperationFailed):  # the submission record exists
            replay("d" * 64, self._request(bundle_sha, features["sha256"]))
        self.assertEqual(len(self.submitted()), 1)
        # records gone but the Job folder left: still no blind second run
        work = Path(self.site.providers.work)
        for record in (work / report["worker_job"]["run_id"] / "operations").glob("*.json"):
            record.unlink()
        with self.assertRaises(OperationFailed):
            replay("d" * 64, self._request(bundle_sha, features["sha256"]))
        self.assertEqual(len(self.submitted()), 1)

    def test_a_recover_reads_only_the_collected_outcome(self):
        bundle_sha, bundle_dir = self._bundle()
        features = self._features()
        request = self._request(bundle_sha, features["sha256"])
        replay = self._replay(bundle_dir)
        with mock.patch.object(OperationClient, "run", side_effect=AssertionError):
            with self.assertRaises(OperationFailed):  # no record, no run
                replay.recover("d" * 64, request)
        self.assertEqual(self.submitted(), [])
        report = replay("d" * 64, request)
        with mock.patch.object(OperationClient, "run", side_effect=AssertionError):
            recovered = replay.recover("d" * 64, request)
        self.assertEqual(recovered, report)
        self.assertEqual(len(self.submitted()), 1)
        with mock.patch.object(OperationClient, "run", side_effect=AssertionError):
            with self.assertRaises(OperationFailed):  # a token that never ran has no record
                replay.recover("e" * 64, request)
            # a collected output left the cache: the outcome is not verifiable anymore
            objects = Path(self.site.providers.artifacts.root)
            (objects / report["files"]["predictions.json"]["sha256"]).unlink()
            with self.assertRaises(OperationFailed):
                replay.recover("d" * 64, request)
        self.assertEqual(len(self.submitted()), 1)

    def test_read_artifact_reads_held_bytes_bounded_and_nothing_else(self):
        _, bundle_dir = self._bundle()
        features = self._features()
        replay = self._replay(bundle_dir)
        data = canonical_json([1, 0, 1]).encode()
        self.assertEqual(replay.read_artifact(features["sha256"], 4), data[:4])
        self.assertEqual(replay.read_artifact(features["sha256"], 0), b"")
        self.assertEqual(replay.read_artifact(features["sha256"], 64), data)
        with self.assertRaises(OperationFailed):
            replay.read_artifact("0" * 64, 8)
        for bad in ("Z" * 64, "d" * 63):
            with self.assertRaises(ValidationError):
                replay.read_artifact(bad, 8)
        for limit in (-1, True, 4.0):
            with self.assertRaises(ValidationError):
                replay.read_artifact(features["sha256"], limit)


class KeptOffersTests(ComputeBackendTestCase):
    """``ExecutionSite.offers``: the offers are read in one place and kept once the describe store
    lacks no document of a configured image."""

    def loads(self):
        return mock.patch.object(DescribeStore, "load", autospec=True, side_effect=DescribeStore.load)

    def test_status_and_cancel_read_no_store_once_the_offers_are_kept_and_copies_share_them(self):
        self.site.submit(request())
        with self.loads() as loaded:
            self.assertEqual(self.site.status(request()).state, JobState.SUCCEEDED)
            self.site.cancel(request())
            replace(self.site, gpus=1).status(request())
            self.site.client(self.site.providers)
        self.assertEqual(loaded.call_count, 0)
        self.assertIs(replace(self.site, gpus=1).kept, self.site.kept)
        self.assertEqual(self.site.offers().undescribed, ())

    def test_a_new_site_reads_the_store_once_then_keeps(self):
        self.site.submit(request())
        site = self.make_site(self.compute)
        with self.loads() as loaded:
            site.status(request())
            first = loaded.call_count
            site.status(request())
        self.assertGreater(first, 0)
        self.assertEqual(loaded.call_count, first)

    def test_a_site_given_its_offers_reads_no_store(self):
        given = Offers.configured(self.execution)
        site = ExecutionSite(
            CvContext(None),
            self.directory,
            self.compute,
            self.execution,
            self.make_paths(),
            kept=KeptOffers(given),
        )
        shutil.rmtree(self.execution.root / "state" / "describe")
        with self.loads() as loaded:
            self.assertIs(site.offers(), given)
            site.submit(request())
            self.assertEqual(site.status(request()).state, JobState.SUCCEEDED)
            self.assertEqual(site.fetch_describes_for_planning(), [])
        self.assertEqual(loaded.call_count, 0)
        self.assertEqual(self.describe_jobs(), [])

    def test_while_a_document_is_lacking_each_call_fetches_again_and_nothing_is_kept(self):
        execution = replace(self.execution, root=self.directory / "fresh")
        site = self.make_site(self.compute, execution)
        self.controller.undescribable = {PYTORCH_DIGEST}
        for _ in range(2):
            found = site.offers("plan-a", "r1")
            self.assertEqual(found.undescribed, ("pytorch",))
            self.assertIsNone(site.kept.offers)
        without_plan = len(self.controller.calls)
        self.assertEqual(site.offers().undescribed, ("pytorch",))  # no plan Project: nothing fetched
        self.assertEqual(len(self.controller.calls), without_plan)
        self.controller.undescribable = set()
        self.assertEqual(site.offers("plan-a", "r2").undescribed, ())
        self.assertIsNotNone(site.kept.offers)
        self.assertIs(site.offers(), site.kept.offers)

    def test_a_fetched_document_of_another_contract_is_refused_and_not_stored(self):
        execution = replace(self.execution, root=self.directory / "fresh")
        site = self.make_site(self.compute, execution)
        documents = describe_documents()
        other_major = int(str(HOST.container_contract).split(".", maxsplit=1)[0]) + 1
        documents[PYTORCH_DIGEST] = {**documents[PYTORCH_DIGEST], "container_contract": other_major}
        with mock.patch(f"{__name__}.describe_documents", return_value=documents):
            with self.assertRaises(ValidationError) as raised:
                site.offers("plan-a", "r1")
        self.assertEqual(raised.exception.code, "image_contract_mismatch")
        self.assertEqual([entry["image"] for entry in raised.exception.info.details["images"]], ["pytorch"])
        store = DescribeStore(execution.root)
        self.assertIsNone(store.load(PYTORCH_DIGEST))
        self.assertIsNotNone(store.load(DATA_DIGEST))
        self.assertIsNone(site.kept.offers)

    def test_equal_sites_compare_equal_whatever_they_keep(self):
        self.assertEqual(replace(self.site, kept=KeptOffers()), self.site)
        self.assertNotIn("kept", repr(self.site))


if __name__ == "__main__":
    unittest.main()
