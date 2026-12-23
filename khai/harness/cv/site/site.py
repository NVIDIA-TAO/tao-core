# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The site that runs Jobs on a worker: its folders, its containers and its Jobs.

``ExecutionSite`` holds what a site is made of (the CV context, the root folder, the injected compute,
the execution settings, the stores' container paths, how its worker gets the files) and opens the
containers of a plan Project. The rest is in the modules beside this one: how the worker gets the
files (``sharing.py``, ``files.py``, ``transfers.py``), the worker's preflight check
(``preflight.py``), the describe Jobs (``describes.py``) and one Job's submit, status and cancel
(``jobs.py``).
"""

import asyncio
import logging
import shutil
import time
import uuid
from collections.abc import Awaitable, Iterable, Mapping
from dataclasses import dataclass, field, is_dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec
from khai.core.contracts.jobs import BindMount, JobKey, JobSpec
from khai.core.contracts.jobs import JobState as ComputeState
from khai.core.contracts.workers import machine_identity, same_machine
from khai.core.cv.container import (
    INPUTS_DIR,
    OUTPUTS_DIR,
    JobState,
    JobStatus,
    Root,
    Stage,
    execution_project_id,
)
from khai.core.cv.schema.code import CodeResources, check_code_resources
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ConflictError, KhaiError, ProviderError, ValidationError
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.context import CvContext
from khai.harness.cv.offers import Offers
from khai.harness.cv.runner.operations import OperationClient, job_id
from khai.harness.cv.runner.workspace import WorkspaceProviders
from khai.harness.cv.site import placement, preflight, transfers, warm, workers
from khai.harness.cv.site.describes import (
    DESCRIBE_DIR,
    KeptOffers,
    fetch_for_planning,
    image_document,
    site_offers,
    start_fetch_for_planning,
)
from khai.harness.cv.site.files import CUDA_VISIBLE_DEVICES, IDLE_ARGV, MountedFiles, SiteFiles, container
from khai.harness.cv.site.jobs import SiteJobs, sweep_jobs
from khai.harness.cv.site.preflight import preflight_check
from khai.harness.cv.site.sharing import decide, held_inputs
from khai.harness.cv.stores import ContainerPaths
from khai.harness.cv.vlm_check import (
    EXIT_BUSY,
    VLM_CHECK_BASE_URL,
    VLM_CHECK_KEY_ENV,
    VLM_CHECK_MODEL,
    VLM_CHECK_RUN,
    VLM_CHECK_SECONDS,
    VLM_CHECK_TIMEOUT,
    VLM_PROBE,
    container_url,
    vlm_check_reason,
)
from khai.harness.logs import elapsed_ms, log_event

if TYPE_CHECKING:
    from khai.harness.cv.loop.session import GearExecution

_LOGGER = logging.getLogger(__name__)
RUNNER_DIR = "runner"  # the runner's workspace: the artifact cache, runs, work
JOBS_DIR = "jobs"  # <execution.root>/jobs/<job id>: the Job folders, mounted at the jobs root
PREFLIGHT_VLM = "VLM"  # the Data Gear's check, once its containers are open (``check_vlm``)
PREFLIGHT_FAILED = ErrorCode.WORKER_PREFLIGHT_FAILED.value
WORKER_CHECKS_PASSED = "the worker's preflight check passed"
LOG_LINES, LOG_BYTES = 40, 16384  # the log read back for a failed check Job
ANALYZE = "analyze"  # the gap analysis' operation: the VLM check runs in its image's container


@dataclass(frozen=True)
class ExecutionSite:
    """Where Jobs run on a worker, and how they reach it: the site a gear session runs on.

    ``context``: the CV context (the teachers' bindings, the CV defaults); ``root``: ``sessions/`` and
    the runner workspace, whose artifact cache holds the site's checkpoints and every model the gears
    produce; ``compute``: the gateway's khai.integrations ``RegisteredCompute`` (the worker's
    ComputeController, called from the driver threads); ``execution``: the ``GearExecution`` (the
    images, which one each operation uses, the Job folders and journals under its ``root``);
    ``paths``: the stores' container mounts and host-to-container rewrite; ``gpus``: the GPUs the
    Jobs can use (None: not configured); ``gpu_devices``: the worker's GPUs (host indexes) the
    plan's containers get, the plan's (None: every GPU; ``budget_site`` sets it and ``gpus`` their
    count), and ``gpu_type`` the plan's GPU type, by which the recorded worker inventories filter
    the workers its Jobs may run on (``_workers``, ``worker_for``); ``model_store``: the site's
    injected models store;
    ``files``: how the worker gets the site's files (a ``SiteFiles`` class, bound to the site when
    it is used; ``open`` decides: ``MountedFiles`` or ``TransferredFiles``); ``kept``: the configured
    images' describe offers the site keeps (``KeptOffers``: those it is given, else the describe
    store's under ``execution.root``, which ``offers`` fills when the worker check opens the
    containers or a Job needs them, and ``fetch_describes_for_planning`` when planning reads them);
    ``credentials``: the secrets the gateway gives the worker for a Job, by the environment variable
    that holds each, with the endpoint (base URL) each may be sent to: the gateway's LLM API key.

    A Job whose method params name one of ``credentials`` as their ``api_key_env``
    (``gap_analysis.astra_attribute``) declares it (``ContainerSpec.credentials``): the worker asks
    the gateway for its value when the operation starts and puts it only in that operation's
    environment. A method that would send it to another ``base_url`` is refused
    (``credential_endpoint_mismatch``), so a plan cannot send the key elsewhere.

    Each time a session starts or resumes its plan Project on the worker, ``preflight`` checks the
    worker afresh (each image's registry login, the GPUs, the free space of its disk, how it gets the
    site's files).
    A session ``open``s the containers of its plan Project (``r<revision>``) before its first Job: one
    compute Project per image, ``<project_id>.<image key>``, a container of the pinned image running
    ``khai-op idle`` with every GPU. Each Job then runs in its operation's image (``submit``: ``khai-op
    run`` as a ``docker exec`` in the open container), its inputs staged into its folder (hard links,
    or copies across filesystems) and its ``job.json`` given container paths.

    On a worker that shares the site's folders (``mounts``), the containers mount the Job folders
    (``<execution.root>/jobs``) read-write at the ``jobs`` root, the describe Jobs' folders
    (``<execution.root>/describe-jobs``, ``describe_image``) read-write beside it and the stores
    read-only (``mounts``).
    On one that shares none but moves objects at ``execution.transfers_url`` (``transfers``), they
    mount only the worker's data directory, at the data root, where the worker saves each object at its
    key: the container path ``/khai/<rest>`` of mounts mode is ``<data root>/<URL key><rest>`` there,
    the object ``<transfers_url><rest>``. Before a Job, the gateway uploads what the bucket lacks and
    transfers-only Jobs give the worker what its instance lacks (``deliver``: the Job's inputs, by
    content under ``inputs/``, and the store files its request names, each named folder as its content
    tree under ``trees/``; ``OBJECTS_FILE`` records both). The Job downloads its ``job.json`` before it
    runs and, once khai-op succeeded, publishes its outputs by content straight to the object store
    (``RUN_SCRIPT``): the gateway downloads the small ones and holds the others remotely, fetching
    one only when it reads it; a failed op's ``result.json`` comes back too.

    A site may have several labelled workers (``execution.workers``) and say where each image runs
    (``execution.placement``): each worker is checked and opens the images placed on it, and a Job
    goes to a worker its image runs on, the one holding most of its inputs (``placement``). An
    output one worker published reaches a Job on another from the bucket, never through the gateway.

    The controller's journals are the only record: a Job's submission key is its id, and a Job the
    controller accepted, or cannot say, is never submitted again. ``cancel`` cancels the Job's
    Project (no Job-only cancel).
    """

    context: CvContext
    root: Path
    compute: Any = None
    execution: "GearExecution | None" = None
    paths: ContainerPaths | None = None
    gpus: int | None = None
    gpu_devices: tuple[int, ...] | None = None
    gpu_type: str | None = None
    model_store: Any = None
    files: type[SiteFiles] = MountedFiles
    telemetry: TelemetryRecorder | None = None
    credentials: Mapping[str, str] = field(default_factory=dict)
    kept: KeptOffers = field(default_factory=KeptOffers, compare=False, repr=False)
    execution_budget_seconds: float | None = None
    execution_budget_group: str | None = None
    worker_id: str | None = None

    @property
    def worker(self) -> str | None:
        """The worker this site's Jobs and containers go to: the one it is bound to (``on``), else
        the site's first (``placement.all_workers``; None: the first to register)."""
        if self.worker_id is not None or self.execution is None:
            return self.worker_id
        return placement.all_workers(self.execution)[0]

    def on(self, worker_id: str | None) -> "ExecutionSite":
        """This site bound to ``worker_id``: its files those already decided when it is the site's
        worker, else as the worker check decides them for that worker (``MountedFiles`` until then)."""
        if worker_id == self.worker_id:
            return self
        return replace(self, worker_id=worker_id, files=self.files if worker_id == self.worker else MountedFiles)

    @property
    def providers(self) -> WorkspaceProviders:
        return WorkspaceProviders(
            self.root / RUNNER_DIR,
            defaults=self.context.defaults,
            telemetry=self.telemetry,
            fetch=self.fetch_published,
        )

    def fetch_published(self, record: Mapping[str, Any], target: Path) -> None:
        """Bring an output a worker published (its remote record: parts by object URL) to ``target``:
        each part downloaded with the gateway's credentials, checked by size and SHA-256, joined."""
        parts = [target.with_name(f"{target.name}.part-{number:05d}") for number in range(len(record["parts"]))]
        try:
            transfers.moved(self, self.compute.downloads, {part["url"]: path for part, path in zip(record["parts"], parts)})
            with target.open("wb") as sink:
                for part, path in zip(record["parts"], parts):
                    if (path.stat().st_size, file_sha256(path)) != (part["size"], part["sha256"]):
                        raise ValueError(f"{part['url']} is not the part the worker published")
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, sink)
        finally:
            for path in parts:
                path.unlink(missing_ok=True)

    def client(self, providers: WorkspaceProviders) -> OperationClient:
        return OperationClient(self, providers, self.context.defaults, self.offers().methods())

    def release(self, plan_id: str, session_state: str) -> None:
        """Close the plan's resources after a success, else stop them (a Job may still run)."""
        warm.forget(plan_id)  # its containers are gone: no resume is warm
        succeeded = session_state == JobState.SUCCEEDED.value
        try:
            stop = "close_plan" if succeeded else "cancel_plan"
            self.compute.call(lambda controller: getattr(controller, stop)(plan_id))
        except Exception:  # the session already ended: a provider error must not crash the driver
            _LOGGER.warning("could not release the execution resources of plan %s", plan_id, exc_info=True)

    # --- the containers and how the worker gets the site's files

    @property
    def jobs(self) -> Path:
        """The Job folders on this host: ``<execution.root>/jobs``."""
        return self.execution.root / JOBS_DIR

    @property
    def jobs_root(self) -> PurePosixPath:
        """Where the Job folders are in a container of this site."""
        return self.files(self).inside(PurePosixPath(transfers.roots(self)[Root.JOBS.value]))

    @property
    def describes(self) -> Path:
        """The describe Jobs' folders on this host, beside the Job folders:
        ``<execution.root>/describe-jobs``."""
        return self.execution.root / DESCRIBE_DIR

    @property
    def mounts(self) -> tuple[BindMount, ...]:
        """A container's mounts on a worker that shares the site's folders: the Job folders and the
        describe Jobs' folders read-write, the stores (and the research pack folders) read-only."""
        roots = transfers.roots(self)
        jobs = BindMount(source=str(self.jobs), target=roots[Root.JOBS.value], read_only=False)
        describes = BindMount(
            source=str(self.describes),
            target=str(transfers.roots_folder(self) / DESCRIBE_DIR),
            read_only=False,
        )
        return (jobs, describes, *self.paths.mounts)

    def translate(self, value: Any) -> Any:
        """A Job request with each host path of the stores and pack folders rewritten to where this
        site's containers see it (``ContainerPaths.translate``: ``path_outside_stores`` for another)."""
        return self.files(self).translate(value)

    def url_of(self, path: Path | str) -> str:
        """The object URL, under ``execution.transfers_url``, of a file of this site (in its Job
        folders, a store or a pack folder)."""
        return transfers.url_of(self, path)

    def open(self, plan_id: str, project_id: str) -> "ExecutionSite":
        """Open the containers of a plan Project before its first Job, once it is known how the worker
        gets the site's files (``sharing.decide``): one Project per image, all prepared at once and
        awaited until ready (an open one is kept). Returns the site as opened (its ``files``).

        ``worker_files_unshared`` when the worker gets the files by no means this site runs (each
        folder's reason and the transfers check's outcome are in the message);
        ``worker_project_capacity`` when it has no room for a container of each image.

        On a site of several workers (``execution.workers``) each worker opens the images placed on
        it (``placement.images_on``), its files decided for it; the site returned is unbound.
        """
        workers = self._workers()
        if len(workers) > 1:
            for worker_id in workers:
                self.on(worker_id).open(plan_id, project_id)
            return self
        worker = transfers.registered_worker(self)
        site = replace(self, files=decide(self, worker, plan_id, project_id))
        timings = self.compute.timings
        placed = placement.images_on(self.execution, self.worker)

        async def open_all(controller: Any) -> None:
            plan_project = transfers.plan_project(controller, plan_id, project_id, self.worker)
            await _together(
                controller.open_project(
                    site.project(plan_project, image_key),
                    ready_seconds=timings.project_ready_seconds,
                    poll_seconds=timings.poll_seconds,
                )
                for image_key in placed
            )

        opened_at = time.monotonic()
        try:
            self.compute.call(open_all, timings.project_ready_seconds + transfers.CALL_SECONDS)
        except KhaiError as error:
            if error.code != "worker_project_capacity":
                raise
            images = len(placed)
            raise ConflictError(
                "worker_project_capacity",
                f"Worker {worker.worker_id} has no room for a container of each of the gear's {images}"
                " images: KHAI_MAX_ACTIVE_PROJECTS where it is installed bounds every open container,"
                f" other plans' and tests' included; raise it to at least {images} more than what else"
                " runs there and run its setup again",
                {"worker_id": worker.worker_id, "images": images},
            ) from None
        images = {key: self.execution.images[key] for key in sorted(placed)}  # image key -> its pinned reference
        log_event(
            _LOGGER,
            "gear.containers_opened",
            plan_id=plan_id,
            project_id=project_id,
            worker_id=worker.worker_id,
            images=images,
            digests={key: reference.rsplit("@", 1)[1] for key, reference in images.items()},
            sharing=site.files.mode,
            duration_ms=elapsed_ms(opened_at),
        )
        missing = []
        if site.kept.offers is None:
            missing = list(site.offers(plan_id, project_id).undescribed)
        if missing:
            log_event(
                _LOGGER,
                "gear.describe_missing",
                plan_id=plan_id,
                project_id=project_id,
                images=missing,
            )
        return site

    def preflight(self, plan_id: str, project_id: str) -> dict[str, Any]:
        """The worker's preflight check, run each time a gear session starts or resumes the plan
        Project ``project_id`` there, before its containers open (``preflight.preflight_check``): what
        passed, as the session records it; ``worker_preflight_failed`` when a check fails or the
        worker cannot be checked. On a site of several workers each is checked (the images placed
        on it): the first worker's report, with every worker's under ``workers``."""
        workers = self._workers()
        if len(workers) == 1:
            return preflight_check(self.on(workers[0]), plan_id, project_id)
        checked = {worker_id: preflight_check(self.on(worker_id), plan_id, project_id) for worker_id in workers}
        return {**checked[workers[0]], "workers": checked}

    def _workers(self) -> tuple[str | None, ...]:
        """The workers this site's containers open on: the one it is bound to, else every worker
        of the site (``placement.all_workers``) that its recorded GPU inventory does not rule out
        for the plan (``gpu_type``, ``gpu_devices`` — a worker whose facts are unknown stays)."""
        if self.worker_id is not None or self.execution is None:
            return (self.worker,)
        return workers.eligible(
            self.execution.root,
            placement.all_workers(self.execution),
            self.gpu_type,
            self.gpu_devices,
        )

    def sweep_jobs(self) -> None:
        """The retention sweep of the site's Job folders: ended Jobs older than the site's
        ``retention.jobs_days``, then the oldest while the disk is short of ``min_free_gb`` +
        ``margin_gb`` (``jobs.sweep_jobs``). Runs when a gear session starts and before each
        Job's stage; ``FileNotFoundError``-safe on a missing ``jobs/`` (nothing staged yet)."""
        if self.execution is None:
            return  # a site with no execution root has no Job folders to sweep
        try:
            sweep_jobs(self.jobs, self.context.defaults["retention"], self.execution.min_free_gb)
        except FileNotFoundError:
            pass

    def check_transfers(self, project: ProjectSpec, url: str) -> str | None:
        """None when the worker downloads an object the gateway put under the object URL prefix
        ``url``, else why not (an error code): ``transfers.check_transfers``."""
        return transfers.check_transfers(self, project, url)

    def check_vlm(self, plan_id: str, project_id: str, endpoint: Mapping[str, str]) -> None:
        """The Data Gear's ``VLM`` check, once the plan Project's containers are open: the gap
        analysis' VLM endpoint (``endpoint``: its ``model``, ``base_url`` and ``api_key_env``) asked
        once from inside the container of the image that runs the gap analysis, with its credential
        (``vlm_check``). Passes when the endpoint answered, or was reached but is rate-limited or
        overloaded (logged; the gap analysis retries those).

        ``worker_preflight_failed`` (resumable) when it did not answer: the report names the endpoint,
        what failed and the Job's last output, and for a ``localhost`` URL what to set or check. A
        ``localhost`` URL is asked as the Jobs get it (``reachable``): on a worker on the gateway's
        machine, as ``container_url``.
        """
        base_url, key_env = endpoint["base_url"], endpoint.get("api_key_env") or ""
        credentials: tuple[str, ...] = ()
        if key_env in self.credentials:
            if self.credentials[key_env].rstrip("/") != base_url.rstrip("/"):
                raise ValidationError(
                    "credential_endpoint_mismatch",
                    f"The VLM check would send {key_env} to {base_url}; the gateway sends it only to"
                    f" {self.credentials[key_env]}",
                    {"credential": key_env, "base_url": base_url, "endpoint": self.credentials[key_env]},
                )
            credentials = (key_env,)
        image_key = self.execution.key_for(ANALYZE)
        name = f"vlm-check-{uuid.uuid4().hex}"
        worker = transfers.registered_worker(self)
        reached = container_url(base_url) if self._on_this_machine(worker.worker_id) else base_url
        environment = {
            VLM_CHECK_BASE_URL: reached,
            VLM_CHECK_MODEL: endpoint["model"],
            VLM_CHECK_KEY_ENV: key_env if credentials else "",
            VLM_CHECK_TIMEOUT: f"{VLM_CHECK_SECONDS:g}",
        }

        async def start(controller: Any) -> Any:
            plan_project = transfers.plan_project(controller, plan_id, project_id, self.worker)
            project = self.project(plan_project, image_key)
            execution = ExecutionRef(
                plan_id=plan_id, project_id=project.key.project_id, run_id=VLM_CHECK_RUN, job_id=name
            )
            container = replace(
                project.container,
                argv=("python3", "-c", VLM_PROBE),
                environment={**project.container.environment, **environment},
                credentials=credentials,
            )
            job = JobSpec(
                key=JobKey(scope=project.key.scope, target_id=project.key.target_id, execution=execution),
                submission_key=name,
                container=container,
            )
            return await transfers.starting(self, project, job)(controller)

        handle, snapshot = self._probe_job(start, VLM_CHECK_SECONDS + transfers.PROBE_SECONDS)
        passed = snapshot is not None and snapshot.state is ComputeState.SUCCEEDED
        busy = snapshot is not None and snapshot.exit_code == EXIT_BUSY
        log_event(
            _LOGGER,
            "gear.vlm_check",
            plan_id=plan_id,
            project_id=project_id,
            base_url=base_url,
            **({"asked_as": reached} if reached != base_url else {}),
            model=endpoint["model"],
            passed=passed or busy,
            exit_code=None if snapshot is None else snapshot.exit_code,
        )
        if passed:
            return
        failure = handle if snapshot is None else SiteJobs(self)._failure(handle, snapshot)
        if busy:
            _LOGGER.warning(
                "The VLM check reached %s, which is busy (the gap analysis retries): %s", base_url, failure
            )
            return
        worker_id = worker.worker_id
        exit_code = None if snapshot is None else snapshot.exit_code
        reason = vlm_check_reason(exit_code, base_url, failure, reached=reached, worker_id=worker_id)
        raise ProviderError(
            PREFLIGHT_FAILED,
            preflight._report(worker_id, plan_id, {PREFLIGHT_VLM: reason}, [WORKER_CHECKS_PASSED], []),
            {
                "plan_id": plan_id,
                "project_id": project_id,
                "worker_id": worker_id,
                "failed": {PREFLIGHT_VLM: reason},
                "vlm": {"model": endpoint["model"], "base_url": base_url},
            },
        )

    def _probe_job(self, start: Any, seconds: float) -> tuple[Any, Any]:
        """Run a check's Job (``start(controller)`` submits it) until it ends, waited at most ``seconds``
        once submitted: its handle and last snapshot; ``(why not, None)`` when it could not be run or
        did not end in time."""
        timings = self.compute.timings
        try:
            handle = self.compute.call(
                start, timings.project_ready_seconds + timings.submit_seconds + transfers.CALL_SECONDS
            )
            deadline = time.monotonic() + seconds

            async def observed(controller: Any) -> Any:
                return await controller.get(handle)

            while not (snapshot := self.compute.call(observed)).state.terminal:
                if time.monotonic() > deadline:
                    return "vlm_check_timeout: the check's Job did not end in time", None
                time.sleep(timings.poll_seconds)
        except KhaiError as error:
            return f"{error.code}: {error.message}", None
        return handle, snapshot

    def _on_this_machine(self, worker_id: str | None) -> bool:
        """Whether the worker runs on the gateway's machine: the ``machine_id`` its last readiness
        reply recorded (``workers.recorded``) is this host's (``same_machine``); False when the
        worker never named one. A site naming no worker runs on the one that registers: its facts
        are the only ones recorded."""
        if self.execution is None:
            return False
        facts = workers.recorded(self.execution.root)
        if worker_id is None:
            entry = next(iter(facts.values()), {}) if len(facts) == 1 else {}
        else:
            entry = facts.get(worker_id) or {}
        return same_machine(entry, machine_identity())

    def reachable(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        """``request`` as its Job on this site's worker gets it: on the gateway's machine, each method
        param ``base_url`` of its ``options.methods`` that names the machine itself (``localhost``)
        rewritten as the gear containers reach it (``container_url``), each rewrite logged
        (``gear.endpoint_rewritten``); else ``request`` itself."""
        options = (request.get("payload") or {}).get("options") or {}
        methods = options.get("methods") or {}
        rewritten = {}
        for module, method in methods.items():
            params = method.get("params") if isinstance(method, Mapping) else None
            if isinstance(params, Mapping) and isinstance(params.get("base_url"), str):
                reached = container_url(params["base_url"])
                if reached != params["base_url"]:
                    rewritten[module] = {**method, "params": {**params, "base_url": reached}}
        if not rewritten or not self._on_this_machine(self.worker):
            return request
        for module, method in rewritten.items():
            log_event(
                _LOGGER,
                "gear.endpoint_rewritten",
                job_id=job_id(request),
                worker_id=self.worker,
                method=f"{module}.{method.get('name')}",
                base_url=methods[module]["params"]["base_url"],
                sent_as=method["params"]["base_url"],
            )
        payload = {**request["payload"], "options": {**options, "methods": {**methods, **rewritten}}}
        return {**request, "payload": payload}

    def deliver(self, project: ProjectSpec, paths: Iterable[str]) -> None:
        """Over S3, give the worker the store files under ``paths`` (files or folders) before a Job in
        ``project`` reads them (``transfers.deliver``); nothing on a worker that shares the folders."""
        self.files(self).deliver(project, paths)

    def describe_image(self, plan_project: ProjectKey, image_key: str) -> Mapping[str, Any] | None:
        """The describe document of ``execution.images[image_key]``, from a Job running
        ``khai-op describe --output`` in that image's container (``describes.image_document``); None
        when the Job left no readable document."""
        return image_document(self, plan_project, image_key)

    def offers(self, plan_id: str | None = None, project_id: str | None = None) -> Offers:
        """The configured images' offers (``Offers``), read in one place (``describes.site_offers``):
        those the site keeps (the ones it was given, else the describe store's once the store lacks
        no document), else built from the describe store, the documents it lacks fetched first by
        describe Jobs in the containers of the plan Project ``project_id`` when one is given."""
        return site_offers(self, plan_id, project_id)

    def fetch_describes_for_planning(self) -> list[str]:
        """Fill the describe store for the configured images it lacks before any plan exists, by
        describe Jobs in containers of their own closed once the Jobs ended
        (``describes.fetch_for_planning``); the image keys still without a document."""
        return fetch_for_planning(self)

    def start_describe_fetch_for_planning(self) -> bool:
        """Start filling the describe store in the background when it lacks a configured image's
        document (``describes.start_fetch_for_planning``): the gateway's start does not wait for
        it, and a reader that needs the offers waits for this fetch instead of running a second
        one. False when nothing is lacking or a fetch is already in flight."""
        return start_fetch_for_planning(self)

    def image_for(self, request: Mapping[str, Any]) -> str:
        """The image key the Job ``request`` routes to (``Offers.image_for`` over the configured
        images' describe offers)."""
        return self.offers().image_for(request)

    def project(self, plan_project: ProjectKey, image_key: str) -> ProjectSpec:
        """The compute Project of an image's container in the plan Project ``plan_project``:
        ``<project_id>.<image key>``, running ``khai-op idle``."""
        key = replace(plan_project, project_id=f"{plan_project.project_id}.{image_key}")
        return ProjectSpec(
            key=key,
            container=container(self, image_key, IDLE_ARGV),
            execution_budget_seconds=self.execution_budget_seconds,
            execution_budget_group=self.execution_budget_group,
        )

    def sandbox_project(
        self, plan_project: ProjectKey, image_key: str, job_name: str, resources: Any = None
    ) -> ProjectSpec:
        """The container a ``run_code`` Job (agent-written code) runs in, of its own: the image's,
        with the CV defaults' ``code.sandbox`` enforced by the worker — no network, a read-only root,
        its memory limit, GPUs only when it allows them, no credentials, only the Job's own folder
        mounted (no store, no other Job), at most ``time_s`` seconds of execution.
        ``sandbox_needs_shared_folders`` on a worker that moves objects instead (its data directory
        would hold every object the site sent it).

        ``resources`` (the Job's ``payload.options.request.resources``, a
        ``schema.code.CodeResources``) asks for less than the policy — a GPU, more or less memory
        or time — and is validated again here: ``invalid_arguments`` for a malformed or
        contradictory one, ``code_gpu_denied`` for a GPU above ``code.sandbox.gpus`` or one the
        plan does not allocate (``gpu_devices``; never substituted by ``all`` or host device 0),
        ``code_resources_above_policy`` for ``memory_mb``/``time_s`` above the policy. No
        ``resources``: the policy default — its ``gpus`` at most of the plan's devices, never
        ``all``. A CPU sandbox gets no GPU device and ``NVIDIA_VISIBLE_DEVICES=void`` with an empty
        ``CUDA_VISIBLE_DEVICES``; a GPU one gets the first of the plan's devices, its
        ``CUDA_VISIBLE_DEVICES`` the logical numbers (0..n-1) the container numbers them."""
        if self.files.mode != MountedFiles.mode:
            raise ValidationError(
                "sandbox_needs_shared_folders",
                "A code bundle runs only on a worker that shares the site's folders: its sandbox mounts"
                " just its own Job's folder",
            )
        policy = self.context.defaults["code"]["sandbox"]
        asked = self._sandbox_resources(resources)
        gpus, memory_mb, time_s = self._sandbox_limits(policy, asked)
        base = container(self, image_key, IDLE_ARGV)
        folder = BindMount(source=str(self.jobs / job_name), target=str(self.jobs_root / job_name), read_only=False)
        # the staged inputs are the Job's approved workspace: read-only inside its writable folder
        inputs = BindMount(
            source=str(self.jobs / job_name / INPUTS_DIR),
            target=str(self.jobs_root / job_name / INPUTS_DIR),
            read_only=True,
        )
        options = {**base.docker_options, "network_mode": "none", "read_only": True}
        environment = {
            **base.environment,
            # The root is read-only. Keep library scratch out of the published outputs.
            "TMPDIR": folder.target,
            "HOME": folder.target,
            CUDA_VISIBLE_DEVICES: ",".join(str(index) for index in range(len(gpus))),
            **({"NVIDIA_VISIBLE_DEVICES": "void"} if not gpus else {}),
        }
        resources_spec = replace(
            base.resources,
            memory_bytes=memory_mb * 1024 * 1024,
            gpu_devices=gpus,
        )
        key = replace(plan_project, project_id=f"{plan_project.project_id}.{image_key}.code-{job_name[-16:]}")
        return ProjectSpec(
            key=key,
            container=replace(
                base,
                mounts=(folder, inputs),
                docker_options=options,
                resources=resources_spec,
                environment=environment,
                credentials=(),
            ),
            execution_budget_seconds=float(time_s),
        )

    @staticmethod
    def _sandbox_resources(resources: Any) -> CodeResources | None:
        """The Job's resource request as a ``CodeResources`` (``invalid_arguments`` for a malformed
        or contradictory one); ``None`` when the Job asked for none."""
        if resources is None:
            return None
        try:
            return CodeResources.parse(resources, "code resources")
        except ValueError as error:
            raise ValidationError("invalid_arguments", str(error)) from None

    def _sandbox_limits(
        self, policy: Mapping[str, Any], asked: CodeResources | None
    ) -> tuple[tuple[str, ...], int, float]:
        """``(gpu device ids, memory_mb, time_s)`` the sandbox enforces: the request's, each at most
        the policy's — refused, never clamped — and its GPUs of the plan's ``gpu_devices`` only
        (never ``all`` or a host index the plan did not name)."""
        if asked is None:
            # no request: the policy's own gpus of the plan's devices, never the base's "all"
            want = min(int(policy["gpus"]), len(self.gpu_devices or ()))
            devices = tuple(str(index) for index in (self.gpu_devices or ())[:want])
            return devices, policy["memory_mb"], policy["time_s"]
        allocated = tuple(self.gpu_devices or ())
        check_code_resources(asked, policy, allocated)
        want = asked.resolved_gpu()
        return (
            tuple(str(index) for index in allocated[:want]),
            asked.memory_mb if asked.memory_mb is not None else policy["memory_mb"],
            asked.time_s if asked.time_s is not None else policy["time_s"],
        )

    # --- the Jobs, each known by its request (``job.json``)

    def files_for(self, request: Mapping[str, Any]) -> SiteFiles:
        """The files the Job ``request`` is submitted with: this worker's, as the worker check
        decides (``sharing.decide``), bound to the site as decided; ``worker_files_unshared`` when
        the worker gets the files by no means this site runs."""
        worker = transfers.registered_worker(self)
        decided = decide(self, worker, request["plan_id"], request["project_id"])
        return decided(replace(self, files=decided))

    def worker_for(self, request: Mapping[str, Any], image_key: str) -> str | None:
        """The worker the Job ``request`` runs on in ``image_key``: the one it was submitted to
        (``placement.kept``), else chosen by the image's labels and the Job's inputs' locality
        (``placement.choose``) among the workers the plan's GPUs do not rule out (``workers.eligible``:
        a recorded inventory without a GPU of the plan's type, or its ``gpu_devices``, disqualifies)."""
        submitted = placement.kept(self.folder(request))
        if submitted is not None or self.execution is None or not getattr(self.execution, "workers", ()):
            return submitted if submitted is not None else self.worker
        candidates = workers.eligible(
            self.execution.root,
            placement.workers_of(self.execution, image_key),
            self.gpu_type,
            self.gpu_devices,
        )
        return placement.choose(
            self.execution, request, image_key, lambda worker_id: held_inputs(self, worker_id), candidates
        )

    def folder(self, request: Mapping[str, Any]) -> Path:
        """The Job's folder on this host."""
        return self.jobs / job_id(request)

    def outputs(self, request: Mapping[str, Any]) -> Path:
        """The Job's ``outputs/`` on this host (empty when the Job wrote none)."""
        return self.folder(request) / OUTPUTS_DIR

    def stage(self, request: Mapping[str, Any], files: Mapping[str, Path]) -> None:
        """Each ``sha256 -> file`` as the Job's ``inputs/<sha256>``: a hard link, or a copy across
        filesystems."""
        SiteJobs(self).stage(request, files)

    def _credentials(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        """The credentials the Job's operation gets: each of ``credentials`` that one of the methods
        it runs (its ``options.methods``) names as ``api_key_env``. ``credential_endpoint_mismatch``
        when such a method's ``base_url`` is not the endpoint that credential may be sent to."""
        options = (request.get("payload") or {}).get("options") or {}
        named = set()
        for module, method in sorted((options.get("methods") or {}).items()):
            params = method.get("params") or {}
            profile = self.context.vlm_endpoint
            if profile and module == "gap_analysis" and method.get("name") == "astra_attribute":
                if (
                    params.get("model") != profile["model"]
                    or str(params.get("base_url", "")).rstrip("/") != profile["base_url"].rstrip("/")
                    or params.get("api_key_env") != profile["api_key_env"]
                ):
                    raise ValidationError(
                        "deft_profile_changed",
                        "The saved Astra job uses a different DEFT profile. Create a new plan.",
                    )
            name = params.get("api_key_env")
            if name not in self.credentials:
                continue
            endpoint, base_url = self.credentials[name], str(params.get("base_url", ""))
            if base_url.rstrip("/") != endpoint.rstrip("/"):
                raise ValidationError(
                    "credential_endpoint_mismatch",
                    f"{module}.{method.get('name')} would send {name} to {base_url}; the gateway sends"
                    f" it only to {endpoint}",
                    {"credential": name, "base_url": base_url, "endpoint": endpoint},
                )
            named.add(name)
        return tuple(sorted(named))

    def submit(self, request: Mapping[str, Any], control: Any = None) -> dict[str, Any] | None:
        """Start the Job in its image's container; a Job the controller already has, or cannot say, is
        left alone (``SiteJobs.submit``; ``control``: the run's cancel, checked meanwhile). Returns
        ``{"worker", "image"}`` — where its placement put it."""
        return SiteJobs(self).submit(request, control)

    def status(self, request: Mapping[str, Any]) -> JobStatus | None:
        """The Job's state; ``None`` when the controller never accepted it."""
        return SiteJobs(self).status(request)

    def cancel(self, request: Mapping[str, Any]) -> None:
        """Cancel the Job's Project (no single-Job cancel); confirmed only by ``status``."""
        SiteJobs(self).cancel(request)


def budget_site(site: ExecutionSite, job: Mapping[str, Any]) -> ExecutionSite:
    """The site for the session's ``job``: its containers given only the plan's GPUs when it names
    them (``gpu_devices``, and ``gpus`` their count), on workers the plan's ``gpu_type`` and devices
    do not rule out (``workers.eligible``), carrying the immutable budget allowance saved before the
    session starts any external work. The allowance counts wall time whatever the GPUs: a plan on 2
    GPUs spends its GPU hours as one on every GPU does."""
    if not is_dataclass(site):
        return site
    updates: dict[str, Any] = {"gpu_type": job.get("gpu_type")}
    if job.get("gpu_devices"):
        updates["gpu_devices"] = tuple(job["gpu_devices"])
        updates["gpus"] = len(job["gpu_devices"])
    if (job.get("budget") or {}).get("gpu_hours"):
        updates["execution_budget_seconds"] = job.get("execution_budget_seconds")
        updates["execution_budget_group"] = job.get("execution_budget_group")
    return replace(site, **updates)


def execution_settled(site: ExecutionSite, record: Mapping[str, Any]) -> bool:
    """A session's terminal state waits for its worker stop confirmation."""
    job = record["job"]
    if not (job.get("budget") or {}).get("gpu_hours") or getattr(site, "compute", None) is None:
        return True
    try:
        return site.compute.call(
            lambda controller: controller.execution_settled(
                job["plan_id"], execution_project_id(job["revision"], Stage.RUN)
            )
        )
    except KhaiError:
        return False


def execution_usage(site: ExecutionSite, record: Mapping[str, Any]) -> float:
    """Worker duration across every image/generation, including active and failed Jobs."""
    saved = float(record.get("gpu_seconds", 0.0))
    job = record["job"]
    if (
        not (job.get("budget") or {}).get("gpu_hours")
        or getattr(site, "compute", None) is None
        or "revision" not in job
    ):
        return saved
    project = execution_project_id(job["revision"], Stage.RUN)
    try:
        measured = site.compute.call(lambda controller: controller.execution_usage(job["plan_id"], project))
    except KhaiError:
        # Preserve known usage while disconnected; the worker still owns the bound.
        return saved
    return max(saved, measured)


async def _together(awaitables: Iterable[Awaitable[Any]]) -> None:
    """Await ``awaitables`` at once; the first failure cancels the others and is raised."""
    tasks = [asyncio.ensure_future(awaitable) for awaitable in awaitables]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
