# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Job of a site, known by its request (``job.json``): staged, submitted, observed, cancelled.

``SiteJobs`` is what the engine's Job client drives. Each Job runs in the open container of its
operation's image (``khai-op run`` as a ``docker exec``), its inputs staged into its folder
(``JobFolder``) and its ``job.json`` given container paths. How its files reach the worker is the
site's file strategy (``files.py``). The controller's journals are the only record: a Job's
submission key is its id, and a Job the controller accepted, or cannot say, is never submitted
again.
"""

import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectSpec, project_key
from khai.core.contracts.jobs import JobKey, JobSpec
from khai.core.contracts.jobs import JobState as ComputeState
from khai.core.cv.container import (
    COLLECTED_FILE,
    ENTRYPOINT,
    INPUTS_DIR,
    OUTPUTS_DIR,
    RESULT_FILE,
    Exit,
    JobState,
    JobStatus,
)
from khai.core.cv.validation import atomic_json
from khai.core.cv.vocab import Operation
from khai.core.errors import ConflictError, KhaiError, ValidationError
from khai.harness.cv import code_sessions
from khai.harness.cv.offers import Offers
from khai.harness.cv.runner.job_client import JOB_KILLED, JOB_LOST, KILLED_EXIT, WORKER_STOPPED
from khai.harness.cv.runner.operations import job_id, loggable, masked_tail
from khai.harness.cv.site import placement, transfers
from khai.harness.cv.site.files import (
    IDLE_ARGV,
    REMOTE_INPUTS,
    SHARE_BY_TRANSFERS,
    TRANSFERS_FILE,
    JobTransfers,
    SiteFiles,
    TransferredFiles,
)
from khai.harness.cv.site.sharing import held_inputs
from khai.harness.logs import log_event

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_LOGGER = logging.getLogger(__name__)

LOG_LINES, LOG_BYTES = 40, 16384  # the log read back for a failed Job
UNCERTAIN = "uncertain"  # the controller cannot say whether it accepted a Job
UNCONFIRMED_FILE = "unconfirmed"  # in a Job folder: since when the worker has not confirmed the Job
TIMING_FILE = "timing.json"  # in a Job folder: the worker's JobResult.timing, saved once it ends
LOST_SUBMISSION_SECONDS = 30.0  # a Job its connected worker leaves unconfirmed this long is lost
CONTAINER_FAILED = "container_failed"  # a Project's stop reason when its container died
ACCOUNTING_STOP = "accounting_unavailable"  # the worker's stop reason for the Projects it stopped so

_COMPUTE_STATES = {
    ComputeState.SUBMITTED: JobState.QUEUED,
    ComputeState.STARTING: JobState.QUEUED,
    ComputeState.RUNNING: JobState.RUNNING,
    ComputeState.UNKNOWN: JobState.RUNNING,  # uncertain: not terminal, the client keeps waiting
    ComputeState.SUCCEEDED: JobState.SUCCEEDED,
    ComputeState.FAILED: JobState.FAILED,
    ComputeState.CANCELLED: JobState.CANCELLED,
}


@dataclass(frozen=True)
class JobFolder:
    """One Job of ``site``, known by its ``request``: its folder on this host and in a container, and
    the Project it runs in (its image is chosen from ``offers``, the site's; ``among`` restricts
    the images asked — the site uses it to keep an ``evaluate_predictions`` Job on the worker its
    predictions are on)."""

    site: "ExecutionSite"
    request: Mapping[str, Any]
    offers: Offers
    among: tuple[str, ...] | None = None

    @property
    def name(self) -> str:
        """The Job's id: its folder's name and its submission key."""
        return job_id(self.request)

    @property
    def path(self) -> Path:
        """The Job's folder on this host: ``<execution.root>/jobs/<job id>``."""
        return self.site.jobs / self.name

    @property
    def outputs(self) -> Path:
        """The Job's ``outputs/`` on this host (empty when the Job wrote none)."""
        return self.path / OUTPUTS_DIR

    @property
    def inside(self) -> PurePosixPath:
        """The Job's folder in a container of its site."""
        return self.site.jobs_root / self.name

    def specs(self, controller: Any, argv: tuple[str, ...]) -> tuple[ProjectSpec, JobSpec]:
        """The Job's base Project (its image's container) and the Job running ``argv`` in it."""
        request = self.request
        plan_project = transfers.plan_project(
            controller, request["plan_id"], request["project_id"], self.site.worker
        )
        image_key = self.offers.image_for(request, among=self.among)
        if request.get("operation") == Operation.RUN_CODE.value:  # agent-written code: its own sandbox
            component = ((request.get("payload") or {}).get("options") or {}).get("request") or {}
            project = self.site.sandbox_project(
                plan_project, image_key, self.name, component.get("resources")
            )
            interactive = component.get("interactive")
            if interactive is not None:
                bounds = interactive if isinstance(interactive, Mapping) else {}
                # the session's mailbox is this Job's folder: bind it to this Job (host-only
                # file beside the Job folders) before the worker may see its first command
                code_sessions.bind_job(
                    self.site.jobs,
                    bounds.get("session_id"),
                    plan_id=request["plan_id"],
                    sha256=(component.get("bundle") or {}).get("sha256"),
                    job_id=self.name,
                    max_turns=bounds.get("max_turns"),
                    idle_s=bounds.get("idle_s"),
                )
        else:
            project = self.site.project(plan_project, image_key)
        execution = ExecutionRef(
            plan_id=request["plan_id"],
            project_id=project.key.project_id,
            run_id=request["run_id"],
            job_id=self.name,
        )
        job = JobSpec(
            key=JobKey(scope=project.key.scope, target_id=project.key.target_id, execution=execution),
            submission_key=self.name,
            container=replace(project.container, argv=argv),
        )
        return project, job

    def project(self) -> ProjectSpec:
        """The Job's base Project (its image's container)."""

        async def project(controller: Any) -> ProjectSpec:
            return self.specs(controller, IDLE_ARGV)[0]

        return self.site.compute.call(project)


def _routed(site: "ExecutionSite", request: Mapping[str, Any], offers: Offers
            ) -> tuple["ExecutionSite", tuple[str, ...] | None]:
    """``(site bound to the Job's worker, image subset)``: normal placement — the Job's image, then
    the worker of its workers holding the most of its inputs — except ``evaluate_predictions``,
    which starts from the worker holding its predictions and runs in one of the images on it whose
    published ``scorer_runtime`` runs the staged bundle; only when no image there is compatible
    does normal placement apply (the predictions move)."""
    if site.execution is None:
        return site, None
    if (request.get("operation") == Operation.EVALUATE_PREDICTIONS.value
            and getattr(site.execution, "workers", ())):
        submitted = placement.kept(site.folder(request))
        if submitted is not None:
            return site.on(submitted), None
        holder = placement.holder(site.execution, request, lambda w: held_inputs(site, w))
        on_worker = placement.images_on(site.execution, holder)
        compat = tuple(key for key in on_worker if offers.scorer_runtime_compatible(key, request))
        if compat:
            return site.on(holder), compat
    return site.on(site.worker_for(request, offers.image_for(request))), None


class SiteJobs:
    """The Jobs of ``site``, each known by its request: ``stage`` its inputs, ``submit`` it, read its
    ``status``, ``cancel`` it (its Project: there is no Job-only cancel)."""

    def __init__(self, site: "ExecutionSite") -> None:
        self._site = site

    def stage(self, request: Mapping[str, Any], files: Mapping[str, Path | Mapping[str, Any]]) -> None:
        """Each ``sha256 -> file`` as the Job's ``inputs/<sha256>``: a hard link, or a copy across
        filesystems. An input held remotely (its remote record: an output a worker published) is
        listed for its Job's worker (``REMOTE_INPUTS``: it downloads it from the bucket) when that
        worker moves objects, else brought here first (a worker sharing the site's folders reads
        the gateway's copy). A ``run_code`` Job's inputs are private copies verified to digest to
        their names — the sandbox mounts ``inputs/`` read-only, so its approved workspace is
        immutable and shared with no cache inode (``_stage_code_input``)."""
        private = request.get("operation") == Operation.RUN_CODE.value
        folder = self._site.jobs / job_id(request)
        inputs = folder / INPUTS_DIR
        inputs.mkdir(parents=True, exist_ok=True)
        remote = {sha256: dict(record) for sha256, record in files.items() if isinstance(record, Mapping)}
        if remote:
            job = self._job(request)
            if job.site.files_for(request).mode == SHARE_BY_TRANSFERS:
                atomic_json(folder / REMOTE_INPUTS, remote)
            else:
                cache = self._site.providers.artifacts
                files = {**files, **{sha256: cache.path(cache.held(sha256, "file")) for sha256 in remote}}
                remote = {}
        for sha256, source in files.items():
            target = inputs / sha256
            if sha256 in remote:
                continue
            if private:
                _stage_code_input(source, target, sha256)
                continue
            if target.exists():
                continue
            try:
                os.link(source, target)
            except OSError:
                temporary = target.with_name(f"{sha256}.tmp")
                shutil.copyfile(source, temporary)
                temporary.replace(target)

    def submit(self, request: Mapping[str, Any], control: Any = None) -> dict[str, Any] | None:
        """Start the Job in its image's container; a Job the controller already has, or cannot say, is
        left alone. The site's files for this worker prepare it (``SiteFiles.prepare``: over S3, the
        worker first gets the files the Job reads; ``control``: the run's cancel, checked meanwhile).
        The Job's image is chosen from the site's offers (``_job``). Returns where the placement
        decision put it — ``{"worker": worker id, "image": pinned ref}`` — so its record names where
        it ran without reading the placement file back."""
        job = self._job(request)
        site = job.site
        site.sweep_jobs()  # the retention sweep runs before each stage's Job submission
        if site.compute.call(lambda controller: self._find(controller, job)) is not None:
            return self.placement(request)
        # a code bundle's sandbox gets no credentials, whatever its request names
        credentials = () if request.get("operation") == Operation.RUN_CODE.value else site._credentials(request)
        # its ``job.json`` gets a loopback method ``base_url`` as this worker's containers reach it
        job = replace(job, request=site.reachable(request))
        files = site.files_for(request)
        job = replace(job, site=files.site)
        job.outputs.mkdir(parents=True, exist_ok=True)
        (job.path / INPUTS_DIR).mkdir(exist_ok=True)
        (job.path / TRANSFERS_FILE).unlink(missing_ok=True)  # an earlier attempt's, over S3
        moving = files.prepare(job, control)
        placement.keep(job.path, site.worker)  # status, cancel and collection reach this worker
        worker = self._start(job, files.command(job.inside), moving, credentials)
        return {
            "worker": worker if worker is not None else site.worker,
            "image": (
                site.execution.images[job.offers.image_for(request, among=job.among)]
                if site.execution is not None
                else None
            ),
        }

    def status(self, request: Mapping[str, Any]) -> JobStatus | None:
        """The Job's state; ``None`` when the controller never accepted it."""
        job = self._job(request)
        site = job.site

        async def snapshot(controller: Any) -> Any:
            handle = await self._find(controller, job)
            if handle in (None, UNCERTAIN):
                return handle
            job_ = await controller.get(handle)
            stopped = None  # why the Job's Project stopped, for a failed or cancelled Job
            if job_.state in (ComputeState.FAILED, ComputeState.CANCELLED):
                project = await controller.lookup_project(project_key(handle.key))
                stopped = (await controller.get_project(project)).stop_reason if project is not None else None
            return handle, job_, stopped

        found = site.compute.call(snapshot)
        if found is None:
            return None
        if found == UNCERTAIN:
            return self._unconfirmed(job)
        (job.path / UNCONFIRMED_FILE).unlink(missing_ok=True)
        handle, snapshot_, stopped = found
        lost = (
            snapshot_.state is ComputeState.UNKNOWN
            and snapshot_.error is not None
            and snapshot_.error.code == JOB_LOST
        )
        if lost or (snapshot_.state is ComputeState.FAILED and stopped == CONTAINER_FAILED):
            # the worker restarted and cannot say how the Job's execution ended, or the Job's container
            # died under it: the Job is lost (not running, not its work's failure)
            reason = snapshot_.error.message if snapshot_.error is not None else "its container stopped"
            return JobStatus(JobState.FAILED, f"{JOB_LOST}: {reason}", 0.0, JOB_LOST)
        if stopped == ACCOUNTING_STOP and snapshot_.state in (
            ComputeState.FAILED,
            ComputeState.CANCELLED,
        ):
            # the worker stopped every Project when its accounting database failed (exit code 137 from
            # that stop, not from its host): the plan resumes by itself once the worker is back
            reason = (
                f"{WORKER_STOPPED}: the worker stopped it because its accounting database was"
                " unavailable (most often a disk stall); the worker restarts and the plan resumes"
                " by itself"
            )
            return JobStatus(
                JobState.FAILED, reason, self._gpu_seconds(job), WORKER_STOPPED
            )
        if snapshot_.state is ComputeState.FAILED and snapshot_.exit_code == Exit.CANCELLED:
            state = JobState.CANCELLED  # khai-op's cancelled exit
        else:
            state = _COMPUTE_STATES[snapshot_.state]
        if state is JobState.SUCCEEDED:
            _submitted_with(job).collect(job, handle, succeeded=True)
            return JobStatus(
                state, None, self._gpu_seconds(job), timing=self._timing(job, handle)
            )
        if state is JobState.FAILED:
            _submitted_with(job).collect(job, handle, succeeded=False)
            if snapshot_.exit_code == KILLED_EXIT:
                killed = "its host killed it, most likely out of memory"
                reason = f"{JOB_KILLED}: {killed}: {self._failure(handle, snapshot_)}"
                return JobStatus(
                    state, reason, self._gpu_seconds(job), JOB_KILLED, timing=self._timing(job, handle)
                )
            return JobStatus(state, self._failure(handle, snapshot_), timing=self._timing(job, handle))
        timing = self._timing(job, handle) if state is JobState.CANCELLED else None
        return JobStatus(state, "cancelled" if state is JobState.CANCELLED else None, timing=timing)

    def placement(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        """Where the Job of ``request`` runs: ``{"worker": worker id, "image": ref}`` — the worker
        the placement record of its Job folder names (``placement.keep``, written on submit) and
        the pinned image its offers choose for it; ``None`` before it is submitted (no placement
        recorded) or on a site that keeps no execution."""
        job = self._job(request)
        if job.site.execution is None:
            return None
        worker = placement.kept(job.path)
        if worker is None:
            return None
        image = job.site.execution.images[job.offers.image_for(request, among=job.among)]
        return {"worker": worker, "image": image}

    def cancel(self, request: Mapping[str, Any]) -> None:
        """Cancel the Job's Project (no single-Job cancel); confirmed only by ``status``."""
        job = self._job(request)
        job.site.compute.call(
            lambda controller: controller.cancel_generations(job.specs(controller, IDLE_ARGV)[0].key)
        )

    def _job(self, request: Mapping[str, Any]) -> JobFolder:
        """The Job of ``request`` with the site's offers, which its image is chosen from: the describe
        documents the store lacks are fetched first, in the containers of the Job's plan Project
        (``ExecutionSite.offers``)."""
        site = self._site
        offers = site.offers(request.get("plan_id"), request.get("project_id"))
        bound, among = _routed(site, request, offers)
        return JobFolder(bound, request, offers, among)

    async def _find(self, controller: Any, job: JobFolder) -> Any:
        """The accepted Job's handle, ``UNCERTAIN``, or None when the controller never accepted it."""
        spec = job.specs(controller, IDLE_ARGV)[1]
        try:
            return await controller.find_job(spec.key, spec.submission_key)
        except ConflictError as error:
            if error.code != "job_submission_unknown":
                raise
            return UNCERTAIN

    def _start(
        self,
        job: JobFolder,
        argv: tuple[str, ...],
        moving: JobTransfers,
        credentials: tuple[str, ...] = (),
    ) -> str | None:
        """Start the Job running ``argv`` in its image's container (its Project opened when needed),
        with what moves before and after it (``moving``) and the credentials its operation declares
        (``credentials``). Returns the id of the worker the Job's target resolved to — for a site
        that names no worker, the one that registered; None when it cannot be told."""
        timings = self._site.compute.timings
        resolved: list[str] = []

        def start(controller: Any) -> Awaitable[Any]:
            project, spec = job.specs(controller, argv)
            plugin = controller.plugins.get(spec.key.target_id)
            if getattr(plugin, "worker_id", None):
                resolved.append(plugin.worker_id)
            return controller.start_job(
                project,
                replace(
                    spec,
                    container=replace(spec.container, credentials=credentials),
                    pre_transfers=moving.pre,
                    post_transfers=moving.post,
                ),
                ready_seconds=timings.project_ready_seconds,
                submit_seconds=timings.submit_seconds,
                poll_seconds=timings.poll_seconds,
            )

        waited = timings.project_ready_seconds + timings.submit_seconds + transfers.CALL_SECONDS
        unconfirmed = False
        try:
            self._site.compute.call(start, waited)
        except ConflictError as error:  # the worker went away while the Job was sent: ``status`` decides
            if error.code != "job_submission_unknown":
                raise
            unconfirmed = True
        self._log_submitted(job, argv, unconfirmed)
        return resolved[0] if resolved else None

    def _log_submitted(self, job: JobFolder, argv: tuple[str, ...], unconfirmed: bool) -> None:
        """Log the Job just sent (``job.submitted``): its step, the ``khai-op`` command it runs, the
        pinned image and digest it runs in, its folder (``job.json``, ``inputs``, ``outputs``), how many
        input files it reads and its arguments (``loggable``: bounded, secrets masked; the whole
        ``payload`` is its ``job.json``'s)."""
        request = job.request
        image = self._site.execution.images[job.offers.image_for(request, among=job.among)]
        log_event(
            _LOGGER,
            "job.submitted",
            job_id=job.name,
            step=request["step_id"],
            stage=request["stage"],
            operation=request["operation"],
            command=" ".join(argv[argv.index(ENTRYPOINT):]),
            image=image,
            digest=image.rsplit("@", 1)[1],
            folder=str(job.path),
            inputs=len(request.get("inputs") or ()),
            arguments=loggable(request["payload"]),
            unconfirmed=unconfirmed or None,
        )

    def _unconfirmed(self, job: JobFolder) -> JobStatus:
        """A Job whose acceptance the worker has not confirmed (sent as the worker or the gateway went
        down) runs while the worker may still confirm it, and is never sent again. Once its connected
        worker leaves it unconfirmed for ``LOST_SUBMISSION_SECONDS`` it is lost: the step runs again
        as a new attempt, under a new Job id."""
        since = job.path / UNCONFIRMED_FILE
        if not since.is_file():  # first seen unconfirmed now; touching it again would restart the wait
            since.parent.mkdir(parents=True, exist_ok=True)
            since.touch()
        if time.time() - since.stat().st_mtime < LOST_SUBMISSION_SECONDS:
            return JobStatus(JobState.RUNNING)
        return JobStatus(
            JobState.FAILED, f"{JOB_LOST}: the worker never confirmed the Job's submission", 0.0, JOB_LOST
        )

    def _failure(self, handle: Any, snapshot: Any) -> str:
        """The controller's error and the last lines of the Job's log, secret-looking values masked."""
        error = snapshot.error
        reason = f"{error.code}: {error.message}" if error is not None else "no error reported"
        exit_code = "" if snapshot.exit_code is None else f" (exit code {snapshot.exit_code})"
        try:
            logs = self._site.compute.call(
                lambda controller: controller.logs(handle, tail=LOG_LINES, max_bytes=LOG_BYTES)
            )
            tail = masked_tail(logs.text)
        except KhaiError as unread:
            tail = f"its log could not be read ({unread.code})"
        return f"{reason}{exit_code}" + (f"; its last output: {tail}" if tail else "")

    def _gpu_seconds(self, job: JobFolder) -> float:
        """``usage.gpu_seconds`` of ``result.json``; 0 when it reports none."""
        path = job.outputs / RESULT_FILE
        result = json.loads(path.read_text()) if path.is_file() else {}
        return float((result.get("usage") or {}).get("gpu_seconds") or 0.0)

    def _timing(self, job: JobFolder, handle: Any) -> Mapping[str, Any] | None:
        """The ended Job's ``JobResult.timing`` (its worker's phase measures and the
        request/result sizes), saved in its folder so a repeated ``status`` never asks the
        worker again; None when the worker kept none or cannot be read."""
        path = job.path / TIMING_FILE
        try:
            if path.is_file():
                return json.loads(path.read_text())
        except (OSError, ValueError):
            pass
        try:
            result = self._site.compute.call(lambda controller: controller.result(handle))
        except KhaiError:
            return None
        timing = getattr(result, "timing", None)
        timing = timing.to_dict() if timing is not None else None
        if timing is None:
            return None
        try:
            path.write_text(json.dumps(timing))
        except OSError:
            pass
        return timing


def _stage_code_input(source: Path, target: Path, sha256: str) -> None:
    """Stage a ``run_code`` input as its own file, verified to digest to ``sha256`` — never a link
    to the cache inode: the Job's workspace is the bytes it was approved on, whatever a shared
    inode later holds. A file already staged is verified again and refused when it shares
    ``source``'s inode (an earlier, non-private stage — its bytes could change under it), so a
    retried stage never keeps drift. The copy is a uniquely named temporary file the verified,
    regular ``source`` is streamed into while hashing; it publishes whole by a link that never
    overwrites. ``code_input_not_regular``: ``source`` or the inputs folder is no regular file;
    ``code_input_changed``: the staged bytes do not digest to ``sha256``, or a staged file
    shares its inode."""
    if target.parent.is_symlink():
        raise ValidationError(
            "code_input_not_regular", "A run_code input's folder is a link"
        )
    if os.path.lexists(target):
        _checked_code_input(target, sha256)
        _private_code_input(source, target)
        return
    descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=f"{target.name}.")
    temporary = Path(name)
    try:
        try:
            os.fchmod(descriptor, 0o644)
            _stream_code_input(source, descriptor, sha256)
        finally:
            os.close(descriptor)
        try:
            os.link(temporary, target)  # publish whole; never overwrite what is already there
        except FileExistsError:
            _checked_code_input(target, sha256)
            _private_code_input(source, target)
        else:
            _checked_code_input(target, sha256)
    finally:
        temporary.unlink(missing_ok=True)


def _private_code_input(source: Path, target: Path) -> None:
    """Refuse ``target`` when it shares ``source``'s inode — a staged input must be private
    bytes, never a hard link to the file it was staged from (a retried stage of a once-linked
    file keeps no alias the cache could change under it). ``code_input_changed``."""
    if os.path.samefile(source, target):
        raise ConflictError(
            "code_input_changed",
            "A run_code input shares its source's inode: the staged file is not private",
        )


def _stream_code_input(source: Path, descriptor: int, sha256: str) -> None:
    """Stream ``source`` — a regular file, opened without following links — into ``descriptor``
    while hashing its bytes; ``code_input_not_regular`` when it is none, ``code_input_changed``
    when they do not digest to ``sha256``."""
    try:
        source_fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise ValidationError(
            "code_input_not_regular", "A run_code input is not a regular file"
        ) from None
    with os.fdopen(source_fd, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValidationError(
                "code_input_not_regular", "A run_code input is not a regular file"
            )
        hashed = hashlib.sha256()
        while chunk := file.read(1024 * 1024):
            hashed.update(chunk)
            while chunk:
                written = os.write(descriptor, chunk)
                chunk = chunk[written:]
    if hashed.hexdigest() != sha256:
        raise ConflictError(
            "code_input_changed",
            "A run_code input's staged bytes do not digest to the sha256 it is staged as",
        )


def _checked_code_input(path: Path, sha256: str) -> None:
    """Refuse ``path`` unless it is a regular file (opened without following links) whose bytes
    digest to ``sha256``: ``code_input_not_regular``, ``code_input_changed``."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise ValidationError(
            "code_input_not_regular", "A run_code input is not a regular file"
        ) from None
    with os.fdopen(descriptor, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValidationError(
                "code_input_not_regular", "A run_code input is not a regular file"
            )
        digest = hashlib.sha256()
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise ConflictError(
                "code_input_changed",
                "A run_code input's staged bytes do not digest to the sha256 it is staged as",
            )


def _submitted_with(job: JobFolder) -> SiteFiles:
    """The files the Job was submitted with: through S3 when its folder says where its outputs come
    back from (``TRANSFERS_FILE``), else its site's."""
    site = job.site
    if (job.path / TRANSFERS_FILE).is_file():
        return TransferredFiles(replace(site, files=TransferredFiles))
    return site.files(site)


def sweep_jobs(
    jobs_dir: Path,
    retention: Mapping[str, Any],
    min_free_gb: float,
    *,
    free_bytes: Callable[[Path], float] | None = None,
    clock: Callable[[], float] = time.time,
) -> list[Path]:
    """The retention sweep of a site's Job folders (``retention.jobs_days`` and ``margin_gb`` GB
    of 10^9 bytes over ``min_free_gb``): ended Jobs' folders older than the days go, then the
    oldest until the disk under ``jobs_dir`` has the margin free again. An ended Job's folder is
    safe to remove once the runner marked it ``collected`` — its outputs are cached, verified, and
    its outcome is recorded on the submission record — a terminal Job whose outputs were not
    collected yet, nothing nonterminal, no deliveries, no store is touched.
    ``free_bytes``: the bytes free under a path (``shutil.disk_usage``); returns the folders removed.
    """
    free = free_bytes or (lambda path: shutil.disk_usage(path).free)
    ended = sorted(
        (folder for folder in jobs_dir.iterdir() if folder.is_dir() and _sweepable(folder)),
        key=lambda folder: folder.stat().st_mtime,
    )
    cutoff = clock() - float(retention["jobs_days"]) * 86400
    floor = (min_free_gb + float(retention["margin_gb"])) * 1e9
    removed = []
    for folder in ended:  # oldest first
        if folder.stat().st_mtime <= cutoff or free(jobs_dir) < floor:
            shutil.rmtree(folder, ignore_errors=True)
            removed.append(folder)
    if removed:
        log_event(
            _LOGGER, "gear.jobs_swept", jobs_dir=str(jobs_dir), removed=len(removed),
            folders=[folder.name for folder in removed],
        )
    return removed


def _sweepable(folder: Path) -> bool:
    """Whether a Job folder is safe to remove: the runner collected every output of the ended Job
    into its cache and recorded the outcome on the submission record (``COLLECTED_FILE`` in the
    folder, written by ``job_client``'s collect once both are done — a later run answers from the
    record, never from the folder)."""
    return (folder / COLLECTED_FILE).is_file()
