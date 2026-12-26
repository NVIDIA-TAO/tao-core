# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program in a container on a worker (``type: docker``).

Every try has a container of its own, so it sees its own files and the GPUs booked for it, and nothing else:

1. ``start`` asks the worker whether it is ready: the image, the GPUs, the space on its disk.
2. It opens the container, in which nothing runs yet, and gives the worker the files that it lacks.
3. It starts the program in the container.
4. ``poll`` looks whether the program still runs, and now and then saves its log and how far it is.
   ``outputs`` brings back what it made and closes the container.
5. ``cancel`` asks a program that knows how to end by itself, and stops the container.

A program that a worker may have started is never started a second time in the same try.

What the program is, and how its answer is read, is the business of a ``Task``: ``command:`` and ``job:`` on a
card each have one.
"""

import json
import logging
import shutil
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from khai.core.contracts.jobs import ContainerSpec, JobState
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.validation import atomic_json
from khai.core.errors import KhaiError
from khai.core.workflow.names import Cause, StepState
from khai.harness.logs import log_event
from khai.harness.masking import loggable, masked_tail
from khai.harness.workflow.containers import NO_ANSWER, Container, NotConfirmed, Seen, try_name
from khai.harness.workflow.files import (
    INPUTS,
    OUTPUTS,
    NotMoved,
    ObjectStorage,
    SharedFolders,
    StepFiles,
)
from khai.harness.workflow.site_containers import SiteContainers
from khai.harness.workflow.steps import (
    LOG_FILE,
    PROGRESS_FILE,
    StepCall,
    StepDeferred,
    StepFailed,
    StepStatus,
)
from khai.harness.workflow.store import StepKey
from khai.harness.workflow.values import check_outputs

_LOGGER = logging.getLogger(__name__)

# Files in the try's folder of the plan, which no container sees:
RECORD_VERSION = 1  # the schema of the first two
CONTAINER_FILE = "container.json"  # the container's name, and how its files reach the worker
COLLECTED_FILE = "collected.json"  # the outputs, once they are saved here
PROGRESS_FIELDS = ("t", "phase", "step", "of", "epoch", "metrics", "message")  # what a program may tell
UNCONFIRMED_SECONDS = 30.0  # how long a connected worker may leave open whether it got the program
FETCH_PAUSES = (10.0, 60.0, 300.0)  # seconds between tries to bring the outputs back
KILLED = 137  # the exit code of a program that was killed
OUT_OF_TIME = "budget_exhausted"  # why the worker stopped the container: its program ran too long


@dataclass(frozen=True)
class Program:
    """What runs in the container: its command, its environment variables (no secret among them), and the
    names of the ``secrets`` that the worker asks the gateway for when the program starts.

    ``progress``: the file in the step's own folder to which the program adds a line of JSON now and then,
    with some of ``PROGRESS_FIELDS``. ``cancel``: the file there that it looks for, and ends by itself once it
    is there. None: it does not know such a file."""

    argv: tuple[str, ...]
    environment: Mapping[str, str] = field(default_factory=dict)
    secrets: tuple[str, ...] = ()
    progress: str | None = None
    cancel: str | None = None


class Task(Protocol):
    """What a container step runs, and how its answer is read."""

    report: str | None  # the output in which a program that failed says why, if it writes one

    def program(self, call: StepCall, files: StepFiles, worker: WorkerRegistration) -> Program:
        """The program of a try, with every file it reads put into ``files``; the same one each time it is
        asked. ``StepFailed`` (``bad_request``) when the inputs or settings do not fit."""
        ...

    def outputs(self, call: StepCall, folder: Path) -> Mapping[str, Any]:
        """The card's outputs from what the program wrote to its outputs folder, here ``folder``, with every
        file in the file store. ``StepFailed`` (``bad_output``) when they are wrong."""
        ...

    def failure(self, call: StepCall, report: Path | None, exit_code: int) -> StepFailed | None:
        """Why the program failed, from its own ``report`` (None: it wrote none); None when that says
        nothing."""
        ...


class DockerSteps:
    """Runs programs in the ``containers`` of a site. ``tasks``: what runs, by the field of the card's task
    that says it (``command``, ``job``)."""

    def __init__(self, containers: SiteContainers, tasks: Mapping[str, Task]) -> None:
        self.containers, self.site, self.tasks = containers, containers.site, tasks
        self._unconfirmed: dict[StepKey, float] = {}  # since when it is open whether a program was started
        self._news: dict[StepKey, float] = {}  # when a running program told how it goes
        self._lost: set[StepKey] = set()  # tries whose worker was given up

    # ---- what the engine calls ---------------------------------------------------------------------------
    def start(self, call: StepCall) -> None:
        """Open the container, give the worker the files and start the program."""
        container = self.containers.of(call)
        try:
            with self._told(call):
                self._start(call, container)
        except StepDeferred:
            self.containers.let_go(call, container)  # the next start may be elsewhere
            raise

    def poll(self, call: StepCall) -> StepStatus:
        """Where the program is. When it failed, the status says why."""
        container = self.containers.of(call)
        with self._told(call):
            try:
                seen = container.look()
            except NotConfirmed:
                return self._not_confirmed(call)
            self._unconfirmed.pop(call.key, None)
            if seen is None:
                return StepStatus(StepState.WAITING)
            if not seen.over:
                self._save_news(call, container)
                return _status(call, seen, StepState.RUNNING)
            self._news.pop(call.key, None)
            if seen.job.state is JobState.SUCCEEDED:
                return _status(call, seen, StepState.SUCCEEDED)
            error = self._why(call, container, seen)
        if error.cause is Cause.WORKER_LOST:
            self._lost.add(call.key)
        return _status(call, seen, StepState.FAILED, error)

    def cancel(self, call: StepCall) -> StepStatus:
        """Stop the container, after its program has had a short time to end by itself. One that has ended
        well before the stop has succeeded."""
        container = self.containers.of(call)
        self._news.pop(call.key, None)
        if call.key in self._lost and not self.containers.connected(container.worker_id):
            raise StepFailed(
                Cause.WORKER_LOST,
                f"The worker {container.worker_id} is not connected; it stops the container by itself",
                {"worker_id": container.worker_id},
            )
        with self._told(call):
            self._let_end(call, container)
            container.stop()
            try:
                seen = container.look()
            except NotConfirmed:
                seen = None  # and now it cannot start any more
            if seen is not None:
                self._save_log(call, container)
        shutil.rmtree(self.site.jobs / container.name / INPUTS, ignore_errors=True)
        if seen is None:
            return StepStatus(StepState.CANCELLED)
        succeeded = seen.job.state is JobState.SUCCEEDED
        return _status(call, seen, StepState.SUCCEEDED if succeeded else StepState.CANCELLED)

    def outputs(self, call: StepCall) -> Mapping[str, Any]:
        """Bring back what the program made and close the container."""
        container = self.containers.of(call)
        folder, saved = self.site.jobs / container.name, call.folder / COLLECTED_FILE
        if not saved.is_file():
            with self._told(call):
                self._save_log(call, container)
                self._fetch(call, container)
            outputs = check_outputs(self._task(call).outputs(call, folder / OUTPUTS), call.step.outputs)
            # saved before anything is deleted, so a gateway that stops here loses nothing
            atomic_json(saved, {"schema_version": RECORD_VERSION, "outputs": outputs})
        self.containers.let_go(call, container)
        for name in (INPUTS, OUTPUTS):
            shutil.rmtree(folder / name, ignore_errors=True)
        return _record(saved)["outputs"]

    # ---- starting ----------------------------------------------------------------------------------------
    def _start(self, call: StepCall, container: Container) -> None:
        worker, files = self.containers.worker(call), self._files(call)
        program = self._program(call, files, worker)
        opened = container.is_open()
        way = self._recorded_way(call, container) if opened else None
        way = way or self.containers.way(worker, container)
        profile = self._profile(call, files, way, program)
        if not opened:
            self.containers.check_ready(container, profile)
        way.prepare(files)
        record = {"schema_version": RECORD_VERSION, "container": container.name, "way": way.KIND}
        atomic_json(call.folder / CONTAINER_FILE, record)
        container.open(profile)
        if way.KIND == ObjectStorage.KIND:
            call.say(f"its files, which go to the worker {worker.worker_id}")
        way.send(files, container.move)
        container.run(profile)
        log_event(
            _LOGGER,
            "workflow.program_started",
            plan_id=call.plan_id,
            step=str(call.key),
            container=files.name,
            worker_id=worker.worker_id,
            gpus=list(call.placement.gpus),
            image=profile.image,
            files=way.KIND,
        )

    def _program(self, call: StepCall, files: StepFiles, worker: WorkerRegistration) -> Program:
        """The program of a try. A folder of this site among its inputs is given to it as the path at which
        its container sees the folder."""
        inputs = {
            name: files.translated(value) if name in call.step.folders else value
            for name, value in call.inputs.items()
        }
        return self._task(call).program(replace(call, inputs=inputs), files, worker)

    def _profile(self, call: StepCall, files: StepFiles, way: Any, program: Program) -> ContainerSpec:
        """The container of a try with its program."""
        profile = self.containers.profile(call, way.mounts(files), self.site.user)
        return replace(
            profile,
            argv=way.command(files, program.argv),
            environment={**program.environment, **profile.environment},
            credentials=program.secrets,
            progress_file=program.progress,
            cancel_file=program.cancel,
        )

    def _recorded_way(self, call: StepCall, container: Container) -> SharedFolders | ObjectStorage | None:
        """How files reach the container that the try has already."""
        path = call.folder / CONTAINER_FILE
        record = _record(path) if path.is_file() else {}
        known = record.get("container") == container.name  # a step that waited may be on another worker now
        return self.containers.way_of_kind(record["way"], container) if known else None

    # ---- watching and ending -----------------------------------------------------------------------------
    def _not_confirmed(self, call: StepCall) -> StepStatus:
        """It is open whether the worker got the program. It is not sent again, because it may run."""
        since = self._unconfirmed.setdefault(call.key, time.monotonic())
        worker_id = call.placement.worker_id
        if time.monotonic() - since < UNCONFIRMED_SECONDS:
            return StepStatus(
                StepState.RUNNING, waiting_for=f"the worker {worker_id} to confirm that it got the program"
            )
        raise StepFailed(
            Cause.WORKER_LOST,
            f"The worker {worker_id} never confirmed that it got the program",
            {"worker_id": worker_id},
        )

    def _why(self, call: StepCall, container: Container, seen: Seen) -> StepFailed:
        """Why a program that did not succeed has ended."""
        job, stopped, worker_id = seen.job, seen.project.stop_reason, container.worker_id
        log = self._save_log(call, container)
        said = f"; its last output: {masked_tail(log)}" if log.strip() else ""
        details = {"worker_id": worker_id, "exit_code": job.exit_code}
        if stopped == OUT_OF_TIME:
            return StepFailed(
                Cause.TIMEOUT, f"The step ran longer than {call.limit_seconds:.0f} s and was stopped", details
            )
        full = seen.project.error is not None and seen.project.error.details.get("oom_killed")
        if full or (stopped is None and job.exit_code == KILLED):
            return StepFailed(
                Cause.KILLED,
                f"The worker {worker_id} killed the program, most likely because its memory was full{said}",
                details,
            )
        if stopped is None and job.state is JobState.CANCELLED:  # and then the gateway started again
            return StepFailed(Cause.CANCELLED, "The program ended because KHAI had asked it to", details)
        if stopped is not None or job.state is JobState.UNKNOWN:
            reason = stopped or (job.error.code if job.error else "its container was stopped")
            return StepFailed(
                Cause.WORKER_LOST,
                f"The worker {worker_id} lost the program ({reason}){said}",
                {**details, "reason": reason},
            )
        if job.exit_code is None:  # it never started: the gateway did not give the worker its key
            return StepFailed(
                Cause.WORKER_NOT_READY,
                f"Worker {worker_id}: {job.error.message} ({job.error.code})",
                {**details, "code": job.error.code},
            )
        own = self._own_reason(call, container, job.exit_code)
        if own is not None:
            return StepFailed(own.cause, own.message, {**details, **own.details})
        return StepFailed(
            Cause.PROGRAM_ERROR, f"The program ended with exit code {job.exit_code}{said}", details
        )

    def _own_reason(self, call: StepCall, container: Container, exit_code: int) -> StepFailed | None:
        """What the program itself says about its failure."""
        task, report = self._task(call), None
        if task.report is not None:
            try:
                way = self._recorded_way(call, container)
                report = way.fetch_one(self._files(call), task.report, container.move)
            except (KhaiError, StepFailed) as error:  # its container may be gone: then only the log tells
                _LOGGER.info("The failed step %s left no report: %s", call.key, error)
        return task.failure(call, report, exit_code)

    def _fetch(self, call: StepCall, container: Container) -> None:
        """Bring the outputs to this machine. The work is done, so a problem with the object storage or a
        worker that starts again does not end the step at once."""
        way, files, reason = self._recorded_way(call, container), self._files(call), ""
        for pause in (*FETCH_PAUSES, 0.0):
            try:
                return way.fetch(files, container.move)
            except NotMoved as error:
                reason = error.reason
            except KhaiError as error:
                if error.code in NO_ANSWER:
                    raise
                reason = error.code
            _LOGGER.warning("The outputs of the step %s did not arrive: %s", call.key, reason)
            if call.stopping.wait(pause):
                raise StepFailed(Cause.CANCELLED, "The step was stopped before its outputs were here")
        raise StepFailed(
            Cause.WORKER_NOT_READY,
            f"The outputs did not get from the worker {container.worker_id} to the gateway ({reason})",
            {"worker_id": container.worker_id, "reason": reason},
        )

    def _let_end(self, call: StepCall, container: Container) -> None:
        """Give a program that knows how a short time to end by itself. Its log then says where it was."""
        try:
            if not container.ask_to_end():
                return
            deadline = time.monotonic() + self.site.ending_seconds
            while not ((seen := container.look()) and seen.over) and time.monotonic() < deadline:
                time.sleep(container.poll_seconds)
        except NotConfirmed:
            return

    def _save_news(self, call: StepCall, container: Container) -> None:
        """Save now and then how far a running program is, and its log. What cannot be read costs nothing."""
        now = time.monotonic()
        if now - self._news.setdefault(call.key, now) < self.site.news_seconds:
            return
        self._news[call.key] = now
        try:
            progress = _progress(container.progress())
        except KhaiError as error:
            _LOGGER.info("How far the step %s is cannot be read: %s", call.key, error.code)
            if error.code in NO_ANSWER:
                return  # the next look tells what has become of the worker
            progress = None
        if progress:
            atomic_json(call.folder / PROGRESS_FILE, progress)
        self._save_log(call, container)

    def _save_log(self, call: StepCall, container: Container) -> str:
        """Save what the program has printed so far with the plan; its text. A log that cannot be read costs
        nothing: the one that was saved before stays."""
        path = call.folder / LOG_FILE
        try:
            text = container.log()
        except KhaiError as error:
            _LOGGER.info("The log of the step %s cannot be read: %s", call.key, error.code)
            return path.read_text() if path.is_file() else ""
        path.parent.mkdir(parents=True, exist_ok=True)
        newer = path.with_name(f".{path.name}.part")  # somebody may read the log now
        newer.write_text(text)
        newer.replace(path)
        return text

    # ---- small helpers -----------------------------------------------------------------------------------
    def _task(self, call: StepCall) -> Task:
        return self.tasks["job" if "job" in call.step.task else "command"]

    def _files(self, call: StepCall) -> StepFiles:
        return StepFiles(try_name(call), self.site.inside, self.site.folders)

    @contextmanager
    def _told(self, call: StepCall) -> Iterator[None]:
        """An error of the compute, as the engine knows it. Remembers a worker that is given up."""
        try:
            with self.containers.told(call):
                yield
        except StepFailed as error:
            if error.cause is Cause.WORKER_LOST:
                self._lost.add(call.key)
            raise


def _status(call: StepCall, seen: Seen, state: StepState, error: StepFailed | None = None) -> StepStatus:
    """The status with the time that the program has run: the worker's own count for a program with GPUs, else
    the time since it was started."""
    if call.placement.gpus:
        seconds = seen.project.execution_seconds
    else:
        started = datetime.fromisoformat(seen.job.created_at)
        ended = datetime.fromisoformat(seen.job.updated_at) if state.ended else datetime.now(started.tzinfo)
        seconds = max((ended - started).total_seconds(), 0.0)
    return StepStatus(state, seconds, seen.project.accounting_uncertain, error)


def _progress(line: str | None) -> dict[str, Any]:
    """What a program told in a ``line`` of its progress file, as people and agents see it: bounded, and its
    secrets masked. Empty when the line is not in the right form."""
    try:
        told = json.loads(line or "null", parse_constant=lambda number: None)
    except ValueError:
        return {}
    if not isinstance(told, dict):
        return {}
    return loggable({name: told[name] for name in PROGRESS_FIELDS if told.get(name) is not None})


def _record(path: Path) -> dict[str, Any]:
    """One of the runner's own files."""
    record = json.loads(path.read_text())
    if record["schema_version"] != RECORD_VERSION:
        raise StepFailed(Cause.WORKER_NOT_READY, f"Another version of KHAI wrote {path}")
    return record


__all__ = ["DockerSteps", "Program", "Task"]
