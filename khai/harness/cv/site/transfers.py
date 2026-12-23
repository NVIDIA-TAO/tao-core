# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What moving a site's files through S3 needs, for a worker that shares no folder with the gateway.

The object URL of each file under ``execution.transfers_url``; the bucket record (``OBJECTS_FILE``:
what the gateway uploaded and what each worker instance holds); the deliveries that give a worker
the files a Job reads (``deliver``); the transfers check's probe (``check_transfers``); the
transfers-only Jobs both run as (``run_transfers_job``). The worker's registration and a plan
Project's key, which every Job of a site needs, are here too.
"""

import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec
from khai.core.contracts.jobs import (
    MAX_JOB_TRANSFERS,
    BindMount,
    JobKey,
    JobSpec,
    ObjectTransfer,
    TransferDirection,
)
from khai.core.contracts.jobs import JobState as ComputeState
from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.cv.container import INPUTS_DIR, Root
from khai.core.cv.validation import atomic_json, file_sha256
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import CapabilityError, KhaiError, ProviderError, SchemaVersionError, ValidationError
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.stores import ContainerPaths
from khai.harness.logs import log_event

if TYPE_CHECKING:
    from khai.harness.cv.site.site import ExecutionSite

_LOGGER = logging.getLogger(__name__)
CALL_SECONDS = 120.0  # one controller call, beyond a Job start's own waits
PROBE_FOLDER = "khai-probe"  # <transfers URL>khai-probe/<id>: the transfers check's probe objects
PROBE_BYTES = 32
PROBE_SECONDS = 120.0  # how long the probe Job, or a failed Job's report upload, may take once submitted
TRANSFERS_RUN = "transfers"  # the run id of the transfers-only Jobs: the probe, deliveries, reports
OBJECTS_FILE = "objects.json"  # <execution.root>/objects.json: what the bucket and each worker hold
RECORDS_VERSION = 1  # the schema of OBJECTS_FILE and TRANSFERS_FILE
UNTRANSFERABLE = frozenset("%?#\\")  # what an object URL's key cannot hold
_OBJECTS_LOCK = threading.Lock()  # one change of a site's ``OBJECTS_FILE`` at a time in this process
_SHA256 = re.compile(r"[0-9a-f]{64}")


def worker_target(controller: Any, worker_id: str | None) -> str:
    """The target of ``worker_id``'s plugin on ``controller`` (the plugin whose ``worker_id`` it is;
    a controller of one worker has it whatever the id); the first target for None.
    ``compute_worker_unavailable`` for a worker the controller does not drive."""
    plugins = controller.plugins
    if worker_id is None or len(plugins) == 1:
        return next(iter(plugins))
    for target, plugin in plugins.items():
        if getattr(plugin, "worker_id", None) == worker_id:
            return target
    raise ProviderError(
        "compute_worker_unavailable",
        f"Worker {worker_id} is not one of the workers the compute drives",
        {"worker_id": worker_id},
        retryable=True,
    )


def registered_worker(site: "ExecutionSite") -> WorkerRegistration:
    """The site's worker (``ExecutionSite.worker``) as registered now (a restarted worker has a new
    ``instance_id``), waited for up to the compute's worker wait."""
    wait = site.compute.timings.worker_wait_seconds

    async def registration(controller: Any) -> WorkerRegistration:
        plugin = controller.plugins[worker_target(controller, getattr(site, "worker", None))]
        return await plugin.listener.wait_for_worker(plugin.worker_id, timeout_seconds=wait)

    return site.compute.call(registration, wait + CALL_SECONDS)


def plan_project(controller: Any, plan_id: str, project_id: str, worker_id: str | None = None) -> ProjectKey:
    """The key of a plan Project on ``worker_id``'s target of ``controller`` (its scope; the first
    target for None)."""
    target = worker_target(controller, worker_id)
    return ProjectKey(scope=controller.scope, target_id=target, plan_id=plan_id, project_id=project_id)


def roots(site: "ExecutionSite") -> Mapping[str, str]:
    """The containers' roots (``packs.container.roots`` of the CV defaults)."""
    return site.context.defaults["packs"]["container"]["roots"]


def roots_folder(site: "ExecutionSite") -> PurePosixPath:
    """The folder of the containers' roots (``/khai``)."""
    return PurePosixPath(roots(site)[Root.JOBS.value]).parent


def object_url(site: "ExecutionSite", path: PurePosixPath) -> str:
    """The object URL, under ``execution.transfers_url``, of what mounts mode puts at the container
    path ``path``."""
    return site.execution.transfers_url + path.relative_to(roots_folder(site)).as_posix()


def url_of(site: "ExecutionSite", path: Path | str) -> str:
    """The object URL, under ``execution.transfers_url``, of a file of this site (in its Job
    folders, a store or a pack folder)."""
    return object_url(site, PurePosixPath(ContainerPaths(site.mounts).translate(str(path))))


def check_transfers(site: "ExecutionSite", project: ProjectSpec, url: str) -> str | None:
    """None when the worker downloads an object the gateway put under the object URL prefix
    ``url``, else why not (an error code).

    The probe is a new random object under ``<url>khai-probe/``, uploaded with the gateway's
    credentials (the compute's ``uploads``; ``transfers_unsupported`` without them), then
    downloaded by a transfers-only Job in ``project`` (opened when needed, left open) with a
    presigned URL the gateway signs, its size and SHA-256 checked.
    """
    try:
        download = _put_probe(site, url)
    except KhaiError as error:
        return error.code
    job = transfers_job_spec(project.key, download.url.rsplit("/", 1)[1], (download,))
    return run_transfers_job(site, starting(site, project, job), PROBE_SECONDS)


def _put_probe(site: "ExecutionSite", url: str) -> ObjectTransfer:
    """A new random probe object put under ``<url>khai-probe/`` with the gateway's credentials, as
    the download that must find it (its size and SHA-256)."""
    name, content = uuid.uuid4().hex, secrets.token_bytes(PROBE_BYTES)
    probe_url = f"{url}{PROBE_FOLDER}/{name}"
    with tempfile.TemporaryDirectory(prefix="khai-probe-") as folder:
        path = Path(folder) / name
        path.write_bytes(content)
        moved(site, site.compute.uploads, {probe_url: path}, CALL_SECONDS)
    return ObjectTransfer(
        direction=TransferDirection.DOWNLOAD,
        url=probe_url,
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
    )


def store_files(site: "ExecutionSite", values: Iterable[str]) -> dict[ObjectTransfer, Path]:
    """The files of the stores and pack folders under the host paths among ``values`` (``hashed_files``),
    each as the download that gives it to the worker: its object URL, SHA-256 and size."""
    found = {}
    for value in values:
        mount = mount_of(site.paths.mounts, value)
        if mount is None:
            continue
        for path, (sha256, size) in hashed_files(site, value, mount).items():
            url = url_of(site, path)
            download = ObjectTransfer(
                direction=TransferDirection.DOWNLOAD, url=url, sha256=sha256, size_bytes=size
            )
            found[download] = path
    return found


def hashed_files(site: "ExecutionSite", value: str, mount: BindMount) -> dict[Path, tuple[str, int]]:
    """The files under the host path ``value`` of ``mount`` (itself, or every file under the
    folder, links followed within the mount) with their SHA-256 and size: the recorded ones while
    a file's size and mtime are those it had when it was hashed, else hashed now and recorded.
    ``path_outside_stores`` for a link out of the mount; ``untransferable_store_file`` for a name an
    object URL cannot hold."""
    cached = _objects(site)["files"]
    root, files, fresh = Path(mount.source).resolve(), {}, {}
    for path in _files_under(Path(value)):
        if not path.resolve().is_relative_to(root):
            raise ValidationError(
                ErrorCode.PATH_OUTSIDE_STORES.value,
                f"{path} links outside its store or pack folder {mount.source}",
                {"path": str(path), "store": mount.source},
            )
        if set(str(path.relative_to(mount.source))) & UNTRANSFERABLE:
            characters = "".join(sorted(UNTRANSFERABLE))
            raise ValidationError(
                "untransferable_store_file",
                f"{path} cannot go through S3: an object name cannot hold any of {characters}",
                {"path": str(path)},
            )
        stat, known = path.stat(), cached.get(str(path), {})
        if (known.get("size"), known.get("mtime_ns")) != (stat.st_size, stat.st_mtime_ns):
            known = fresh[str(path)] = {
                "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": file_sha256(path)
            }
        files[path] = (known["sha256"], known["size"])
    if fresh:
        _record(site, lambda kept: kept["files"].update(fresh))
    return files


def deliver(
    site: "ExecutionSite",
    project: ProjectSpec,
    objects: Mapping[ObjectTransfer, Path | None],
    control: Any = None,
) -> None:
    """Give the worker ``objects`` (each download and the local file behind it; None: an object a
    worker published, which the bucket holds and the gateway does not), in batches of at
    most ``MAX_JOB_TRANSFERS``: uploaded with the gateway's credentials where the bucket lacks them,
    then downloaded where the worker's instance lacks them by transfers-only Jobs in ``project``
    (``OBJECTS_FILE`` records each batch). A batch the worker cannot download is uploaded again and
    tried once more (the bucket may have lost it); then ``worker_delivery_failed`` with the reason,
    the batch forgotten. ``control``: a run's cancel, checked before each batch.
    """
    worker, record = registered_worker(site), _objects(site)
    uploaded = record["uploaded"]
    uploads = [transfer for transfer in objects if uploaded.get(transfer.url) != transfer.sha256]
    for batch in _batches(uploads, MAX_JOB_TRANSFERS):
        if control is not None:
            control.check_cancelled()
        _upload(site, batch, objects)
    held = _held(_objects(site), worker)
    missing = [transfer for transfer in objects if held.get(transfer.url) != transfer.sha256]
    for batch in _batches(missing, MAX_JOB_TRANSFERS):
        reason = _delivered(site, project, batch, control)
        if reason is not None:
            _upload(site, batch, objects)
            reason = _delivered(site, project, batch, control)
        if reason is not None:
            _record(site, lambda kept: _forget(kept, worker, batch))
            raise ProviderError(
                "worker_delivery_failed",
                f"Worker {worker.worker_id} could not download the files a Job reads from"
                f" {site.execution.transfers_url} ({reason})",
                {"worker_id": worker.worker_id, "reason": reason},
                retryable=True,
            )
        _record(site, lambda kept: _held(kept, worker).update({t.url: t.sha256 for t in batch}))
    if uploads or missing:
        log_event(
            _LOGGER,
            "gear.files_delivered",
            worker_id=worker.worker_id,
            uploaded=len(uploads),
            delivered=len(missing),
        )


def _upload(
    site: "ExecutionSite", batch: tuple[ObjectTransfer, ...], objects: Mapping[ObjectTransfer, Path | None]
) -> None:
    """Upload ``batch`` from the files behind it (``objects``) and record it uploaded;
    ``published_object_lost`` for a published object the bucket lacks (the gateway has no copy:
    the step that produced it runs again)."""
    lost = [transfer.url for transfer in batch if objects[transfer] is None]
    if lost:
        _record(site, lambda kept: [kept["uploaded"].pop(url, None) for url in lost])
        raise ProviderError(
            "published_object_lost",
            f"The bucket lacks {lost[0]}, an output a worker published; run the step that produced it again",
            {"urls": lost},
            retryable=True,
        )
    moved(site, site.compute.uploads, {transfer.url: objects[transfer] for transfer in batch})
    _record(site, lambda kept: kept["uploaded"].update({t.url: t.sha256 for t in batch}))


def _delivered(
    site: "ExecutionSite", project: ProjectSpec, batch: tuple[ObjectTransfer, ...], control: Any
) -> str | None:
    """None once a transfers-only Job in ``project`` downloaded ``batch`` on the worker, else why not."""
    job = transfers_job_spec(project.key, f"deliver-{uuid.uuid4().hex[:16]}", batch)
    return run_transfers_job(site, starting(site, project, job), _transfer_seconds(site), control)


def inputs(site: "ExecutionSite", folder: Path) -> dict[ObjectTransfer, Path]:
    """The inputs staged in a Job folder (``inputs/<sha256>``), each as the download that gives it
    to the worker, by content, in the inputs every Job shares there."""
    return {
        ObjectTransfer(
            direction=TransferDirection.DOWNLOAD,
            url=object_url(site, roots_folder(site) / INPUTS_DIR / path.name),
            sha256=path.name,
            size_bytes=path.stat().st_size,
        ): path
        for path in sorted((folder / INPUTS_DIR).iterdir())
        if _SHA256.fullmatch(path.name)
    }


def parts(record: Mapping[str, Any]) -> tuple[ObjectTransfer, ...]:
    """The downloads that give a worker the parts of a published object (its remote record:
    ``{sha256, size, parts: [{url, sha256, size}]}``), each checked by SHA-256 and size."""
    return tuple(
        ObjectTransfer(
            direction=TransferDirection.DOWNLOAD, url=part["url"], sha256=part["sha256"], size_bytes=part["size"]
        )
        for part in record["parts"]
    )


def published(site: "ExecutionSite", index: Mapping[str, Any], prefix: str) -> None:
    """Record a Job's published outputs (``index``: path -> ``{sha256, size, parts: [{name, sha256,
    size}]}`` under the object URL ``prefix``): the bucket holds every part, and the site's worker
    (the one the Job ran on) holds every part and each whole output in the inputs every Job shares."""
    worker, shared = registered_worker(site), object_url(site, roots_folder(site) / INPUTS_DIR)

    def change(kept: dict[str, Any]) -> None:
        held = _held(kept, worker)
        for entry in index.values():
            for part in entry["parts"]:
                kept["uploaded"][prefix + part["name"]] = part["sha256"]
                held[prefix + part["name"]] = part["sha256"]
            held[f"{shared}/{entry['sha256']}"] = entry["sha256"]

    _record(site, change)


def starting(site: "ExecutionSite", project: ProjectSpec, job: JobSpec) -> Callable[[Any], Awaitable[Any]]:
    """How ``job`` starts in ``project``: in its open generation, opened when needed."""
    timings = site.compute.timings
    return lambda controller: controller.start_job(
        project,
        job,
        ready_seconds=timings.project_ready_seconds,
        submit_seconds=timings.submit_seconds,
        poll_seconds=timings.poll_seconds,
    )


def run_transfers_job(
    site: "ExecutionSite", start: Callable[[Any], Awaitable[Any]], seconds: float, control: Any = None
) -> str | None:
    """Run a transfers-only Job (``start(controller)`` submits it) until it ends, waited at most
    ``seconds`` once submitted (``control``: a run's cancel, checked meanwhile); None once it
    succeeded, else why not (an error code)."""
    timings = site.compute.timings
    try:
        handle = site.compute.call(
            start, timings.project_ready_seconds + timings.submit_seconds + CALL_SECONDS
        )
        deadline = time.monotonic() + seconds

        async def observed(controller: Any) -> Any:
            return await controller.get(handle)

        while not (snapshot := site.compute.call(observed)).state.terminal:
            if control is not None:
                control.check_cancelled()
            if time.monotonic() > deadline:
                return "transfers_timeout"
            time.sleep(timings.poll_seconds)
    except RunCancelled:
        raise
    except KhaiError as error:
        return error.code
    if snapshot.state is ComputeState.SUCCEEDED:
        return None
    return snapshot.error.code if snapshot.error is not None else snapshot.state.value


def moved(site: "ExecutionSite", move: Any, files: Mapping[str, Path], seconds: float | None = None) -> None:
    """``move`` (the compute's ``uploads`` or ``downloads``: the gateway's own credentials) of
    ``files`` (object URL -> local file), on the compute's loop, waited at most ``seconds`` (None:
    as long as a Job's files may take); ``transfers_unsupported`` without it."""
    if not files:
        return
    if move is None:
        raise CapabilityError("transfers_unsupported", "The gateway cannot move objects to or from S3")
    site.compute.call(lambda _controller: move(files), seconds or _transfer_seconds(site))


def _transfer_seconds(site: "ExecutionSite") -> float:
    """How long the files of one Job may take to move: a Job's timeout (``execution.timeout_s``)."""
    return float(site.context.defaults["execution"]["timeout_s"])


def _objects(site: "ExecutionSite") -> dict[str, Any]:
    """The site's ``OBJECTS_FILE``: the SHA-256 of its files (``files``: host path -> size and mtime
    when hashed, SHA-256), what the gateway uploaded (``uploaded``: object URL -> SHA-256) and what
    each worker instance holds (``workers``: worker id -> its ``instance_id`` and ``held`` object
    URL -> SHA-256)."""
    path = site.execution.root / OBJECTS_FILE
    if not path.is_file():
        return {"schema_version": RECORDS_VERSION, "files": {}, "uploaded": {}, "workers": {}}
    return versioned(json.loads(path.read_text()), path)


def _record(site: "ExecutionSite", change: Callable[[dict[str, Any]], Any]) -> None:
    """Save the site's ``OBJECTS_FILE`` with ``change`` applied, one change at a time in this
    process."""
    with _OBJECTS_LOCK:
        record = _objects(site)
        change(record)
        atomic_json(site.execution.root / OBJECTS_FILE, record)


def transfers_job_spec(project: ProjectKey, name: str, transfers: tuple[ObjectTransfer, ...]) -> JobSpec:
    """The transfers-only Job ``name`` in the Project ``project``, its ``transfers`` run in order."""
    execution = ExecutionRef(
        plan_id=project.plan_id, project_id=project.project_id, run_id=TRANSFERS_RUN, job_id=name
    )
    return JobSpec(
        key=JobKey(scope=project.scope, target_id=project.target_id, execution=execution),
        submission_key=name,
        pre_transfers=transfers,
    )


def _batches(items: list[Any], size: int) -> list[tuple[Any, ...]]:
    """``items`` in order, ``size`` at a time."""
    return [tuple(items[start : start + size]) for start in range(0, len(items), size)]


def versioned(record: dict[str, Any], path: Path) -> dict[str, Any]:
    """``record``, read from ``path``, when this gateway reads its schema (``RECORDS_VERSION``);
    ``unsupported_schema_version`` for a newer one."""
    version = record.get("schema_version", RECORDS_VERSION)
    if version != RECORDS_VERSION:
        raise SchemaVersionError(
            "unsupported_schema_version",
            f"{path} has schema version {version}; this gateway reads version {RECORDS_VERSION}",
            {"path": str(path), "schema_version": version},
        )
    return record


def strings(value: Any) -> Iterator[str]:
    """Every string of a Job request, artifact references (mappings with a ``sha256``) left out, as
    ``ContainerPaths.translate`` reads it."""
    if isinstance(value, Mapping):
        if "sha256" not in value:
            for item in value.values():
                yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str):
        yield value


def mount_of(mounts: Iterable[BindMount], value: str) -> BindMount | None:
    """The mount whose source holds the absolute host path ``value``, or None."""
    if not value.startswith("/"):
        return None
    path = PurePosixPath(value)
    return next((mount for mount in mounts if path.is_relative_to(PurePosixPath(mount.source))), None)


def _files_under(path: Path, ancestors: frozenset[str] = frozenset()) -> Iterator[Path]:
    """``path`` when it is a file, else every file under the folder in order, links followed (a folder
    never into itself); nothing for a missing path."""
    if path.is_file():
        yield path
        return
    real = os.path.realpath(path)
    if not path.is_dir() or real in ancestors:
        return
    for child in sorted(path.iterdir()):
        yield from _files_under(child, ancestors | {real})


def _held(record: dict[str, Any], worker: WorkerRegistration) -> dict[str, str]:
    """What ``worker``'s instance holds in its data directory (object URL -> SHA-256), as ``record`` (an
    ``OBJECTS_FILE``) says: nothing known for an instance it has not seen."""
    entry = record["workers"].get(worker.worker_id)
    if entry is None or entry["instance_id"] != worker.instance_id:
        entry = record["workers"][worker.worker_id] = {"instance_id": worker.instance_id, "held": {}}
    return entry["held"]


def _forget(record: dict[str, Any], worker: WorkerRegistration, transfers: Iterable[ObjectTransfer]) -> None:
    """``record`` without the uploads of ``transfers`` nor ``worker``'s copies of them."""
    held = _held(record, worker)
    for transfer in transfers:
        record["uploaded"].pop(transfer.url, None)
        held.pop(transfer.url, None)
