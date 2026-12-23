# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a worker gets a site's files: one interface (``SiteFiles``) and its two classes.

``MountedFiles``: the worker shares the site's folders, so its containers mount them and nothing
moves. ``TransferredFiles``: it shares none but moves objects at ``execution.transfers_url``, so
its containers mount only the worker's data directory, where the worker saves each object at its
key; a Job's files are delivered before it runs (``transfers.py``) and its outputs are published by content straight
to the object store after (``RUN_SCRIPT``): the gateway brings back the small ones and holds the others
remotely, so an output another worker reads moves bucket to worker once and never through the gateway.
A site holds the class its worker was decided to need (``sharing.py``).
"""

import hashlib
import json
import logging
import shutil
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, ClassVar, Protocol
from urllib.parse import urlsplit

from khai.core.contracts.compute_projects import ProjectSpec, project_key
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    ObjectTransfer,
    ResourceRequirements,
    TransferDirection,
)
from khai.core.cv.container import (
    ENTRYPOINT,
    IMAGE_DIGEST_ENV,
    INPUTS_DIR,
    JOB_FILE,
    MANIFEST_FILE,
    OUTPUTS_DIR,
    RESULT_FILE,
    Root,
)
from khai.core.cv.validation import atomic_json, file_sha256
from khai.core.cv.vocab import Operation
from khai.core.errors import KhaiError, ProviderError
from khai.harness.cv.runner.cache import CONTAINERS as CONTAINER_SCHEMAS
from khai.harness.cv.runner.job_client import PUBLISHED_FILE
from khai.harness.cv.site import transfers
from khai.harness.cv.stores import ContainerPaths
from khai.harness.logs import log_event

if TYPE_CHECKING:
    from khai.harness.cv.site.jobs import JobFolder
    from khai.harness.cv.site.site import ExecutionSite

_LOGGER = logging.getLogger(__name__)
# How a worker gets the site's files (``ExecutionSite.open``): the same folders mounted into its containers,
# or objects moved through the S3 location ``execution.transfers_url``.
SHARE_BY_MOUNTS, SHARE_BY_TRANSFERS = "mounts", "transfers"
IDLE_ARGV = (ENTRYPOINT, "idle")  # a gear container waits for its Jobs
CUDA_VISIBLE_DEVICES = "CUDA_VISIBLE_DEVICES"  # the GPUs a container pinned to a plan's GPUs numbers 0..n-1
TRANSFERS_FILE = "transfers.json"  # in a Job folder over S3: where the Job's outputs come back from
TREES_DIR = "trees"  # <transfers_url>trees/<digest>/: a store folder a Job names, by its content
PUBLISH_DIR = "publish"  # <Job folder>/publish/ over S3: the Job's outputs by content, as the worker uploads them
REPORT_DIR = "report"  # <Job folder>/report/ over S3: result.json, manifest.json and PUBLISH_INDEX
PUBLISH_INDEX = "publish.json"  # in report/: each output's sha256, size and parts in publish/
STAGE_FILE = "stage.json"  # in a Job folder over S3: the published objects it reads, by their parts
REMOTE_INPUTS = "remote_inputs.json"  # in a Job folder: the inputs held remotely (sha256 -> record)
PART_BYTES = 1 << 30  # an object part: one upload of the worker (it puts at most 5 GiB at once)
SMALL_OUTPUT_BYTES = 8 << 20  # an output at most this large comes back to the gateway at once
# Over S3 a Job runs as ``bash -c RUN_SCRIPT khai-run PUBLISH_PROGRAM <job folder> <inputs> <part bytes>
# khai-op run ...``: first the published objects the Job reads are joined from their parts into the
# worker's shared inputs (``STAGE_FILE``); then khai-op; then, once it succeeded, every output it lists
# in ``manifest.json`` is published by content: linked into ``publish/`` (as numbered parts beyond the
# part size) and into the worker's shared inputs, with ``result.json``, ``manifest.json`` and the index
# in ``report/``. The worker uploads both folders; khai-op's own exit code is kept (its cancelled one
# included).
RUN_SCRIPT = """\
set -uo pipefail
program=$1 job=$2 inputs=$3 part=$4
shift 4
python3 -c "$program" stage "$job" "$inputs" "$part" || exit
"$@" || exit
python3 -c "$program" publish "$job" "$inputs" "$part"
"""
PUBLISH_PROGRAM = """\
import hashlib, json, os, shutil, sys
mode, job, inputs, part = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(inputs, exist_ok=True)
def link(source, target):
    if os.path.lexists(target):
        return
    try:
        os.link(source, target)
    except OSError:
        os.symlink(source, target)
if mode == "stage":
    path = os.path.join(job, "stage.json")
    for sha, parts in (json.load(open(path)) if os.path.isfile(path) else {}).items():
        target = os.path.join(inputs, sha)
        if os.path.exists(target):
            continue
        if len(parts) == 1:
            link(parts[0], target)
            continue
        temporary = target + ".joining"
        with open(temporary, "wb") as sink:
            for name in parts:
                with open(name, "rb") as source:
                    shutil.copyfileobj(source, sink)
        os.replace(temporary, target)
    sys.exit(0)
outputs, publish, report = (os.path.join(job, name) for name in ("outputs", "publish", "report"))
shutil.rmtree(publish, ignore_errors=True)
shutil.rmtree(report, ignore_errors=True)
os.makedirs(publish)
os.makedirs(report)
index = {}
for entry in json.load(open(os.path.join(outputs, "manifest.json")))["files"]:
    source, sha = os.path.join(outputs, entry["path"]), entry["sha256"]
    size, parts = os.path.getsize(source), []
    if size <= part:
        link(source, os.path.join(publish, sha))
        parts.append({"name": sha, "sha256": sha, "size": size})
    else:
        with open(source, "rb") as stream:
            number = 0
            while chunk := stream.read(part):
                name = "%s.part-%05d" % (sha, number)
                with open(os.path.join(publish, name), "wb") as sink:
                    sink.write(chunk)
                parts.append({"name": name, "sha256": hashlib.sha256(chunk).hexdigest(), "size": len(chunk)})
                number += 1
    link(source, os.path.join(inputs, sha))
    index[entry["path"]] = {"sha256": sha, "size": size, "parts": parts}
for name in ("result.json", "manifest.json"):
    shutil.copyfile(os.path.join(outputs, name), os.path.join(report, name))
with open(os.path.join(report, "publish.json"), "w") as sink:
    json.dump({"schema_version": 1, "files": index}, sink)
"""


@dataclass(frozen=True)
class JobTransfers:
    """What moves for one Job: what the worker downloads before it runs (``pre``) and uploads once it
    ended (``post``)."""

    pre: tuple[ObjectTransfer, ...] = ()
    post: tuple[ObjectTransfer, ...] = ()


class SiteFiles(Protocol):
    """How the worker of ``site`` gets the site's files; ``mode``: its text in the logs and records."""

    mode: ClassVar[str]
    site: "ExecutionSite"

    def mounts(self) -> tuple[BindMount, ...]:
        """The folders a container mounts."""

    def data_dir(self) -> str | None:
        """Where a container mounts the worker's data directory; None: it does not."""

    def inside(self, path: PurePosixPath) -> PurePosixPath:
        """Where a container sees what a shared folder puts at the container path ``path``."""

    def translate(self, value: Any) -> Any:
        """A Job request with each host path of the stores and pack folders rewritten to where a
        container sees it (``ContainerPaths.translate``: ``path_outside_stores`` for another)."""

    def command(self, inside: PurePosixPath) -> tuple[str, ...]:
        """The Job's ``khai-op run`` argv; ``inside``: its folder in the container."""

    def prepare(self, job: "JobFolder", control: Any = None) -> JobTransfers:
        """Write the Job's ``job.json`` and give the worker what the Job reads; what moves before and
        after the Job. ``control``: the run's cancel, checked meanwhile."""

    def collect(self, job: "JobFolder", handle: Any, succeeded: bool) -> None:
        """Bring back, once, the outputs of a Job that succeeded, else the report of one that failed."""

    def deliver(self, project: ProjectSpec, paths: Iterable[str]) -> None:
        """Give the worker the store files under ``paths`` before a Job in ``project`` reads them."""

    def returning(self, path: Path) -> tuple[ObjectTransfer, ...]:
        """What a Job uploads once it ended so that the gateway gets the file it wrote at ``path``."""

    def fetch(self, path: Path) -> None:
        """Bring the file a Job wrote at ``path`` (and uploaded: ``returning``) to this host."""


@dataclass(frozen=True)
class MountedFiles:
    """The worker shares the site's folders: its containers mount the Job folders, the describe Jobs'
    folders and the stores (``ExecutionSite.mounts``), a Job reads and writes them in place, nothing moves."""

    site: "ExecutionSite"
    mode: ClassVar[str] = SHARE_BY_MOUNTS

    def mounts(self) -> tuple[BindMount, ...]:
        return self.site.mounts

    def data_dir(self) -> str | None:
        return None

    def inside(self, path: PurePosixPath) -> PurePosixPath:
        return path

    def translate(self, value: Any) -> Any:
        return _translated(self.site, self.inside, value)

    def command(self, inside: PurePosixPath) -> tuple[str, ...]:
        return _run(inside, inside / INPUTS_DIR)

    def prepare(self, job: "JobFolder", control: Any = None) -> JobTransfers:
        atomic_json(job.path / JOB_FILE, self.translate(dict(job.request)))
        return JobTransfers()

    def collect(self, job: "JobFolder", handle: Any, succeeded: bool) -> None:
        """Nothing: the Job wrote its outputs, or its report, where the gateway reads them."""

    def deliver(self, project: ProjectSpec, paths: Iterable[str]) -> None:
        """Nothing: the container sees the stores."""

    def returning(self, path: Path) -> tuple[ObjectTransfer, ...]:
        return ()

    def fetch(self, path: Path) -> None:
        """Nothing: the Job wrote the file where the gateway reads it."""


@dataclass(frozen=True)
class TransferredFiles:
    """The worker shares no folder but moves objects at ``execution.transfers_url``: its containers
    mount only the worker's data directory, at the data root, where the worker saves each object at
    its key. The container path ``/khai/<rest>`` of a shared folder is ``<data root>/<URL key><rest>``
    there, the object ``<transfers_url><rest>``. A Job's files are delivered before it runs, its
    ``job.json`` is downloaded by the Job itself and its outputs are published by content (``RUN_SCRIPT``)."""

    site: "ExecutionSite"
    mode: ClassVar[str] = SHARE_BY_TRANSFERS

    def mounts(self) -> tuple[BindMount, ...]:
        return ()

    def data_dir(self) -> str | None:
        return transfers.roots(self.site)[Root.DATA.value]

    def inside(self, path: PurePosixPath) -> PurePosixPath:
        """In the worker's data directory (mounted at the data root), at the object's key."""
        key = _object_key(self.site.execution.transfers_url)
        return PurePosixPath(self.data_dir(), key, path.relative_to(transfers.roots_folder(self.site)))

    def translate(self, value: Any) -> Any:
        return _translated(self.site, self.inside, value)

    def command(self, inside: PurePosixPath) -> tuple[str, ...]:
        """Every Job reads its inputs from the folder they share, by content (the published objects it
        reads joined there first), and its outputs are published by content (``RUN_SCRIPT``)."""
        shared = self.inside(transfers.roots_folder(self.site) / INPUTS_DIR)
        run = _run(inside, shared)
        return ("bash", "-c", RUN_SCRIPT, "khai-run", PUBLISH_PROGRAM, str(inside), str(shared), str(PART_BYTES), *run)

    def prepare(self, job: "JobFolder", control: Any = None) -> JobTransfers:
        """The Job's own transfers, once the worker holds every file it reads (``transfers.deliver``:
        its inputs, the parts of the published objects it reads (``REMOTE_INPUTS``, joined by the Job:
        ``STAGE_FILE``) and the store files its request names, each named folder as its content tree,
        ``_with_trees``): its ``job.json`` and ``STAGE_FILE`` downloaded before it runs (by SHA-256 and
        size), its published outputs and its report uploaded after (``RUN_SCRIPT``), where its folder's
        ``TRANSFERS_FILE`` says."""
        folder, request = job.path, job.request
        sources = _file_request(request)
        files = self._with_trees(transfers.strings(sources), control)
        site = files.site
        atomic_json(folder / JOB_FILE, files.translate(dict(request)))
        remote = _remote_inputs(folder)
        reads = {
            **transfers.inputs(site, folder),
            **transfers.store_files(site, transfers.strings(sources)),
            **{transfer: None for record in remote.values() for transfer in transfers.parts(record)},
        }
        transfers.deliver(site, job.project(), reads, control)
        (folder / STAGE_FILE).unlink(missing_ok=True)  # an earlier attempt's
        if remote:
            atomic_json(
                folder / STAGE_FILE,
                {sha256: [str(self._inside_url(part["url"])) for part in record["parts"]] for sha256, record in remote.items()},
            )
        pre = []
        for name in (JOB_FILE, STAGE_FILE) if remote else (JOB_FILE,):
            url = site.url_of(folder / name)
            transfers.moved(site, site.compute.uploads, {url: folder / name}, transfers.CALL_SECONDS)
            pre.append(ObjectTransfer(
                direction=TransferDirection.DOWNLOAD,
                url=url,
                sha256=file_sha256(folder / name),
                size_bytes=(folder / name).stat().st_size,
            ))
        publish, report, outputs = (site.url_of(folder / name) + "/" for name in (PUBLISH_DIR, REPORT_DIR, OUTPUTS_DIR))
        atomic_json(
            folder / TRANSFERS_FILE,
            {"schema_version": transfers.RECORDS_VERSION, "outputs": outputs, "publish": publish, "report": report},
        )
        post = tuple(ObjectTransfer(direction=TransferDirection.UPLOAD, url=url) for url in (publish, report))
        return JobTransfers(tuple(pre), post)

    def _inside_url(self, url: str) -> PurePosixPath:
        """Where a container of this site sees the object ``url`` (under ``execution.transfers_url``)
        once the worker downloaded it: in its data directory, at the object's key."""
        rest = url.removeprefix(self.site.execution.transfers_url)
        return self.inside(transfers.roots_folder(self.site) / rest)

    def collect(self, job: "JobFolder", handle: Any, succeeded: bool) -> None:
        if succeeded:
            self._collect_published(job, handle)
        else:
            self._download_report(job, handle)

    def deliver(self, project: ProjectSpec, paths: Iterable[str]) -> None:
        transfers.deliver(self.site, project, transfers.store_files(self.site, paths))

    def returning(self, path: Path) -> tuple[ObjectTransfer, ...]:
        return (ObjectTransfer(direction=TransferDirection.UPLOAD, url=self.site.url_of(path)),)

    def fetch(self, path: Path) -> None:
        site = self.site
        transfers.moved(site, site.compute.downloads, {site.url_of(path): path}, transfers.CALL_SECONDS)

    def _with_trees(self, values: Iterable[str], control: Any = None) -> "TransferredFiles":
        """These files with each store or pack folder among ``values`` (host paths) as its content
        tree: delivered under ``trees/<digest>/``, the digest of its files' paths and SHA-256, so the
        worker sees exactly the files the folder has now (a changed folder is a new tree). The trees
        are translation-only mounts of the site, ahead of the stores' and the deepest first;
        ``control``: a run's cancel, checked before each folder."""
        site, trees = self.site, {}
        folder = transfers.roots_folder(site) / TREES_DIR
        for value in values:
            mount = transfers.mount_of(site.paths.mounts, value)
            if mount is None or not Path(value).is_dir():
                continue
            if control is not None:
                control.check_cancelled()
            files = transfers.hashed_files(site, value, mount).items()
            listing = sorted((path.relative_to(value).as_posix(), sha256) for path, (sha256, _) in files)
            tree = hashlib.sha256(json.dumps(listing).encode()).hexdigest()
            trees[value] = BindMount(source=value, target=str(folder / tree))
        deepest = sorted(trees.values(), key=lambda tree: len(PurePosixPath(tree.source).parts), reverse=True)
        return replace(self, site=replace(site, paths=ContainerPaths((*deepest, *site.paths.mounts))))

    def _record(self, job: "JobFolder") -> dict[str, Any]:
        """The Job folder's ``TRANSFERS_FILE``: where its outputs come back from (``publish``: its
        outputs by content; ``report``: its result, manifest and publish index; ``outputs``: the
        folder, for a failed op's report)."""
        path = job.path / TRANSFERS_FILE
        return transfers.versioned(json.loads(path.read_text()), path)

    def _collect_published(self, job: "JobFolder", handle: Any) -> None:
        """A succeeded Job's outputs, once: its report downloaded (``result.json``, ``manifest.json``,
        the publish index, checked against what the worker uploaded), each output at most
        ``SMALL_OUTPUT_BYTES`` (or a container artifact, which the engine reads) downloaded beside
        them, every other one recorded as held remotely (``PUBLISHED_FILE``: path -> its parts'
        object URLs). The bucket's and the producing worker's copies go in the objects record
        (``transfers.published``), so no Job reading them uploads or delivers them again."""
        if (job.outputs / MANIFEST_FILE).is_file():
            return
        site, record = self.site, self._record(job)
        uploaded = _uploaded(site, handle)
        report = {name: record["report"] + name for name in (RESULT_FILE, PUBLISH_INDEX, MANIFEST_FILE)}
        staged = job.path / REPORT_DIR
        staged.mkdir(exist_ok=True)
        _checked_download(site, job.name, uploaded, {url: staged / name for name, url in report.items()})
        index = json.loads((staged / PUBLISH_INDEX).read_text())["files"]
        schemas = {entry["path"]: entry["schema"] for entry in json.loads((staged / MANIFEST_FILE).read_text())["files"]}
        small, remote = {}, {}
        for path, entry in index.items():
            parts = [{**part, "url": record["publish"] + part["name"]} for part in entry["parts"]]
            remote[path] = {"sha256": entry["sha256"], "size": entry["size"], "parts": parts}
            if entry["size"] <= SMALL_OUTPUT_BYTES or schemas.get(path) in CONTAINER_SCHEMAS:
                small[path] = remote[path]
        pieces = {
            part["url"]: job.outputs / f"{path}.part-{number:05d}"
            for path, entry in small.items()
            for number, part in enumerate(entry["parts"])
        }
        _checked_download(site, job.name, uploaded, pieces)
        for path, entry in small.items():
            target = job.outputs / path
            with target.open("wb") as sink:
                for number in range(len(entry["parts"])):
                    piece = job.outputs / f"{path}.part-{number:05d}"
                    with piece.open("rb") as source:
                        shutil.copyfileobj(source, sink)
                    piece.unlink()
            if file_sha256(target) != entry["sha256"]:
                raise ProviderError("worker_output_invalid", f"Job {job.name}'s {path} does not match its sha256")
            remote.pop(path)
        transfers.published(site, index, record["publish"])
        for name in (RESULT_FILE, MANIFEST_FILE):  # downloaded with the report
            remote.pop(name, None)
        atomic_json(job.outputs / PUBLISHED_FILE, {"schema_version": 1, "files": remote})
        for name in (RESULT_FILE, MANIFEST_FILE):  # manifest.json last: a folder with one holds every file
            (staged / name).replace(job.outputs / name)
        shutil.rmtree(staged)
        log_event(
            _LOGGER, "gear.outputs_published", job_id=job.name, downloaded=len(small), held_remotely=len(remote)
        )

    def _download_report(self, job: "JobFolder", handle: Any) -> None:
        """A failed Job's ``result.json`` (the op's own error) brought back once: a transfers-only Job
        in the failed Job's own container uploads it from the worker (none when that container
        ended), then the gateway downloads it. Without one, the Job's failure is the worker's error
        and its log."""
        site, record = self.site, self._record(job)
        if record.get("reported"):
            return
        url = record["outputs"] + RESULT_FILE
        upload = ObjectTransfer(direction=TransferDirection.UPLOAD, url=url)
        report = transfers.transfers_job_spec(project_key(handle.key), f"{job.name}.report", (upload,))
        timings = site.compute.timings
        reason = transfers.run_transfers_job(
            site,
            lambda controller: controller.submit_when_dispatched(
                report, timeout_seconds=timings.submit_seconds, poll_seconds=timings.poll_seconds
            ),
            transfers.PROBE_SECONDS,
        )
        try:
            if reason is None:
                target = job.outputs / RESULT_FILE
                transfers.moved(site, site.compute.downloads, {url: target}, transfers.CALL_SECONDS)
        except KhaiError as error:
            reason = error.code
        if reason is not None:
            _LOGGER.info("failed Job %s left no report to download (%s)", job.name, reason)
        atomic_json(job.path / TRANSFERS_FILE, {**record, "reported": True})


def container(site: "ExecutionSite", image_key: str, argv: tuple[str, ...]) -> ContainerSpec:
    """The image's pinned reference with what the site's files have a container mount (the shared
    folders, or the worker's data directory at the data root), every GPU or the plan's
    ``gpu_devices`` (which the container numbers 0..n-1: ``CUDA_VISIBLE_DEVICES`` names them) and
    the configured Docker options."""
    image, files = site.execution.images[image_key], site.files(site)
    environment = {IMAGE_DIGEST_ENV: image.rsplit("@", 1)[1]}
    devices: tuple[str, ...] = ("all",)
    if site.gpu_devices:
        devices = tuple(str(index) for index in site.gpu_devices)
        environment[CUDA_VISIBLE_DEVICES] = ",".join(str(index) for index in range(len(devices)))
    return ContainerSpec(
        image=image,
        argv=argv,
        environment=environment,
        mounts=files.mounts(),
        data_dir_mount=files.data_dir(),
        resources=ResourceRequirements(gpu_devices=devices),
        docker_options=site.execution.docker_options(),
    )


def _file_request(request: Any) -> Any:
    """Only file-bearing fields: a decision's options are pure JSON facts, not filesystem inputs."""
    if (
        isinstance(request, Mapping) and request.get("operation") == Operation.DECIDE.value
        and isinstance(request.get("payload"), Mapping)
    ):
        return {**request, "payload": {**request["payload"], "options": {}}}
    return request


def _translated(site: "ExecutionSite", inside: Callable[[PurePosixPath], PurePosixPath], value: Any) -> Any:
    """``value`` (a Job request) with each host path of ``site``'s stores and pack folders rewritten
    to where a container sees it (``inside`` of the path a shared folder puts it at)."""
    rebased = tuple(
        replace(mount, target=str(inside(PurePosixPath(mount.target)))) for mount in site.paths.mounts
    )
    translated = ContainerPaths(rebased).translate(_file_request(value))
    if (
        isinstance(value, Mapping) and value.get("operation") == Operation.DECIDE.value
        and isinstance(value.get("payload"), Mapping)
    ):
        # Provenance documents must retain their contents, including paths from the producing image.
        translated["payload"]["options"] = deepcopy(value["payload"].get("options", {}))
    return translated


def _run(inside: PurePosixPath, inputs: PurePosixPath) -> tuple[str, ...]:
    """The ``khai-op run`` argv of the Job whose folder is ``inside`` in the container, reading its
    inputs from ``inputs``."""
    files = (("--job", inside / JOB_FILE), ("--inputs", inputs), ("--outputs", inside / OUTPUTS_DIR))
    return (ENTRYPOINT, "run", *(arg for flag, path in files for arg in (flag, str(path))))


def _remote_inputs(folder: Path) -> dict[str, Any]:
    """The Job's inputs held remotely (``REMOTE_INPUTS``: sha256 -> its remote record), staged by
    ``SiteJobs.stage``; empty when it reads none."""
    path = folder / REMOTE_INPUTS
    return json.loads(path.read_text()) if path.is_file() else {}


def _uploaded(site: "ExecutionSite", handle: Any) -> dict[str, Any]:
    """What a Job's worker uploaded, by object URL (its result's artifacts)."""
    result = site.compute.call(lambda controller: controller.result(handle))
    return {part.uri: part for part in (result.artifacts if result is not None else ())}


def _checked_download(site: "ExecutionSite", name: str, uploaded: Mapping[str, Any], files: Mapping[str, Path]) -> None:
    """Download ``files`` (object URL -> local file), each one Job ``name``'s worker uploaded and
    checked by size and SHA-256 against what it uploaded. ``worker_outputs_missing`` for one it did
    not upload; ``worker_output_invalid`` for one that does not match."""
    missing = sorted(url for url in files if url not in uploaded)
    if missing:
        raise ProviderError("worker_outputs_missing", f"Job {name} uploaded no {missing[0]}")
    for target in files.values():
        target.parent.mkdir(parents=True, exist_ok=True)
    transfers.moved(site, site.compute.downloads, dict(files))
    for url, path in files.items():
        part = uploaded[url]
        if (path.stat().st_size, file_sha256(path)) != (part.size_bytes, part.sha256):
            raise ProviderError("worker_output_invalid", f"{url} is not what Job {name}'s worker uploaded")


def _object_key(url: str) -> str:
    """The key an object URL names (``s3://<bucket>/<key>``, or path style
    ``http(s)://<host>/<bucket>/<key>``), as a worker's transfers read it: where the object is in its
    data directory."""
    parts = urlsplit(url)
    path = parts.path.lstrip("/")
    return path if parts.scheme == "s3" else path.partition("/")[2]
