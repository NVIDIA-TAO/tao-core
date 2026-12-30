# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The files of a container step: what its container sees, how they get to the worker, and how the outputs
come back.

A container sees the same paths on every worker, and nothing that the step was not given:

    <roots>/jobs/<step>/           its own folder, the only one it can write to
    <roots>/jobs/<step>/inputs/    the files it was given, read-only
    <roots>/jobs/<step>/outputs/   what its program makes
    <roots>/data/…, models/…       the folders of this site that the step names, read-only

There are three ways to a worker. ``SharedFolders``: the worker has the gateway's folders under the same
paths, so they are mounted. ``ObjectStorage``: the files go through object storage. ``GatewayChannel``: the
site has no object storage either, so they go over the connection between the gateway and the worker. In the
last two the worker keeps each file once, by its SHA-256, and links it into the folder of every step that
reads it, so a data set is sent only once.

So when a step on one worker reads what a step on another worker made, the file goes through the gateway: the
outputs come back here when a step ends, and the next step's worker gets them from here.
"""

import os
import secrets
import shutil
import sqlite3
import tarfile
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol
from urllib.parse import urlsplit

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.jobs import (
    GATEWAY_OBJECTS,
    MAX_JOB_TRANSFERS,
    BindMount,
    DataMount,
    ObjectLinks,
    ObjectTransfer,
    TransferDirection,
)
from khai.core.contracts.workers import MOUNT_CHECK_FILE
from khai.core.cv.validation import atomic_json, file_sha256
from khai.core.workflow.names import Cause
from khai.harness.workflow.steps import StepFailed

INPUTS, OUTPUTS, ARCHIVE = "inputs", "outputs", "archive"  # in a step's own folder
LISTING = "files.json"  # over object storage: the names of a step's files and their SHA-256
LINK_MISSING = "linked_object_missing"  # the worker's error when it no longer has an object
PART_BYTES = 1 << 30  # an archive part: one upload of the worker (it puts at most 5 GiB at once)
LINK_DEPTH = 2  # how deep a named folder is searched for links that lead out of it
LOOKUP_SIZE = 500  # how many values one SQLite query looks up
MOUNT_TOKEN_BYTES, MOUNT_TOKEN_MODE = 32, 0o644  # used once and secret to no one: any account may read it
UNWRITABLE, OTHER_FOLDER = "mount_check_unwritable", "mount_token_mismatch"
UNSHARED_REASONS = {  # why a folder is not shared, by the worker's or the gateway's error code
    "mount_source_unavailable": "missing on the worker",
    "mount_source_not_allowed": "outside the worker's allowed mount roots",
    "unsafe_mount_source": "unsafe to mount",
    "mount_token_missing": "not shared (the worker sees another folder there)",
    OTHER_FOLDER: "not shared (the worker sees another folder there)",
    "mount_token_unreadable": "unreadable by the worker",
    UNWRITABLE: "the gateway cannot write its check file there",
}
# Over object storage a program runs as ``sh -c PACK_SCRIPT khai-pack <outputs> <archive> <part bytes>
# <program>``: the program, then, once it ended well, its outputs folder packed into one gzip'd tar (links
# followed) cut into parts, which the worker uploads: a few objects however many files the outputs hold. The
# program's own exit code is kept. Any image has these tools, so it uses nothing that only bash knows. The
# umask lets the worker's account delete what a container that runs as another user made.
PACK_SCRIPT = """\
umask 0
outputs=$1 archive=$2 part=$3
shift 3
mkdir -p "$outputs" || exit
"$@" || exit
rm -rf "$archive" "$archive.failed"
mkdir -p "$archive" || exit
{ { tar -C "$outputs" -chf - . || : > "$archive.failed"; } | gzip -1 || : > "$archive.failed"; } \\
  | split -b "$part" -a 5 - "$archive/part-" || exit
[ ! -e "$archive.failed" ]
"""


@dataclass(frozen=True)
class SiteFolder:
    """A folder of this site that steps may read: ``source`` on the gateway's machine, ``target`` in a
    container. ``whole``: every container on a worker with shared folders gets all of it (the model files),
    not only what its step names."""

    source: Path
    target: PurePosixPath
    whole: bool = False


class StepFiles:
    """What the container of one try sees. The builder of its program fills it: every call returns the path
    under which the program finds the thing.

    ``name``: the name of the step's own folder; ``jobs``: where a container sees those folders. ``closed``:
    what in the site's folders the step may not read, so that object storage never carries it.
    """

    def __init__(
        self,
        name: str,
        jobs: PurePosixPath,
        folders: Iterable[SiteFolder] = (),
        closed: Iterable[str] = (),
    ) -> None:
        self.name, self.folder, self.folders = name, jobs / name, tuple(folders)
        self.closed = tuple(Path(path).resolve() for path in closed)
        self.inputs: dict[str, Path] = {}  # name below ``inputs/`` -> the file here
        self.digests: dict[str, str] = {}  # the SHA-256 of an input, where it is known
        self.documents: dict[str, Any] = {}  # name in the step's folder -> the JSON value to write
        self.named: dict[Path, PurePosixPath] = {}  # a file or folder of this site -> its path in a container

    @property
    def outputs(self) -> str:
        """The folder the program writes its outputs to."""
        return str(self.folder / OUTPUTS)

    def add(self, name: str, file: Path, sha256: str | None = None) -> str:
        """Give the program ``file`` as ``inputs/<name>``."""
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"An input's name must stay inside the inputs folder: {name}")
        self.inputs[str(path)] = Path(file)
        if sha256 is not None:
            self.digests[str(path)] = sha256
        return str(self.folder / INPUTS / path)

    def document(self, name: str, value: Any) -> str:
        """Give the program the JSON ``value`` as the file ``name`` in its own folder."""
        if name in (INPUTS, OUTPUTS, ARCHIVE, LISTING, "..") or PurePosixPath(name).name != name:
            raise ValueError(f"Not a file name: {name}")
        self.documents[name] = value
        return str(self.folder / name)

    def site(self, path: str | Path) -> str:
        """Let the program read a file or folder of this site. ``StepFailed`` (``bad_request``) for one that
        is missing or outside the site's folders."""
        named = Path(path).resolve() if ".." in Path(path).parts else Path(path)
        for wanted in (named, named.resolve()):
            for folder in self.folders:
                if wanted.is_relative_to(folder.source):
                    if not wanted.exists():
                        raise StepFailed(Cause.BAD_REQUEST, f"{path} does not exist", {"path": str(path)})
                    inside = folder.target / PurePosixPath(wanted.relative_to(folder.source).as_posix())
                    self.named[wanted] = inside
                    return str(inside)
        raise StepFailed(
            Cause.BAD_REQUEST,
            f"{path} is outside the folders that this site's steps may read",
            {"path": str(path), "folders": [str(folder.source) for folder in self.folders]},
        )

    def translated(self, value: Any) -> Any:
        """A JSON ``value`` with each path of this site in it (``site``) as the program sees it. A path that
        an earlier program saw in its container stays the same, and this container gets what is there as well.
        References to stored files stay as they are."""
        if isinstance(value, Mapping):
            if "sha256" in value:
                return dict(value)
            return {name: self.translated(child) for name, child in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.translated(child) for child in value]
        if not (isinstance(value, str) and value.startswith("/")):
            return value
        path = PurePosixPath(value)
        if path.is_relative_to(self.folder):
            return value
        if not any(Path(value).is_relative_to(folder.source) for folder in self.folders):
            for folder in self.folders:
                if path.is_relative_to(folder.target):
                    return self.site(folder.source / path.relative_to(folder.target))
        return self.site(value)


# ---- the worker has the gateway's folders ----------------------------------------------------------------
class SharedFolders:
    """The way to a worker that has the gateway's folders under the same paths: they are mounted into the
    container. ``jobs``: the steps' own folders here."""

    KIND = "folders"

    def __init__(self, jobs: Path) -> None:
        self.jobs = jobs

    def mounts(self, files: StepFiles) -> dict[str, Any]:
        """The container's mounts: the step's own folder, its inputs read-only on top, and what it names of
        the site's folders."""
        folder = self.jobs / files.name
        mounts = {
            str(files.folder): BindMount(source=str(folder), target=str(files.folder), read_only=False),
            str(files.folder / INPUTS): BindMount(
                source=str(folder / INPUTS), target=str(files.folder / INPUTS)
            ),
        }
        for source, target in _site_mounts(files):
            mounts[str(target)] = BindMount(source=str(source), target=str(target))
        return {"mounts": tuple(mounts[target] for target in sorted(mounts))}

    def readable(self, files: StepFiles) -> list[Path]:
        """What a step reads here: its own folder, and the site's files and folders that it names."""
        return [self.jobs / files.name, *(source for source, _ in _site_mounts(files))]

    def prepare(self, files: StepFiles) -> None:
        """Write the step's own folder: its documents, its inputs as hard links and an empty ``outputs/``."""
        folder = self.jobs / files.name
        (folder / OUTPUTS).mkdir(parents=True, exist_ok=True)
        (folder / INPUTS).mkdir(exist_ok=True)
        for name, file in files.inputs.items():
            _link(file, folder / INPUTS / name)
        for name, value in files.documents.items():
            atomic_json(folder / name, value)

    def send(self, files: StepFiles, run: "RunTransfers") -> None:
        """Nothing to do: the worker sees the folder."""

    def command(self, files: StepFiles, argv: tuple[str, ...]) -> tuple[str, ...]:
        """The program as it is."""
        return argv

    def fetch(self, files: StepFiles, run: "RunTransfers") -> None:
        """Nothing to do: the outputs are here."""

    def fetch_one(self, files: StepFiles, name: str, run: "RunTransfers") -> Path | None:
        """One output of a program that failed (its own report of the failure), or None when there is none."""
        return output_file(self.jobs / files.name / OUTPUTS, name)


def _site_mounts(files: StepFiles) -> Iterator[tuple[Path, PurePosixPath]]:
    """What a container gets of the site's folders: the whole ones, then each file or folder the step names
    that no other one holds, with the folders that links in it lead to."""
    whole = [folder for folder in files.folders if folder.whole]
    yield from ((folder.source, folder.target) for folder in whole)
    found = dict(files.named)
    for path, inside in files.named.items():
        folder = next(one for one in files.folders if inside.is_relative_to(one.target))
        for linked in _linked_folders(path, folder.source):
            found[linked] = folder.target / PurePosixPath(linked.relative_to(folder.source).as_posix())
    for path, inside in found.items():
        outer = any(path != other and path.is_relative_to(other) for other in found)
        if not outer and not any(path.is_relative_to(folder.source) for folder in whole):
            yield path, inside


def _linked_folders(path: Path, within: Path) -> set[Path]:
    """The folders below ``within`` that relative links inside the folder ``path`` lead to, when they are
    outside ``path``: a data set often links to images that several sets share. A link with an absolute target
    cannot work in a container, and the check of a plan refuses it."""
    found: set[Path] = set()
    level = [path] if path.is_dir() else []
    for _ in range(LINK_DEPTH):
        below = []
        for folder in level:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_symlink():
                        target = os.readlink(entry.path)
                        if not os.path.isabs(target):
                            linked = Path(os.path.normpath(folder / target))
                            found.add(linked if linked.is_dir() else linked.parent)
                    elif entry.is_dir(follow_symlinks=False):
                        below.append(Path(entry.path))
        level = below
    return {one for one in found if one.is_relative_to(within) and not one.is_relative_to(path)}


def _link(file: Path, target: Path) -> None:
    """``target`` as a hard link to ``file``, or as a copy across file systems."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(file, target)
    except OSError:
        temporary = target.with_name(f".{target.name}.part")
        shutil.copyfile(file, temporary)
        temporary.replace(target)


# ---- the files go through object storage -----------------------------------------------------------------
class NotMoved(Exception):
    """A worker could not download or upload files. ``reason``: its error code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# Lets the worker move files and make links; what it uploaded. ``NotMoved`` when it could not. Nothing of it
# does harm when it is done again.
RunTransfers = Callable[[tuple[ObjectTransfer, ...], ObjectLinks | None], tuple[ArtifactRef, ...]]
MoveFiles = Callable[[Mapping[str, Path]], None]  # object URL -> file here, with the gateway's own login


class ObjectStorage:
    """The way to a worker that has none of the gateway's folders: through object storage at ``url``.

        <url>objects/<sha256>             a file, by its content, whichever steps read it
        <url>steps/<step>/files.json      the names under which the step reads its files
        <url>steps/<step>/job/…           the step's documents, and later its packed outputs

    ``upload`` and ``download`` move files between here and object storage. ``worker_id``: whose data
    directory the files go to; ``record`` remembers what is there already.
    """

    KIND = "storage"

    def __init__(
        self,
        jobs: Path,
        url: str,
        worker_id: str,
        record: "FileRecord",
        upload: MoveFiles,
        download: MoveFiles,
    ) -> None:
        self.jobs, self.url, self.worker_id, self.record = jobs, url, worker_id, record
        self._upload, self._download = upload, download
        self.source = url  # where the worker gets files from, for messages

    def _steps_url(self, files: StepFiles) -> str:
        return f"{self.url}steps/{files.name}/"

    def _object_url(self, sha256: str) -> str:
        return f"{self.url}objects/{sha256}"

    def mounts(self, files: StepFiles) -> dict[str, Any]:
        """The container's mounts: folders of the worker's data directory, where it keeps an object under its
        key. The names are linked there before the program starts, and all of it goes with the container."""
        folder = f"{object_key(self.url)}steps/{files.name}"
        mounts = [
            DataMount(folder=f"{folder}/job", target=str(files.folder), read_only=False),
            DataMount(folder=f"{folder}/files/{INPUTS}", target=str(files.folder / INPUTS)),
        ]
        for number, target in sorted(self._site_targets(files).items()):
            mounts.append(DataMount(folder=f"{folder}/files/site-{number}", target=target))
        return {"data_mounts": tuple(mounts), "data_scratch": folder}

    def _site_targets(self, files: StepFiles) -> dict[int, str]:
        """The site's folders that the step names something of: their number and their path in a container."""
        return {
            number: str(folder.target)
            for number, folder in enumerate(files.folders)
            if any(inside.is_relative_to(folder.target) for inside in files.named.values())
        }

    def prepare(self, files: StepFiles) -> None:
        """Write the step's documents here."""
        folder = self.jobs / files.name
        folder.mkdir(parents=True, exist_ok=True)
        for name, value in files.documents.items():
            atomic_json(folder / name, value)

    def send(self, files: StepFiles, run: RunTransfers) -> None:
        """Give the worker every file the step reads: upload what object storage lacks, let the worker
        download what it lacks, and link the step's names to them. ``StepFailed`` (``worker_not_ready``)
        when it cannot."""
        names, objects = self._objects(files)
        if not names and not files.documents:
            return
        folder, steps = self.jobs / files.name, self._steps_url(files)
        atomic_json(folder / LISTING, names)
        own = {f"{steps}{LISTING}": folder / LISTING}
        own |= {f"{steps}job/{name}": folder / name for name in files.documents}
        links = ObjectLinks(
            listing=f"{steps}{LISTING}", source=f"{self.url}objects/", destination=f"{steps}files/"
        )
        for batch in _batches(self.record.not_stored(objects)):
            self._store(batch, objects)
        self._upload(own)
        for _ in range(2):
            lacking = self.record.not_held(self.worker_id, objects)
            *full, last = _batches(lacking, MAX_JOB_TRANSFERS - len(own)) or [[]]
            for batch in full:
                self._deliver(batch, objects, {}, None, run)
            if self._deliver(last, objects, own, links, run):
                return
            self.record.lost(self.worker_id, objects)  # it no longer has what it was given once
        raise self._undelivered(LINK_MISSING)

    def _objects(self, files: StepFiles) -> tuple[dict[str, str], dict[str, Path]]:
        """The step's names below ``files/`` with their SHA-256, and the file behind each SHA-256."""
        names: dict[str, str] = {}
        objects: dict[str, Path] = {}

        def add(name: str, file: Path, sha256: str | None = None) -> None:
            names[name] = sha256 or self.record.sha256(file)
            objects[names[name]] = file

        for name, file in files.inputs.items():
            add(f"{INPUTS}/{name}", file, files.digests.get(name))
        for path, inside in files.named.items():
            number, folder = next(
                (number, one) for number, one in enumerate(files.folders) if inside.is_relative_to(one.target)
            )
            for file in _files_under(path):
                real = file.resolve()
                if any(real.is_relative_to(one) for one in files.closed):
                    continue
                if not real.is_relative_to(folder.source.resolve()):
                    raise StepFailed(
                        Cause.BAD_REQUEST,
                        f"{file} links to a file outside {folder.source}",
                        {"path": str(file)},
                    )
                below = (inside / PurePosixPath(file.relative_to(path).as_posix())).relative_to(folder.target)
                add(f"site-{number}/{below}", file)
        return names, objects

    def _store(self, digests: Sequence[str], objects: Mapping[str, Path]) -> None:
        """Upload these objects."""
        self._upload({self._object_url(sha256): objects[sha256] for sha256 in digests})
        self.record.stored(digests)

    def _deliver(
        self,
        digests: Sequence[str],
        objects: Mapping[str, Path],
        own: Mapping[str, Path],
        links: ObjectLinks | None,
        run: RunTransfers,
    ) -> bool:
        """Let the worker download these objects and the step's own files, and make the links. False when an
        object that it was given earlier is gone. When it cannot download them, they are uploaded again and it
        tries once more: something may have deleted them from object storage."""
        transfers = [_download(self._object_url(sha256), objects[sha256], sha256) for sha256 in digests]
        transfers += [_download(url, file) for url, file in own.items()]
        reason = ""
        for again in (False, True):
            if again:
                self._store(digests, objects)
                self._upload(own)
            try:
                run(tuple(transfers), links)
            except NotMoved as error:
                reason = error.reason
                if reason == LINK_MISSING:
                    return False
            else:
                self.record.held(self.worker_id, digests)
                return True
        raise self._undelivered(reason)

    def _undelivered(self, reason: str) -> StepFailed:
        return StepFailed(
            Cause.WORKER_NOT_READY,
            f"Worker {self.worker_id} could not download the step's files from {self.source} ({reason})",
            {"worker_id": self.worker_id, "reason": reason},
        )

    def command(self, files: StepFiles, argv: tuple[str, ...]) -> tuple[str, ...]:
        """The program, and then the packing of its outputs (``PACK_SCRIPT``)."""
        packing = (files.outputs, str(files.folder / ARCHIVE), str(PART_BYTES))
        return ("sh", "-c", PACK_SCRIPT, "khai-pack", *packing, *argv)

    def fetch(self, files: StepFiles, run: RunTransfers) -> None:
        """Bring the outputs back into the step's folder here: the worker uploads the archive that the
        program ended with, and its parts are downloaded, checked by size and SHA-256, and unpacked."""
        outputs = self.jobs / files.name / OUTPUTS
        if outputs.is_dir():
            return
        for left in outputs.parent.glob(f".{ARCHIVE}-*"):  # by a gateway that broke off while it unpacked
            shutil.rmtree(left, ignore_errors=True)
        prefix = f"{self._steps_url(files)}job/{ARCHIVE}/"
        packed_outputs = ObjectTransfer(direction=TransferDirection.UPLOAD, url=prefix)
        parts = sorted(run((packed_outputs,), None), key=lambda part: part.uri)
        if not parts:
            raise StepFailed(Cause.BAD_OUTPUT, "The worker uploaded no outputs")
        with tempfile.TemporaryDirectory(dir=outputs.parent, prefix=f".{ARCHIVE}-") as folder:
            local = {}
            for number, part in enumerate(parts):
                if not part.uri.startswith(prefix):
                    raise _foreign_output(part.uri)
                local[part.uri] = Path(folder) / f"part-{number:05d}"
            self._download(local)
            packed = Path(folder) / "outputs.tar.gz"
            with packed.open("wb") as sink:
                for part in parts:
                    path = local[part.uri]
                    if (path.stat().st_size, file_sha256(path)) != (part.size_bytes, part.sha256):
                        raise _foreign_output(part.uri)
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, sink)
                    path.unlink()
            unpacked = Path(folder) / OUTPUTS
            unpacked.mkdir()
            unpack(packed, unpacked)
            unpacked.replace(outputs)

    def fetch_one(self, files: StepFiles, name: str, run: RunTransfers) -> Path | None:
        """One output of a program that failed (its own report of the failure), or None when there is none."""
        url = f"{self._steps_url(files)}job/{OUTPUTS}/{name}"
        file = self.jobs / files.name / f"failed-{name}"
        if not file.is_file():
            try:
                run((ObjectTransfer(direction=TransferDirection.UPLOAD, url=url),), None)
            except NotMoved:
                return None
            self._download({url: file})
        return file


class Relay(Protocol):
    """The gateway's end of the worker channel: it gives workers files, and takes theirs. Files from a worker
    are in a folder of its own until they are taken or discarded."""

    def offer(self, files: Mapping[str, Path]) -> None:
        """Let workers read these files, by their URLs."""
        ...

    def withdraw(self, urls: Iterable[str]) -> None:
        """End one offer of each URL."""
        ...

    def accept(self, prefix: str) -> None:
        """Take files from workers whose URLs start with ``prefix``, until ``discard``."""
        ...

    def take(self, files: Mapping[str, Path]) -> None:
        """Move files that have arrived to their places."""
        ...

    def discard(self, prefix: str) -> None:
        """Take nothing more below ``prefix``, and delete what is still here of it."""
        ...


class GatewayChannel(ObjectStorage):
    """The way to a worker that has none of the gateway's folders, at a site without object storage: over the
    worker channel, part by part. To the worker it looks like object storage whose objects are here.

    ``relay`` reads a file for the worker where it is, so nothing is copied for that. It gives each file only
    while a step is being sent. What a worker brings is in the relay's folder only until it is unpacked:
    whatever happens in between, ``fetch`` leaves nothing there.
    """

    KIND = "channel"

    def __init__(self, jobs: Path, worker_id: str, record: "FileRecord", relay: Relay) -> None:
        super().__init__(jobs, f"{GATEWAY_OBJECTS}khai/", worker_id, record, self._offer, relay.take)
        self._relay, self.source = relay, "the gateway"
        self._offered: list[str] = []

    def _offer(self, files: Mapping[str, Path]) -> None:
        self._offered.extend(files)
        self._relay.offer(files)

    def _store(self, digests: Sequence[str], objects: Mapping[str, Path]) -> None:
        """Offer these objects. Nothing remembers them as stored: the offer ends with ``send``."""
        self._offer({self._object_url(sha256): objects[sha256] for sha256 in digests})

    def send(self, files: StepFiles, run: RunTransfers) -> None:
        """Give the worker every file that the step reads and that it lacks."""
        try:
            super().send(files, run)
        finally:
            self._relay.withdraw(self._offered)
            self._offered = []

    def fetch(self, files: StepFiles, run: RunTransfers) -> None:
        """Bring the outputs back into the step's folder here."""
        with self._accepted(f"{self._steps_url(files)}job/{ARCHIVE}/"):
            super().fetch(files, run)

    def fetch_one(self, files: StepFiles, name: str, run: RunTransfers) -> Path | None:
        """One output of a program that failed, or None when there is none."""
        with self._accepted(f"{self._steps_url(files)}job/{OUTPUTS}/{name}"):
            return super().fetch_one(files, name, run)

    @contextmanager
    def _accepted(self, prefix: str) -> Iterator[None]:
        self._relay.accept(prefix)
        try:
            yield
        finally:
            self._relay.discard(prefix)


def carried(way: Any) -> bool:
    """Whether files are carried to the worker, which then has copies of its own."""
    return way.KIND != SharedFolders.KIND


def _download(url: str, file: Path, sha256: str | None = None) -> ObjectTransfer:
    return ObjectTransfer(
        direction=TransferDirection.DOWNLOAD,
        url=url,
        sha256=sha256 or file_sha256(file),
        size_bytes=file.stat().st_size,
    )


def _foreign_output(uri: str) -> StepFailed:
    return StepFailed(Cause.BAD_OUTPUT, f"{uri} is not what the worker packed as the step's outputs")


def _batches(items: Sequence[Any], size: int = MAX_JOB_TRANSFERS) -> list[Sequence[Any]]:
    """``items`` in order, at most ``size`` at a time."""
    return [items[start : start + size] for start in range(0, len(items), size)]


def _files_under(path: Path, ancestors: frozenset[str] = frozenset()) -> Iterator[Path]:
    """``path`` when it is a file, else every file under the folder in order, links followed (a folder never
    into itself)."""
    if path.is_file():
        yield path
        return
    real = os.path.realpath(path)
    if not path.is_dir() or real in ancestors:
        return
    for child in sorted(path.iterdir()):
        yield from _files_under(child, ancestors | {real})


def object_key(url: str) -> str:
    """The key an object URL names (``s3://<bucket>/<key>``, ``khai://gateway/<key>`` or path style
    ``http(s)://<host>/<bucket>/<key>``), which is also where a worker keeps the object in its data
    directory."""
    parts = urlsplit(url)
    path = parts.path.lstrip("/")
    return path.partition("/")[2] if parts.scheme in ("http", "https") else path


def output_file(folder: Path, name: str) -> Path | None:
    """The file ``name`` that a program wrote to its outputs ``folder``; None when there is none.
    ``StepFailed`` (``bad_output``) when it lies outside: with a link, a program could name any file of this
    machine."""
    path = folder / name
    real = Path(os.path.realpath(path))
    if not real.is_relative_to(os.path.realpath(folder)):
        raise StepFailed(
            Cause.BAD_OUTPUT, f"The output {name} leads out of the outputs folder", {"path": name}
        )
    return path if real.is_file() else None


def unpack(archive: Path, folder: Path) -> int:
    """Unpack the gzip'd tar ``archive`` into ``folder``; how many files it held. ``StepFailed``
    (``bad_output``) for anything but files and folders inside ``folder``: the program chose the names."""
    count = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts or not (member.isfile() or member.isdir()):
                raise StepFailed(
                    Cause.BAD_OUTPUT,
                    f"The outputs hold {member.name!r}, which is no file or folder of theirs",
                )
            target = folder.joinpath(*relative.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            count += 1
    return count


class FileRecord:
    """What is known about the files that go through object storage, in a small SQLite file: the SHA-256 of a
    file of this site while its size and time stay the same, which objects were uploaded, and which ones each
    worker holds. It only saves work: when an object is gone after all, it is sent again."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path, self._lock = path, threading.Lock()
        with self._lock, closing(self._connect()) as db, db:
            db.executescript(
                "CREATE TABLE IF NOT EXISTS digests"
                " (path TEXT PRIMARY KEY, size INTEGER, mtime_ns INTEGER, sha256 TEXT);"
                "CREATE TABLE IF NOT EXISTS stored (sha256 TEXT PRIMARY KEY);"
                "CREATE TABLE IF NOT EXISTS held"
                " (worker_id TEXT, sha256 TEXT, PRIMARY KEY (worker_id, sha256));"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path, timeout=30)

    def sha256(self, file: Path) -> str:
        """The SHA-256 of ``file``; computed again only when its size or time changed."""
        status = file.stat()
        known = (status.st_size, status.st_mtime_ns)
        with self._lock, closing(self._connect()) as db:
            row = db.execute(
                "SELECT size, mtime_ns, sha256 FROM digests WHERE path = ?", (str(file),)
            ).fetchone()
        if row is not None and row[:2] == known:
            return row[2]
        sha256 = file_sha256(file)
        with self._lock, closing(self._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO digests VALUES (?, ?, ?, ?)", (str(file), *known, sha256))
        return sha256

    def not_stored(self, digests: Iterable[str]) -> list[str]:
        """Those of ``digests`` that were not uploaded yet, in order."""
        return self._unknown("SELECT sha256 FROM stored WHERE 1 ", (), digests)

    def stored(self, digests: Iterable[str]) -> None:
        """Object storage has ``digests`` now."""
        self._change("INSERT OR IGNORE INTO stored VALUES (?)", [(sha256,) for sha256 in digests])

    def not_held(self, worker_id: str, digests: Iterable[str]) -> list[str]:
        """Those of ``digests`` that the worker was not given yet, in order."""
        return self._unknown("SELECT sha256 FROM held WHERE worker_id = ? ", (worker_id,), digests)

    def held(self, worker_id: str, digests: Iterable[str]) -> None:
        """The worker has ``digests`` now."""
        self._change("INSERT OR IGNORE INTO held VALUES (?, ?)", [(worker_id, one) for one in digests])

    def lost(self, worker_id: str, digests: Iterable[str]) -> None:
        """The worker may not have ``digests`` any more."""
        self._change(
            "DELETE FROM held WHERE worker_id = ? AND sha256 = ?", [(worker_id, one) for one in digests]
        )

    def _unknown(self, query: str, values: tuple[str, ...], digests: Iterable[str]) -> list[str]:
        wanted, known = list(dict.fromkeys(digests)), set()
        with self._lock, closing(self._connect()) as db:
            for batch in _batches(wanted, LOOKUP_SIZE):
                marks = ", ".join("?" * len(batch))
                known.update(
                    one for (one,) in db.execute(f"{query}AND sha256 IN ({marks})", (*values, *batch))
                )
        return [sha256 for sha256 in wanted if sha256 not in known]

    def _change(self, statement: str, rows: list[tuple[str, ...]]) -> None:
        with self._lock, closing(self._connect()) as db, db:
            db.executemany(statement, rows)


# ---- which way ---------------------------------------------------------------------------------------------
def written_token(folder: Path) -> str | None:
    """A new random token, written atomically to the folder's check file; None when the gateway cannot write
    there. A worker that reads the same token has the same folder."""
    token = secrets.token_hex(MOUNT_TOKEN_BYTES)
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=".khai-mount-", dir=folder)
    except OSError:
        return None
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(token)
        os.chmod(temporary, MOUNT_TOKEN_MODE)
        os.replace(temporary, folder / MOUNT_CHECK_FILE)
    except OSError:
        Path(temporary).unlink(missing_ok=True)
        return None
    return token


def unshared_reasons(unshared: Mapping[str, str]) -> str:
    """Why a worker does not have these folders, in words."""
    return "; ".join(
        f"{folder}: {UNSHARED_REASONS.get(code, code)}" for folder, code in sorted(unshared.items())
    )


__all__ = [
    "FileRecord",
    "GatewayChannel",
    "INPUTS",
    "NotMoved",
    "OTHER_FOLDER",
    "OUTPUTS",
    "ObjectStorage",
    "Relay",
    "RunTransfers",
    "SharedFolders",
    "SiteFolder",
    "StepFiles",
    "UNWRITABLE",
    "carried",
    "object_key",
    "output_file",
    "unpack",
    "unshared_reasons",
    "written_token",
]
