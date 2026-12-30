# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral Jobs, execution observations and terminal evidence.

These records describe one operation, not a DEFT recipe or its scientific
payload: a container operation, object transfers between object storage and the
worker before and after it, or transfers alone. Providers resolve targets,
enforce resource support, operate the container runtime and interpret object
URLs. All records use schema version one; ``JobSpec.pre_transfers``,
``JobSpec.post_transfers``, ``JobSpec.links``, ``ContainerSpec.data_dir_mount``,
``ContainerSpec.data_mounts``, ``ContainerSpec.data_scratch``,
``ContainerSpec.credentials``, ``ContainerSpec.progress_file`` and
``ContainerSpec.cancel_file`` are compatible additions whose empty values leave Job
and Project identities unchanged.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import PurePosixPath
from typing import Any, Mapping
from urllib.parse import urlsplit

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ErrorCategory, ErrorInfo, ValidationError
from khai.core.validation import require_non_empty, validate_timestamps

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PINNED_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}")
_ENVIRONMENT_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_GPU_DEVICE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*")
MAX_JOB_TRANSFERS = 256
MAX_OBJECT_URL_CHARS = 2048
# The object URLs of files that the gateway itself gives and takes, over the worker channel, at a site without
# object storage. They have no credentials either: only a Job that names such a URL can use it.
GATEWAY_OBJECTS = "khai://gateway/"
_FIRST_PRINTABLE = 0x20
_DELETE_CONTROL = 0x7F
_OPTIONAL_JOB_FIELDS = ("pre_transfers", "post_transfers", "links")  # left out of the digest while empty
# ContainerSpec fields added later, by their unset wire value: left out of identity digests while unset.
_OPTIONAL_CONTAINER_FIELDS = {
    "data_dir_mount": None,
    "data_mounts": [],
    "data_scratch": None,
    "credentials": [],
    "progress_file": None,
    "cancel_file": None,
}


def _text(name: str, value: str) -> None:
    require_non_empty(name, value)
    if "\x00" in value:
        raise ValidationError("invalid_job_text", "Job text cannot contain NUL", {"field": name})


def _absolute_path(name: str, value: str) -> None:
    _text(name, value)
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or value.startswith("//"):
        raise ValidationError(
            "invalid_job_path", "Expected an absolute POSIX path without parent traversal", {"field": name}
        )


def _data_folder(name: str, value: str) -> None:
    """Check a folder that is named relative to the worker's data directory."""
    _text(name, value)
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value or not path.parts:
        raise ValidationError(
            "invalid_job_path",
            "Expected a folder inside the data directory, without parent traversal",
            {"field": name},
        )


def _require_object_url(value: str) -> None:
    """Check the provider-neutral shape of an object URL; its storage provider parses the rest.

    The URL needs a scheme, an authority and a path, and cannot carry a query, fragment or user
    information, so neither a presigned URL nor a credential can become part of a Job request.
    """
    _text("url", value)
    if (
        len(value) > MAX_OBJECT_URL_CHARS
        or any(ord(char) < _FIRST_PRINTABLE or ord(char) == _DELETE_CONTROL for char in value)
        or "?" in value
        or "#" in value
    ):
        raise _invalid_object_url()
    try:
        parts = urlsplit(value)
    except ValueError:
        raise _invalid_object_url() from None
    if not parts.scheme or not parts.netloc or "@" in parts.netloc or not parts.path.startswith("/"):
        raise _invalid_object_url()


def _invalid_object_url() -> ValidationError:
    return ValidationError("invalid_object_url", "Invalid object URL", {"field": "url"})


@dataclass(frozen=True, kw_only=True)
class JobKey(WireRecord):
    """One Job in its configured owner, workspace, execution target and Run.

    Scope is partition identity, not authentication. A provider must check this
    key against its configured scope and target before any read or side effect.
    """

    scope: AccessScope
    target_id: str
    execution: ExecutionRef

    def _validate(self) -> None:
        _text("target_id", self.target_id)
        if self.execution.job_id is None:
            raise ValidationError("missing_job_identity", "A Job requires Plan, Project, Run and Job IDs")


@dataclass(frozen=True, kw_only=True)
class BindMount(WireRecord):
    """An explicit target-host path exposed at a container path.

    The source belongs to the execution target; it is not a path to upload from
    the caller's machine. Data staging belongs to the configured storage layer.
    Providers must validate mount access before execution.
    """

    source: str
    target: str
    read_only: bool = True

    def _validate(self) -> None:
        _absolute_path("source", self.source)
        _absolute_path("target", self.target)


@dataclass(frozen=True, kw_only=True)
class DataMount(WireRecord):
    """One folder of the worker's data directory exposed at a container path.

    ``folder`` is relative to that directory, which only the worker knows. The provider creates a
    missing folder. A container that names its folders sees nothing else of the data directory,
    unlike one with ``ContainerSpec.data_dir_mount``.
    """

    folder: str
    target: str
    read_only: bool = True

    def _validate(self) -> None:
        _data_folder("folder", self.folder)
        _absolute_path("target", self.target)


@dataclass(frozen=True, kw_only=True)
class ResourceRequirements(WireRecord):
    """Requested limits and devices; an empty GPU tuple requests no GPU access.

    ``all`` may be the only device selector. Otherwise selectors are distinct
    explicit IDs interpreted and capability-checked by the selected backend.
    Providers must reject unsupported requests rather than ignore them.
    """

    cpu_millis: int | None = None
    memory_bytes: int | None = None
    gpu_devices: tuple[str, ...] = ()

    def _validate(self) -> None:
        for name in ("cpu_millis", "memory_bytes"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValidationError("invalid_job_resources", "Resource limits must be positive")
        devices = self.gpu_devices
        if any(
            (
                len(set(devices)) != len(devices),
                "all" in devices and devices != ("all",),
                any(_GPU_DEVICE.fullmatch(device) is None for device in devices),
            )
        ):
            raise ValidationError("invalid_gpu_devices", "Use distinct device IDs or the sole selector 'all'")


# The name by which a container reaches the machine its worker runs on (``ContainerSpec``).
HOST_GATEWAY_ALIAS = "host.docker.internal"


@dataclass(frozen=True, kw_only=True)
class ContainerSpec(WireRecord):
    """Pinned image and explicit entrypoint/arguments for a container operation.

    ``argv[0]`` is the per-Job operation entrypoint; remaining values are literal
    arguments, never an implicit shell command. For a persistent container, the
    provider configures its separate startup command and checks compatibility
    with the immutable image, mounts and resource profile before executing this
    operation. Environment and workdir apply to this operation. Environment
    values must be nonsecret; credential resolution is a provider responsibility.
    This record validates an immutable SHA-256 image reference, not registry
    availability or runtime support. ``docker_options`` is finite JSON for the
    configured Docker provider. Core checks JSON shape and option-key text;
    the provider validates SDK options and rejects overrides of framework-owned
    identity, mounts, resources and lifecycle settings before external effects.

    ``data_dir_mount`` is the container path where the worker mounts its data
    directory read-write: the directory a Job's transfers save to and read from.
    The worker chooses that directory, so the request never names a worker path.
    It is part of the persistent container's profile, like ``mounts``. ``data_mounts``
    mounts single folders of that directory instead, so a container sees only the
    files it was given; it cannot be combined with ``data_dir_mount``. ``data_scratch``
    names the folder of that directory that belongs to this container alone: the
    provider deletes it, as far as it may, once the container has ended.

    ``credentials`` names the environment variables that hold the operation's
    secrets (an API key): distinct names, none also given a value in
    ``environment``. The provider resolves each value when it starts the
    operation and puts it only in that operation's environment, so no value is
    part of this record, its request digest or a journal. A Project's startup
    container declares none.

    ``progress_file`` is a file to which the operation adds a line now and then to say how
    far it is; the provider hands out the newest one (``ComputePort.progress``).
    ``cancel_file`` is one that the operation looks for: once it is there, the operation
    ends at its next safe point, and the provider creates it to ask for that
    (``ComputePort.cancel``). Both are container paths, directly in a folder that the
    container mounts to write to. They belong to the operation, as ``argv`` does.

    Every container the worker creates with a network resolves ``HOST_GATEWAY_ALIAS`` to the
    worker's own machine (Docker's ``host-gateway``), so an operation reaches a server on that
    machine that listens on its network interfaces.
    """

    image: str
    argv: tuple[str, ...] = field(repr=False)
    environment: Mapping[str, str] = field(default_factory=dict, repr=False)
    mounts: tuple[BindMount, ...] = ()
    data_dir_mount: str | None = None
    data_mounts: tuple[DataMount, ...] = ()
    data_scratch: str | None = None
    resources: ResourceRequirements = field(default_factory=ResourceRequirements)
    workdir: str | None = None
    docker_options: Mapping[str, Any] = field(default_factory=dict, repr=False)
    credentials: tuple[str, ...] = ()
    progress_file: str | None = None
    cancel_file: str | None = None

    def _validate(self) -> None:
        if _PINNED_IMAGE.fullmatch(self.image) is None:
            raise ValidationError(
                "unpinned_container_image", "A container image must include a SHA-256 digest"
            )
        if not self.argv:
            raise ValidationError(
                "missing_container_entrypoint", "An explicit container entrypoint is required"
            )
        _text("argv[0]", self.argv[0])
        if any("\x00" in argument for argument in self.argv):
            raise ValidationError("invalid_job_argument", "Container arguments cannot contain NUL")
        if any(
            _ENVIRONMENT_NAME.fullmatch(name) is None or "\x00" in value
            for name, value in self.environment.items()
        ):
            raise ValidationError("invalid_job_environment", "Invalid environment name or value")
        if (
            any(_ENVIRONMENT_NAME.fullmatch(name) is None for name in self.credentials)
            or len(set(self.credentials)) != len(self.credentials)
            or set(self.credentials) & set(self.environment)
        ):
            raise ValidationError(
                "invalid_job_credentials",
                "Credentials are distinct environment names not also given a value in the environment",
            )
        destinations = [str(PurePosixPath(mount.target)) for mount in (*self.mounts, *self.data_mounts)]
        if self.data_mounts and self.data_dir_mount is not None:
            raise ValidationError(
                "invalid_job_path",
                "A container mounts the whole data directory or folders of it, not both",
                {"field": "data_mounts"},
            )
        if self.data_scratch is not None:
            _data_folder("data_scratch", self.data_scratch)
        if self.data_dir_mount is not None:
            _absolute_path("data_dir_mount", self.data_dir_mount)
            if len(PurePosixPath(self.data_dir_mount).parts) < 2:
                raise ValidationError(
                    "invalid_job_path", "Cannot mount over the container root", {"field": "data_dir_mount"}
                )
            destinations.append(str(PurePosixPath(self.data_dir_mount)))
        if len(set(destinations)) != len(destinations):
            raise ValidationError("duplicate_mount_target", "Container mount destinations must be unique")
        if self.workdir is not None:
            _absolute_path("workdir", self.workdir)
        writable = {
            PurePosixPath(mount.target) for mount in (*self.mounts, *self.data_mounts) if not mount.read_only
        }
        for name in ("progress_file", "cancel_file"):
            file = getattr(self, name)
            if file is None:
                continue
            _absolute_path(name, file)
            if not PurePosixPath(file).name or PurePosixPath(file).parent not in writable:
                raise ValidationError(
                    "invalid_job_path",
                    "Expected a file directly in a folder that the container mounts to write to",
                    {"field": name},
                )
        for name in self.docker_options:
            _text("docker_options key", name)


class TransferDirection(str, Enum):
    """Which way a transfer moves data: from object storage to the worker, or back."""

    DOWNLOAD = "download"
    UPLOAD = "upload"


@dataclass(frozen=True, kw_only=True)
class ObjectTransfer(WireRecord):
    """One object, or every object under a prefix, moved between object storage and the worker.

    ``url`` names an object, or with a trailing "/" a prefix, in the URL forms the configured
    storage provider accepts. The request names no worker path: the worker saves a download
    to, and reads an upload from, its own data directory, at the path its storage provider
    derives from the URL (for S3, the object key). The item carries no credentials: the worker
    asks its host for a presigned URL for each object while the Job runs, and the host signs it
    with its own credentials. A URL below ``GATEWAY_OBJECTS`` goes over the worker channel instead, and there
    a download names one object. ``sha256`` and ``size_bytes`` are optional expectations a
    single-object download is verified against.
    """

    direction: TransferDirection
    url: str
    sha256: str | None = None
    size_bytes: int | None = None

    @property
    def is_prefix(self) -> bool:
        """Whether ``url`` names a prefix rather than one object: it ends in "/"."""
        return self.url.endswith("/")

    def _validate(self) -> None:
        _require_object_url(self.url)
        if self.sha256 is None and self.size_bytes is None:
            return
        if self.direction is not TransferDirection.DOWNLOAD or self.is_prefix:
            raise ValidationError(
                "invalid_transfer", "Only a single-object download can carry an expected checksum or size"
            )
        if self.sha256 is not None and _SHA256.fullmatch(self.sha256) is None:
            raise ValidationError("invalid_transfer", "Expected SHA-256 must be lowercase hex")
        if self.size_bytes is not None and self.size_bytes < 0:
            raise ValidationError("invalid_transfer", "Expected size must be nonnegative")


@dataclass(frozen=True, kw_only=True)
class ObjectLinks(WireRecord):
    """Downloaded objects that a Job reads under names of its own.

    Many Jobs read the same objects, so a worker keeps each one once, by its SHA-256, under the
    prefix ``source``. ``listing`` is an object the Job downloads first: a JSON object that maps
    each name to the SHA-256 of the file behind it. The worker links every name into the prefix
    ``destination``, the Job's own folder, without another copy. As with ``ObjectTransfer``, the
    request names no worker path: each URL stands for the path its storage provider derives from it.
    """

    listing: str
    source: str
    destination: str

    def _validate(self) -> None:
        for url in (self.listing, self.source, self.destination):
            _require_object_url(url)
        if self.listing.endswith("/") or not self.source.endswith("/") or not self.destination.endswith("/"):
            raise ValidationError(
                "invalid_object_links", "Links need the URL of a listing and two prefixes that end in /"
            )


@dataclass(frozen=True, kw_only=True)
class JobSpec(WireRecord):
    """Immutable operation request; a submission key must never name new work.

    A Job runs up to three phases in order: its ``pre_transfers``, its ``container``
    operation, then its ``post_transfers``. Each phase is optional, but a Job has at least
    one, and a phase starts only after the previous one succeeded. Transfers run in order
    inside the worker service, not in the container, and no two transfers of a Job may move
    the same URL in the same direction. ``links`` belong to the first phase: they are made once the
    ``pre_transfers`` are done. Input references identify already published artifacts of the
    container operation. They do not authorize implicit download, source mutation or upload
    by a compute plugin.
    """

    key: JobKey
    submission_key: str
    container: ContainerSpec | None = None
    input_artifacts: tuple[ArtifactRef, ...] = ()
    pre_transfers: tuple[ObjectTransfer, ...] = ()
    post_transfers: tuple[ObjectTransfer, ...] = ()
    links: ObjectLinks | None = None

    @property
    def transfers(self) -> tuple[ObjectTransfer, ...]:
        """Every transfer of the Job in the order they run: pre transfers, then post transfers."""
        return self.pre_transfers + self.post_transfers

    def _validate(self) -> None:
        _text("submission_key", self.submission_key)
        transfers = self.transfers
        if self.container is None and not transfers:
            raise ValidationError(
                "invalid_job_spec", "A Job runs a container operation, object transfers or both"
            )
        if self.input_artifacts and self.container is None:
            raise ValidationError("invalid_job_spec", "Input artifacts belong to a container operation")
        if len(transfers) > MAX_JOB_TRANSFERS:
            raise ValidationError(
                "too_many_transfers", f"A Job carries at most {MAX_JOB_TRANSFERS} transfers"
            )
        if self.links is not None and not any(
            transfer.url == self.links.listing and transfer.direction is TransferDirection.DOWNLOAD
            for transfer in self.pre_transfers
        ):
            raise ValidationError("invalid_object_links", "A Job downloads the listing of its links first")
        moves = {(transfer.direction, transfer.url) for transfer in transfers}
        if len(moves) != len(transfers):
            raise ValidationError(
                "duplicate_transfer_destination", "Two transfers of a Job move the same URL the same way"
            )


@dataclass(frozen=True, kw_only=True)
class JobHandle(WireRecord):
    """Stable request identity; contains no live process, transport or SDK handle.

    ``request_digest`` is a SHA-256 of the full canonical submitted JobSpec.
    Providers must verify it when reconciling a stored or remote job.
    """

    key: JobKey
    submission_key: str
    request_digest: str

    def _validate(self) -> None:
        _text("submission_key", self.submission_key)
        if _SHA256.fullmatch(self.request_digest) is None:
            raise ValidationError("invalid_request_digest", "Request digest must be lowercase SHA-256")


class JobAdmissionState(str, Enum):
    """Durable worker acceptance or rejection of an immutable Job identity."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"


@dataclass(frozen=True, kw_only=True)
class JobAdmission(WireRecord):
    """Durable admission evidence for the exact immutable Job request.

    Acceptance does not prove execution or completion. A rejection is a durable
    tombstone: the same Job identity must never subsequently launch. No receipt
    means no evidence, not proof that a request was never accepted.
    """

    handle: JobHandle
    state: JobAdmissionState
    error: ErrorInfo | None = None

    def _validate(self) -> None:
        if (self.state is JobAdmissionState.REJECTED) != (self.error is not None):
            raise ValidationError("invalid_job_admission", "Only rejected admission requires an error")


class JobState(str, Enum):
    """Observable operation lifecycle, including uncertain execution outcomes."""

    SUBMITTED = "submitted"
    STARTING = "starting"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"

    @property
    def terminal(self) -> bool:
        """Unknown observation or transport failure is not a terminal outcome."""
        return self in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED)


def _outcome(state: JobState, exit_code: int | None, error: ErrorInfo | None) -> None:
    if state is JobState.SUCCEEDED and (exit_code != 0 or error is not None):
        raise ValidationError("invalid_job_outcome", "Success requires exit code zero and no error")
    if state is JobState.FAILED and (error is None or exit_code == 0):
        raise ValidationError(
            "invalid_job_outcome", "Failure requires an error and cannot have exit code zero"
        )
    if state is JobState.CANCELLED and error is not None and error.category is not ErrorCategory.CANCELLED:
        raise ValidationError(
            "invalid_job_outcome", "Cancellation diagnostics must use the cancelled category"
        )
    if not state.terminal and exit_code is not None:
        raise ValidationError("invalid_job_outcome", "Nonterminal observations cannot carry an exit code")
    if not state.terminal and state is not JobState.UNKNOWN and error is not None:
        raise ValidationError("invalid_job_outcome", "Uncertain observations belong in the unknown state")


@dataclass(frozen=True, kw_only=True)
class JobSnapshot(WireRecord):
    """Durable observation; stop intent alone never proves a job has stopped.

    Providers confirm terminal state from execution evidence before publishing
    it. An uncertain target/transport observation remains UNKNOWN, not FAILED.
    """

    handle: JobHandle
    state: JobState
    version: int
    created_at: str
    updated_at: str
    container_id: str | None = None
    exit_code: int | None = None
    error: ErrorInfo | None = None
    cancel_requested: bool = False

    def _validate(self) -> None:
        if self.version < 0:
            raise ValidationError("invalid_job_version", "Job version must be nonnegative")
        validate_timestamps(self.created_at, self.updated_at)
        if self.container_id is not None:
            _text("container_id", self.container_id)
        _outcome(self.state, self.exit_code, self.error)
        if self.state is JobState.CANCELLED and not self.cancel_requested:
            raise ValidationError(
                "missing_cancel_intent", "Cancelled state requires persisted cancellation intent"
            )


@dataclass(frozen=True, kw_only=True)
class JobResult(WireRecord):
    """Confirmed terminal operation outcome; success does not imply CV quality.

    ArtifactRefs must refer to actually published immutable objects. Failed or
    cancelled operations may retain published diagnostic artifacts as evidence.
    """

    handle: JobHandle
    state: JobState
    exit_code: int | None = None
    error: ErrorInfo | None = None
    artifacts: tuple[ArtifactRef, ...] = ()

    def _validate(self) -> None:
        if not self.state.terminal:
            raise ValidationError("nonterminal_job_result", "A JobResult requires confirmed terminal state")
        _outcome(self.state, self.exit_code, self.error)


@dataclass(frozen=True, kw_only=True)
class JobLogs(WireRecord):
    """Bounded operational log output, not an immutable published artifact.

    Text is excluded from repr but deliberately included in explicit wire
    serialization. Providers must apply configured redaction and byte limits.
    """

    handle: JobHandle
    text: str = field(repr=False)
    truncated: bool = False
    incomplete: bool = False


def job_spec_digest(spec: JobSpec) -> str:
    """Hash the complete schema-one request using canonical compact UTF-8 JSON.

    Object keys are sorted and non-ASCII characters are JSON-escaped. Equivalent
    mapping insertion orders produce the same digest; sequence order remains
    significant. The digest binds all version envelopes and execution settings.
    Empty ``pre_transfers`` and ``post_transfers`` lists, unset ``links``, ``data_dir_mount``,
    ``data_scratch``, ``progress_file`` and ``cancel_file``, and empty ``data_mounts`` and
    ``credentials`` are left out, so Jobs keep the digests they had before those fields existed,
    and stored identities stay valid.
    """
    if not isinstance(spec, JobSpec):
        raise ValidationError("invalid_job_spec", "Expected a validated JobSpec")
    canonical = spec.to_dict()
    for name in _OPTIONAL_JOB_FIELDS:
        if not canonical[name]:
            del canonical[name]
    if canonical["container"] is not None:
        canonical["container"] = canonical_container(canonical["container"])
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def canonical_container(container: Mapping[str, Any]) -> dict[str, Any]:
    """Return a ContainerSpec's wire form for identity digests.

    Fields added to ContainerSpec later are left out while unset, so Job and Project
    identities computed before they existed stay valid.
    """
    return {
        name: value
        for name, value in container.items()
        if not (name in _OPTIONAL_CONTAINER_FIELDS and value == _OPTIONAL_CONTAINER_FIELDS[name])
    }


def job_handle(spec: JobSpec) -> JobHandle:
    """Derive request identity without accepting, launching or persisting a Job."""
    digest = job_spec_digest(spec)
    return JobHandle(key=spec.key, submission_key=spec.submission_key, request_digest=digest)
