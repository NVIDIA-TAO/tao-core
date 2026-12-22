# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-use local authorization for read-only script inputs, independent of CV."""

import base64
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import NamedTuple

from khai.core.contracts.script_provenance import project_identity
from khai.core.errors import ValidationError
from khai.integrations.storage.local_datasets import DirectoryRef, directory

_MAX_BYTES = 64 * 1024
_LIFETIME = 60
_SYSTEM = tuple(map(Path, (
    "/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/proc", "/run", "/sbin", "/sys",
    "/usr", "/var/lib", "/var/log", "/var/run", "/sandbox", "/tmp/khai-exec",
)))
_PRIVATE = {
    ".ssh", ".aws", ".azure", ".codex", ".config", ".docker", ".env", ".gnupg", ".khai", ".kube",
}


def _validate_paths(work: Path, paths: tuple[Path, ...], protected: tuple[Path, ...]) -> None:
    """Reject sensitive or overlapping paths. Only the trusted protected paths are resolved."""
    if not 1 <= len(paths) <= 8:
        raise ValueError
    home = Path.home()
    blocked = [*_SYSTEM, Path(tempfile.gettempdir()) / "khai-exec", work, *protected]
    blocked.extend(path.resolve() for path in protected)
    for path in paths:
        if (
            not isinstance(path, Path) or path.anchor != "/" or ".." in path.parts
            or len(path.parts) < 3 or len(str(path).encode()) >= 4096 or not str(path).isprintable()
            or path.parent in (Path("/home"), Path("/localhome")) or home.is_relative_to(path)
            or not _PRIVATE.isdisjoint(path.parts)
            or any(path.is_relative_to(root) or root.is_relative_to(path) for root in blocked)
        ):
            raise ValueError
        blocked.append(path)


def _pin(
    stack: ExitStack, work: Path, paths: tuple[Path, ...], protected: tuple[Path, ...],
) -> tuple[DirectoryRef, ...]:
    _validate_paths(work, paths, protected)
    refs = []
    for path in paths:
        # Hold the approved directories open so a replacement cannot reuse their inodes.
        fd = stack.enter_context(directory(path))
        ref = DirectoryRef.of(path, fd)
        if any((other.device, other.inode) == (ref.device, ref.inode) for other in refs):
            raise ValueError
        refs.append(ref)
    return tuple(refs)


def _check_workspace(fd: int, *, private: bool = False) -> None:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ValueError
    if private and stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError


def check_session_workspace(work: Path) -> None:
    """Require a private gateway workspace shared only with the local CLI account."""
    try:
        with directory(work) as fd:
            _check_workspace(fd, private=True)
    except (OSError, ValueError):
        raise ValidationError(
            "invalid_host_inputs", "OpenShell sessions require an owner-only (0700) KHAI_WORK_DIR"
        ) from None


def worker_input_roots(root: Path, paths: tuple[Path, ...]) -> tuple[Path, ...]:
    """Check explicit local worker mount roots using the CLI's directory admission rules."""
    if not paths:
        return ()
    try:
        with ExitStack() as stack:
            return tuple(Path(ref.path) for ref in _pin(stack, root, paths, ()))
    except (ValueError, OSError):
        raise ValidationError("invalid_host_inputs", "Choose separate non-sensitive input directories") from None


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:32]


def _name(token: str) -> str:
    # A directory listing must not disclose the bearer token.
    return f".khai-inputs-{_digest(token.encode())}.json"


class GpuGrant(NamedTuple):
    """A local user's bounded session approval for one device on one worker."""

    worker: str
    device: int
    seconds: int

    def validate(self) -> None:
        """Validate both the CLI request and the file read by the gateway."""
        if (not isinstance(self.worker, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.worker)
                or type(self.device) is not int or not 0 <= self.device < 1024
                or type(self.seconds) is not int or not 1 <= self.seconds <= 3600):
            raise ValidationError("invalid_gpu_grant", "Choose a worker ID, GPU index and 1 to 3600 GPU seconds")


def _record(nonce: str, refs: tuple[DirectoryRef, ...], gpu: GpuGrant | None = None) -> bytes:
    record = {"schema": "khai.host-inputs.v1", "nonce": nonce, "inputs": refs}
    if gpu:
        gpu.validate()
        record.update(schema="khai.host-inputs.v2", gpu=gpu)
    return json.dumps(record, ensure_ascii=False).encode()


def _cleanup(parent: int, name: str, fd: int) -> None:
    with suppress(FileNotFoundError):
        if os.path.samestat(os.fstat(fd), os.stat(name, dir_fd=parent, follow_symlinks=False)):
            os.unlink(name, dir_fd=parent)


def _publish(stack: ExitStack, parent: int, data: bytes) -> str:
    """Bind one temporary file to a bearer token for the lifetime of its descriptor."""
    token = _digest(data)
    name = _name(token)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(name, flags, 0o600, dir_fd=parent)
    stack.callback(os.close, fd)
    stack.callback(_cleanup, parent, name, fd)
    if os.write(fd, data) != len(data):
        raise OSError
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return token


@contextmanager
def request_inputs(work: Path, paths: tuple[Path, ...], gpu: GpuGrant | None = None) -> Iterator[str]:
    """Authorize a local CLI request only while its file is held open and locked."""
    with ExitStack() as stack:
        try:
            parent = stack.enter_context(directory(work))
            _check_workspace(parent)
            refs = () if gpu and not paths else _pin(stack, work, paths, ())
            data = _record(secrets.token_hex(16), refs, gpu)
            if len(data) > _MAX_BYTES:
                raise ValueError
            token = _publish(stack, parent, data)
        except (OSError, ValueError):
            raise ValidationError(
                "invalid_host_inputs", "Choose 1 to 8 separate, absolute, non-sensitive input directories "
                "outside the trusted gateway workspace"
            ) from None
        yield token


def consume_inputs(work: Path, token: str, protected: tuple[Path, ...]) -> tuple[DirectoryRef, ...]:
    """Accept a directory-only authorization."""
    refs, gpu, _ = consume_grant(work, token, protected)
    if gpu:
        raise ValidationError("invalid_host_inputs", "Expected a directory-only authorization")
    return refs


def _claim(work: Path, token: str, *, limit: int = _MAX_BYTES, private: bool = False) -> tuple[bytes, str]:
    """Accept one active CLI grant. A failed claim never creates a new authorization."""
    try:
        if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
            raise ValueError
        name = _name(token)
        with directory(work) as parent:
            _check_workspace(parent, private=private)
            work_id = project_identity(*DirectoryRef.of(work, parent))
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as file:
                info = os.fstat(file.fileno())
                if (
                    not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > limit
                    or not 0 <= time.time() - info.st_mtime <= _LIFETIME
                ):
                    raise ValueError
                # A copied request or a crashed CLI cannot authorize a session.
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise ValueError
                os.unlink(name, dir_fd=parent)  # Only one racing consumer can succeed.
                data = file.read(limit + 1)
        if len(data) > limit or not secrets.compare_digest(_digest(data), token):
            raise ValueError
        return data, work_id
    except (OSError, ValueError):
        raise ValidationError(
            "invalid_host_inputs", "Missing, expired, changed or unsafe local input authorization"
        ) from None


def consume_grant(
    work: Path, token: str, protected: tuple[Path, ...],
) -> tuple[tuple[DirectoryRef, ...], GpuGrant | None, str]:
    """Consume the live approval once and bind its inputs to the pinned workspace."""
    data, work_id = _claim(work, token)
    try:
        raw = json.loads(data)
        if not isinstance(raw, dict) or raw.get("schema") not in ("khai.host-inputs.v1", "khai.host-inputs.v2"):
            raise ValueError
        with ExitStack() as stack:
            gpu = GpuGrant(*raw["gpu"]) if "gpu" in raw else None
            paths = tuple(Path(row[0]) for row in raw["inputs"])
            refs = () if gpu and not paths else _pin(stack, work, paths, protected)
            if _record(raw["nonce"], refs, gpu) != data:
                raise ValueError
            return refs, gpu, work_id
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
        raise ValidationError(
            "invalid_host_inputs", "Missing, expired, changed or unsafe local input authorization"
        ) from None


def _encode(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def _entry_count(files: dict, remaining: int) -> int:
    """Include the parent directories that the sandbox reconstructs from relative paths."""
    if not files or len(files) > remaining:
        raise ValueError
    directories = set()
    for name in files:
        directories.update(p for p in Path(name).parents if p.parts)
        if len(files) + len(directories) > remaining:
            raise ValueError
    if any(str(path) in files for path in directories):
        raise ValueError
    return len(files) + len(directories)


def _encode_project(files: dict[str, tuple[str, bool]], remaining: int) -> tuple[dict, int]:
    """Bound encoded bytes before allocating a CPU snapshot from an inspected text tree."""
    project = {}
    for name, (text, executable) in files.items():
        raw = text.encode()
        remaining -= 4 * ((len(raw) + 2) // 3)
        if remaining < 0:
            raise ValueError
        project[name] = [base64.b64encode(raw).decode("ascii"), executable]
    return project, remaining


@contextmanager
def request_snapshot(
    work: Path, paths: tuple[Path, ...], *, gpu: GpuGrant | None = None,
    report: Callable[[str], None] | None = None,
) -> Iterator[str]:
    """Authorize CPU snapshots and an optional, independent grant for one GPU."""
    from khai.core.interfaces.sandbox import MAX_SNAPSHOT_BYTES
    from khai.harness.tools._file_inspect import _INSPECT_ENTRIES, walk_text
    from khai.harness.tools._workspace import _snapshot

    if gpu is not None:
        gpu.validate()
    with ExitStack() as stack:
        try:
            parent = stack.enter_context(directory(work))
            _check_workspace(parent, private=True)
            refs = _pin(stack, work, paths, ())
            projects = []
            remaining = _INSPECT_ENTRIES
            budget = MAX_SNAPSHOT_BYTES
            for index, (path, ref) in enumerate(zip(paths, refs)):
                with directory(path) as root:
                    if DirectoryRef.of(path, root) != ref or any(part.startswith(".") for part in path.parts):
                        raise ValueError
                    files, _, excluded, _ = _snapshot(root, walk_text)
                remaining -= _entry_count(files, remaining)
                project, budget = _encode_project(files, budget)
                projects.append(project)
                if report:
                    detail = ", ".join(f"{key} {count}" for key, count in sorted(excluded.items()))
                    report(f"Input {index} includes {len(files)} text files. Excluded {detail or 'none'}.")
            payload = _encode(projects)
            if len(payload) > MAX_SNAPSHOT_BYTES:
                raise ValueError
            # The local envelope binds terminal review to the original host identities.
            # Only the payload after the newline can be sent to the worker.
            metadata = {
                "schema": "khai.input-snapshot.v1", "nonce": secrets.token_hex(16),
                "roots": refs, "work_id": project_identity(*DirectoryRef.of(work, parent)),
            }
            if gpu is not None:
                metadata.update(schema="khai.input-snapshot.v2", gpu=gpu)
            header = _encode(metadata)
            if len(header) >= _MAX_BYTES:
                raise ValueError
            token = _publish(stack, parent, header + b"\n" + payload)
        except (OSError, ValueError):
            raise ValidationError(
                "invalid_host_inputs", "Choose 1 to 8 separate absolute project folders with supported text "
                "files, at most 4096 entries and 8 MiB encoded. Use a private (0700) gateway workspace."
            ) from None
        yield token


def _check_snapshot(payload: bytes, count: int) -> list[dict]:
    """Independently enforce the text-project policy before exposing a grant to a worker."""
    from khai.harness.tools._file_inspect import _INSPECT_ENTRIES, _INSPECT_FILE_BYTES
    from khai.harness.tools._workspace import check_path

    projects = json.loads(payload)
    if not isinstance(projects, list) or len(projects) != count or _encode(projects) != payload:
        raise ValueError
    remaining = _INSPECT_ENTRIES
    for project in projects:
        if not isinstance(project, dict) or len(project) > remaining:
            raise ValueError
        for name, item in project.items():
            check_path("project/" + name)
            if (
                not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str)
                or type(item[1]) is not bool
            ):
                raise ValueError
            body = base64.b64decode(item[0], validate=True)
            if (
                len(body) > _INSPECT_FILE_BYTES or "\x00" in body.decode()
                or base64.b64encode(body).decode("ascii") != item[0]
            ):
                raise ValueError
        remaining -= _entry_count(project, remaining)
    return projects


def consume_snapshot(
    work: Path, token: str, protected: tuple[Path, ...],
) -> tuple[bytes, tuple[str, ...], str]:
    """Accept a CPU-only snapshot, with no GPU grant."""
    payload, ids, work_id, gpu = consume_session_grant(work, token, protected)
    if payload is None or gpu is not None:
        raise ValidationError("invalid_host_inputs", "Expected a CPU-only --snapshot grant")
    return payload, ids, work_id


def consume_session_grant(
    work: Path, token: str, protected: tuple[Path, ...],
) -> tuple[bytes | None, tuple[str, ...], str, GpuGrant | None]:
    """Claim a private OpenShell grant once. Never open a CLI-supplied host path."""
    from khai.core.interfaces.sandbox import MAX_SNAPSHOT_BYTES

    data, work_id = _claim(work, token, limit=_MAX_BYTES + MAX_SNAPSHOT_BYTES, private=True)
    try:
        header, separator, payload = data.partition(b"\n")
        if len(header) >= _MAX_BYTES or len(payload) > MAX_SNAPSHOT_BYTES:
            raise ValueError
        meta = json.loads(header)
        if not isinstance(meta, dict) or not re.fullmatch("[0-9a-f]{32}", meta["nonce"]):
            raise ValueError
        if not separator:
            # A GPU-only grant must contain exactly the canonical empty input list.
            gpu = GpuGrant(*meta["gpu"])
            if _record(meta["nonce"], (), gpu) != data:
                raise ValueError
            return None, (), work_id, gpu
        fields = {"schema", "nonce", "roots", "work_id"}
        gpu = None
        if meta["schema"] == "khai.input-snapshot.v2":
            fields.add("gpu")
            gpu = GpuGrant(*meta["gpu"])
            gpu.validate()
        elif meta["schema"] != "khai.input-snapshot.v1":
            raise ValueError
        if (
            meta.keys() != fields or meta["work_id"] != work_id
            or not isinstance(meta["roots"], list) or not 1 <= len(meta["roots"]) <= 8
            or _encode(meta) != header
        ):
            raise ValueError
        refs = tuple(DirectoryRef(*row) for row in meta["roots"])
        if any(
            type(ref.device) is not int or type(ref.inode) is not int
            or any(part.startswith(".") for part in Path(ref.path).parts)
            for ref in refs
        ) or len({(r.device, r.inode) for r in refs}) != len(refs):
            raise ValueError
        _validate_paths(work, tuple(Path(ref.path) for ref in refs), protected)
        _check_snapshot(payload, len(refs))
        return payload, tuple(project_identity(*ref) for ref in refs), work_id, gpu
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        raise ValidationError("invalid_host_inputs", "Expected a valid local snapshot or GPU grant") from None
