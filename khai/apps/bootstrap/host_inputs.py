# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-use local authorization for read-only script inputs, independent of CV."""

import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
import tempfile
import time
from collections.abc import Iterator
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


def _pin(
    stack: ExitStack, work: Path, paths: tuple[Path, ...], protected: tuple[Path, ...],
) -> tuple[DirectoryRef, ...]:
    if not 1 <= len(paths) <= 8:
        raise ValueError
    home = Path.home()
    blocked = [*_SYSTEM, Path(tempfile.gettempdir()) / "khai-exec", work, *protected]
    blocked.extend(path.resolve() for path in protected)
    refs = []
    for path in paths:
        if (
            not isinstance(path, Path) or path.anchor != "/" or ".." in path.parts
            or len(path.parts) < 3 or len(str(path).encode()) >= 4096 or not str(path).isprintable()
            or path.parent in (Path("/home"), Path("/localhome")) or home.is_relative_to(path)
            or not _PRIVATE.isdisjoint(path.parts)
            or any(path.is_relative_to(root) or root.is_relative_to(path) for root in blocked)
        ):
            raise ValueError
        # Hold the approved directories open so a replacement cannot reuse their inodes.
        fd = stack.enter_context(directory(path))
        ref = DirectoryRef.of(path, fd)
        if any((other.device, other.inode) == (ref.device, ref.inode) for other in refs):
            raise ValueError
        refs.append(ref)
        blocked.append(path)
    return tuple(refs)


def _check_workspace(fd: int) -> None:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise ValueError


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
            token = _digest(data)
            name = _name(token)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            fd = os.open(name, flags, 0o600, dir_fd=parent)
            stack.callback(os.close, fd)
            stack.callback(_cleanup, parent, name, fd)
            if os.write(fd, data) != len(data):
                raise OSError
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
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


def consume_grant(
    work: Path, token: str, protected: tuple[Path, ...],
) -> tuple[tuple[DirectoryRef, ...], GpuGrant | None, str]:
    """Consume the live approval once and bind its inputs to the pinned workspace."""
    try:
        if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
            raise ValueError
        name = _name(token)
        with directory(work) as parent:
            _check_workspace(parent)
            work_id = project_identity(*DirectoryRef.of(work, parent))
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as file:
                info = os.fstat(file.fileno())
                if (
                    not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > _MAX_BYTES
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
                data = file.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES or not secrets.compare_digest(_digest(data), token):
            raise ValueError
        raw = json.loads(data)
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
