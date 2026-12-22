# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private script mounts and create-only local artifact batches for GPU sessions.

The gateway serializes each owner's commands, publication and cleanup. Only its scratch
directory and the current read-only command are ever mounted in the worker container.
"""

import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, BinaryIO

from khai.core.errors import NotFoundError, ProviderError, ValidationError
from khai.integrations.sandbox.openshell import MAX_SCRIPT_BYTES
from khai.integrations.sandbox.workspaces import discard_workspace
from khai.integrations.storage.local_datasets import DirectoryRef, _child, _discard, _install, directory

MAX_BATCH_FILES = 16
MAX_FILES = 128
MAX_BYTES = 1024**3
_SCHEMA = "khai.script-artifacts.v1"
_HEX = re.compile("[a-f0-9]{64}")
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW


def _owner_key(owner: str) -> str:
    if not isinstance(owner, str) or not owner:
        raise ValidationError("invalid_owner", "Expected a script owner")
    return hashlib.sha256(owner.encode()).hexdigest()


def _name(value: str) -> Path:
    if isinstance(value, str) and value.isprintable() and "\\" not in value and len(value.encode()) <= 256:
        path = Path(value)
        if (not path.is_absolute() and str(path) == value and 1 <= len(path.parts) <= 16
                and all(not part.startswith(".") for part in path.parts)):
            return path
    raise ValidationError("invalid_storage_path", "Select ordinary, non-hidden relative files in scratch")


@contextmanager
def _storage_errors() -> Iterator[None]:
    try:
        yield
    except (OSError, RecursionError, UnicodeError, json.JSONDecodeError):
        raise ProviderError("storage_unavailable", "Cannot access private script storage safely") from None


@contextmanager
def _private(parent: int, name: str, *, create: bool = False) -> Iterator[int]:
    if create:
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
    with _child(parent, name) as fd:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValidationError("invalid_storage_path", "Script storage must be private to the gateway")
        yield fd


@contextmanager
def _regular(parent: int, name: str) -> Iterator[BinaryIO]:
    # Inspect the pinned inode before opening for data, even for FIFOs and device nodes.
    fd = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=parent)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
            raise ValidationError("invalid_storage_path", "Expected a private regular file")
        with open(f"/proc/self/fd/{fd}", "rb") as reader:
            yield reader
        if os.fstat(fd).st_ctime_ns != info.st_ctime_ns:
            raise ProviderError("storage_changed", "The file changed during publication or verification")
    finally:
        os.close(fd)


def _copy(reader: BinaryIO, limit: int, writer: BinaryIO | None = None) -> tuple[str, int]:
    expected = os.fstat(reader.fileno()).st_size
    if expected > limit:
        raise ValidationError("storage_limit_exceeded", "Session artifact size limit exceeded")
    digest = hashlib.sha256()
    size = 0
    while chunk := reader.read(min(1024**2, expected + 1 - size)):
        size += len(chunk)
        if size > expected:
            break
        digest.update(chunk)
        if writer is not None:
            writer.write(chunk)
    if size != expected:
        raise ProviderError("storage_changed", "Unexpected file size")
    return digest.hexdigest(), size


@contextmanager
def _write(batch: int, name: str) -> Iterator[BinaryIO]:
    with os.fdopen(os.open(name, _CREATE, 0o400, dir_fd=batch), "wb") as file:
        yield file
        file.flush()
        os.fsync(file.fileno())


def _stage(scratch: int, batch: int, files: list[Path], remaining: int) -> list[dict[str, Any]]:
    items = []
    for path in files:
        artifact_id = secrets.token_hex(32)
        with ExitStack() as stack:
            folder = scratch
            for component in path.parts[:-1]:
                folder = stack.enter_context(_child(folder, component))
            with _regular(folder, path.name) as reader, _write(batch, artifact_id) as output:
                checksum, size = _copy(reader, remaining, output)
        items.append({"id": artifact_id, "name": str(path), "sha256": checksum, "size_bytes": size})
        remaining -= size
    return items


def _valid_record(item: Any) -> bool:
    return (
        isinstance(item, dict) and set(item) == {"id", "name", "size_bytes", "sha256"}
        and all(isinstance(item[k], str) and _HEX.fullmatch(item[k]) for k in ("id", "sha256"))
        and type(item["size_bytes"]) is int and 0 <= item["size_bytes"] <= MAX_BYTES
    )


def _catalog(parent: int) -> Iterator[tuple[str, dict[str, Any]]]:
    """Enumerate committed manifests. Verify file bytes when a caller requests a path."""
    seen = set()
    with os.scandir(parent) as batches:
        for entry in batches:
            if entry.name.startswith(".pending-"):
                continue
            with _private(parent, entry.name) as batch, _regular(batch, "manifest.json") as file:
                raw = file.read(64 * 1024 + 1)
            if len(raw) > 64 * 1024 or hashlib.sha256(raw).hexdigest() != entry.name:
                raise ProviderError("artifact_corrupt", "Invalid script artifact catalog checksum")
            data = json.loads(raw)
            if (not isinstance(data, dict) or data.get("schema") != _SCHEMA
                    or not isinstance(data.get("files"), list)
                    or not 1 <= len(data["files"]) <= MAX_BATCH_FILES):
                raise ProviderError("artifact_corrupt", "Unsupported script artifact catalog")
            for item in data["files"]:
                if len(seen) >= MAX_FILES or not _valid_record(item) or item["id"] in seen:
                    raise ProviderError("artifact_corrupt", "Invalid script artifact record")
                _name(item["name"])
                seen.add(item["id"])
                yield entry.name, item


class ScriptStorage:
    """Keep transient scripts separate from a session's private scratch and permanent results."""

    def __init__(self, root: Path) -> None:
        if not isinstance(root, Path) or root.anchor != "/" or len(root.parts) < 3 or ".." in root.parts:
            raise ValidationError("invalid_storage_path", "Choose a dedicated absolute script directory")
        self.root = root
        with _storage_errors(), directory(root.parent) as parent:
            with _private(parent, root.name, create=True) as fd:
                self._identity = DirectoryRef.of(root, fd)

    @contextmanager
    def _area(self, name: str) -> Iterator[int]:
        with (
            _storage_errors(),
            directory(self.root.parent) as parent,
            _private(parent, self.root.name) as root,
        ):
            if DirectoryRef.of(self.root, root) != self._identity:
                raise ValidationError("invalid_storage_path", "The private storage directory changed")
            with _private(root, name, create=True) as fd:
                yield fd

    def workspace(self, owner: str) -> Path:
        """Create or reuse the private directory mounted read-write for this owner."""
        key = _owner_key(owner)
        with self._area("scratch") as parent, _private(parent, key, create=True):
            return self.root / "scratch" / key

    def release(self, owner: str) -> None:
        """Remove the scratch tree after confirmed worker cleanup. Keep published artifacts."""
        key = _owner_key(owner)
        with self._area("scratch") as parent:
            try:
                os.stat(key, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                return
            discard_workspace(parent, key)

    def command(self, owner: str, script: str) -> Path:
        """Stage only this launch's source outside scratch, for a separate read-only mount."""
        name = f"{_owner_key(owner)}-{secrets.token_hex(16)}"
        # The fixed GPU capability probe uses an empty source file.
        if not isinstance(script, str) or len(script.encode()) > MAX_SCRIPT_BYTES:
            raise ValidationError("invalid_script", "Expected a script within the size limit")
        with self._area("commands") as parent:
            os.mkdir(name, mode=0o700, dir_fd=parent)
            complete = False
            try:
                with _private(parent, name) as folder:
                    with os.fdopen(os.open("script", _CREATE, 0o400, dir_fd=folder), "wb") as file:
                        file.write(script.encode())
                    os.fchmod(folder, 0o500)
                    complete = True
            finally:
                if not complete:
                    _discard(parent, name)
        return self.root / "commands" / name

    def clear_command(self, path: Path) -> None:
        """Remove the launch source once the worker can no longer access it."""
        if (not isinstance(path, Path) or path.parent != self.root / "commands"
                or not re.fullmatch("[0-9a-f]{64}-[0-9a-f]{32}", path.name)):
            raise ValidationError("invalid_storage_path", "Expected a private command directory")
        with self._area("commands") as parent, _private(parent, path.name) as folder:
            os.fchmod(folder, 0o700)
            os.unlink("script", dir_fd=folder)
            os.rmdir(path.name, dir_fd=parent)

    def publish(self, owner: str, relative_paths: tuple[str, ...]) -> list[dict[str, Any]]:
        """Atomically publish a bounded set of explicitly named files after a completed command."""
        if not isinstance(relative_paths, tuple) or not 1 <= len(relative_paths) <= MAX_BATCH_FILES:
            raise ValidationError("invalid_storage_path", f"Select 1 to {MAX_BATCH_FILES} files to publish")
        files = [_name(name) for name in relative_paths]
        if len(set(files)) != len(files):
            raise ValidationError("invalid_storage_path", "Select each file only once")
        key = _owner_key(owner)
        with self._area("artifacts") as parent, _private(parent, key, create=True) as archive:
            fcntl.flock(archive, fcntl.LOCK_EX | fcntl.LOCK_NB)
            existing = [item for _, item in _catalog(archive)]
            if len(existing) + len(files) > MAX_FILES:
                raise ValidationError("storage_limit_exceeded", "Session artifact count limit exceeded")
            remaining = MAX_BYTES - sum(item["size_bytes"] for item in existing)
            temporary = f".pending-{secrets.token_hex(16)}"
            os.mkdir(temporary, mode=0o700, dir_fd=archive)
            installed = False
            try:
                with _private(archive, temporary) as batch:
                    with self._area("scratch") as scratch, _private(scratch, key) as folder:
                        items = _stage(folder, batch, files, remaining)
                    manifest = json.dumps({"schema": _SCHEMA, "files": items}).encode()
                    with _write(batch, "manifest.json") as file:
                        file.write(manifest)
                    os.fsync(batch)
                _install(archive, temporary, hashlib.sha256(manifest).hexdigest())
                installed = True
                os.fsync(archive)
            finally:
                if not installed:
                    _discard(archive, temporary)
            return items

    def _verified_path(self, archive: int, key: str, batch_name: str, item: dict[str, Any]) -> Path:
        with _private(archive, batch_name) as batch, _regular(batch, item["id"]) as file:
            if _copy(file, MAX_BYTES) != (item["sha256"], item["size_bytes"]):
                raise ProviderError("artifact_corrupt", "The stored file failed verification")
        return self.root / "artifacts" / key / batch_name / item["id"]

    def list_artifacts(self, owner: str, *, with_paths: bool = False) -> list[dict[str, Any]]:
        """Read the catalog once. Only the trusted local CLI requests verified host paths."""
        key = _owner_key(owner)
        with self._area("artifacts") as parent, _private(parent, key, create=True) as archive:
            records = []
            for batch, item in _catalog(archive):
                if with_paths:
                    item["path"] = str(self._verified_path(archive, key, batch, item))
                records.append(item)
            return records

    def artifact_path(self, owner: str, artifact_id: str) -> Path:
        """Locate an owner's published result for the local CLI after verifying its digest."""
        if not isinstance(artifact_id, str) or not _HEX.fullmatch(artifact_id):
            raise ValidationError("invalid_artifact_id", "Expected an artifact ID")
        key = _owner_key(owner)
        with self._area("artifacts") as parent, _private(parent, key, create=True) as archive:
            for batch_name, item in _catalog(archive):
                if item["id"] == artifact_id:
                    return self._verified_path(archive, key, batch_name, item)
        raise NotFoundError("artifact_not_found", "No such artifact in this session")
