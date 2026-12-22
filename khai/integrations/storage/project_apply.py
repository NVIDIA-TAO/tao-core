# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local, user-approved file installation with a durable per-export receipt.

The caller holds the checkout and journal locks. Relative operations never follow
symlinks. Exchange keeps the original inode beside its replacement until commit.
"""

import ctypes
import hashlib
import json
import os
import secrets
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from khai.core.contracts.project_patch import FileChange
from khai.core.validation import digest
from khai.integrations.storage.local_datasets import directory

_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_MAX_FILE = 1024 * 1024
_MAX_RECORD = 1024 * 1024


def _owned(info: os.stat_result, device: int) -> None:
    if info.st_uid != os.geteuid() or info.st_dev != device or info.st_mode & 0o7002:
        raise ValueError("Unsafe project ownership or permissions")


def _file(parent: int, name: str) -> dict | None:
    try:
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None
    _owned(info, os.fstat(parent).st_dev)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _MAX_FILE:
        raise ValueError("Expected a private regular file")
    with os.fdopen(os.open(name, _READ, dir_fd=parent), "rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError("File replaced")
        data = stream.read(_MAX_FILE + 1)
        after = os.fstat(stream.fileno())
    if len(data) != info.st_size or info.st_ctime_ns != after.st_ctime_ns:
        raise ValueError("File changed")
    return {
        "sha256": hashlib.sha256(data).hexdigest(), "inode": info.st_ino,
        "mode": stat.S_IMODE(info.st_mode), "mtime": info.st_mtime_ns,
    }


def _rename(parent: int, src: str, dst: str, *, exchange: bool) -> None:
    """RENAME_EXCHANGE for an edit, RENAME_NOREPLACE for a create or removal."""
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None or rename(parent, os.fsencode(src), parent, os.fsencode(dst), 2 if exchange else 1):
        raise OSError("Could not atomically install file")
    os.fsync(parent)


def _switch(parent: int, name: str, temp: str, before: dict | None, after: dict | None) -> None:
    """Compare both names before and after moving them, including when undoing a write."""
    if _file(parent, name) != before or _file(parent, temp) != after:
        raise ValueError("Change before install")
    if after is None:
        _rename(parent, name, temp, exchange=False)
    else:
        _rename(parent, temp, name, exchange=before is not None)
    if _file(parent, temp) != before:
        # An editor won the race between stat and rename. Put its displaced file
        # back only if the other name is still exactly what we just installed.
        if before is not None and _file(parent, name) == after:
            _rename(parent, temp, name, exchange=after is not None)
        raise ValueError("Displaced file changed")
    if _file(parent, name) != after:
        raise ValueError("Installed file changed")


def _stage(parent: int, name: str, data: bytes, mode: int) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(name, flags, 0o600, dir_fd=parent)
    info = os.fstat(fd)
    try:
        with os.fdopen(fd, "wb") as stream:
            if stream.write(data) != len(data):
                raise OSError("Short write")
            stream.flush()
            os.fchmod(stream.fileno(), mode)
            os.fsync(stream.fileno())
    except OSError:
        if os.path.samestat(info, os.stat(name, dir_fd=parent, follow_symlinks=False)):
            os.unlink(name, dir_fd=parent)
        raise


class ProjectJournal:
    """A private JSON receipt, atomically replaced and fsynced before each effect."""

    def __init__(self, work: int, session: str, record: str):
        self.work = work
        self.name = ".project-review-" + digest([session, record]) + ".json"

    def load(self) -> dict | None:
        try:
            fd = os.open(self.name, _READ, dir_fd=self.work)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1
                    or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > _MAX_RECORD):
                raise ValueError("Unsafe receipt")
            record = json.loads(stream.read(_MAX_RECORD + 1))
        if (not isinstance(record, dict) or record.get("version") != 1
                or record.pop("checksum", None) != digest(record)):
            raise ValueError("Unrecognized receipt")
        return record

    def save(self, record: dict) -> None:
        data = json.dumps({**record, "checksum": digest(record)}, separators=(",", ":")).encode()
        if len(data) > _MAX_RECORD:
            raise ValueError("Receipt too large")
        temp = ".review-" + secrets.token_hex(16)
        _stage(self.work, temp, data, 0o600)
        os.replace(temp, self.name, src_dir_fd=self.work, dst_dir_fd=self.work)
        os.fsync(self.work)


class ProjectWriter:
    """Install checked images only. Interrupted attempts can be inspected or undone, never resumed."""

    def __init__(self, root: int, journal: ProjectJournal, *, path: Path | None = None):
        self.root = root
        self.path = path
        self.journal = journal
        self.device = os.fstat(root).st_dev
        _owned(os.fstat(root), self.device)

    @contextmanager
    def _parent(self, path: str, *, create: dict | None = None) -> Iterator[int]:
        parts = path.split("/")
        if any(not part or part.startswith(".") for part in parts):
            raise ValueError("Unsafe relative target")
        root = os.fstat(self.root)
        _owned(root, self.device)
        if self.path is not None:
            with directory(self.path) as current:
                if not os.path.samestat(root, os.fstat(current)):
                    raise ValueError("Project replaced")
        fd = os.dup(self.root)
        try:
            for index, part in enumerate(parts[:-1]):
                try:
                    child = os.open(part, _DIRECTORY, dir_fd=fd)
                except FileNotFoundError:
                    if create is None:
                        raise
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                    os.fsync(fd)
                    child = os.open(part, _DIRECTORY, dir_fd=fd)
                    create["dirs"]["/".join(parts[:index + 1])] = os.fstat(child).st_ino
                os.close(fd)
                fd = child
                _owned(os.fstat(fd), self.device)
            yield fd
        finally:
            os.close(fd)

    def inspect(self, changes: tuple[FileChange, ...]) -> list[dict]:
        """Bind every existing target's identity, mode and exact contents before review."""
        items = []
        for change in changes:
            try:
                with self._parent(change.path) as parent:
                    inode = os.fstat(parent).st_ino
                    old = _file(parent, Path(change.path).name)
            except FileNotFoundError:
                inode = old = None
            if change.before is None:
                if old is not None:
                    raise ValueError("Create target exists")
            elif (not old or old["sha256"] != hashlib.sha256(change.before).hexdigest()
                  or bool(old["mode"] & stat.S_IXUSR) != change.before_executable):
                raise ValueError("Target changed")
            mode = old["mode"] if old else 0o600
            if change.before_executable != change.after_executable:
                mode = mode | stat.S_IXUSR if change.after_executable else mode & ~0o111
            items.append({
                "path": change.path, "parent": inode, "old": old, "mode": mode,
                "sha256": hashlib.sha256(change.after).hexdigest() if change.after is not None else None,
            })
        return items

    @staticmethod
    def _check_parent(record: dict, item: dict, parent: int) -> None:
        expected = item["parent"] or record["dirs"].get(str(Path(item["path"]).parent))
        if os.fstat(parent).st_ino != expected:
            raise ValueError("Target directory replaced")

    def _install(self, record: dict, item: dict, change: FileChange) -> None:
        name = Path(item["path"]).name
        temporary = item["temporary"]
        with self._parent(item["path"], create=record) as parent:
            self._check_parent(record, item, parent)
            if _file(parent, name) != item["old"] or _file(parent, temporary) is not None:
                raise ValueError("Target changed")
            new = None
            if change.after is not None:
                _stage(parent, temporary, change.after, item["mode"])
                new = _file(parent, temporary)
                if not new or new["sha256"] != item["sha256"] or new["mode"] != item["mode"]:
                    raise ValueError("Staged file changed")
            record["staged"][item["path"]] = new
            self.journal.save(record)
            try:
                with self._parent(item["path"]) as current:
                    self._check_parent(record, item, current)
                _switch(parent, name, temporary, item["old"], new)
                with self._parent(item["path"]) as current:
                    self._check_parent(record, item, current)
            except (OSError, ValueError):
                # A directory can move after opening. The held descriptor is still
                # the only safe way to undo our own operation in that directory.
                self._recover_file(parent, item, record["staged"], False)
                raise

    def _position(self, parent: int, item: dict, staged: dict) -> tuple[str, bool]:
        name, temp = Path(item["path"]).name, item["temporary"]
        actual, backup = _file(parent, name), _file(parent, temp)
        old = item["old"]
        if item["path"] in staged:
            new = staged[item["path"]]
            if actual == new and (backup == old or backup is None):
                return "applied", backup is not None
            if actual == old and (backup == new or backup is None):
                return "pending", backup is not None
        elif actual == old and backup is None:
            return "pending", False
        return "conflicts", backup is not None

    def receipt(self, record: dict) -> dict:
        result = {key: record[key] for key in ("state", "session_id", "record_id", "patch_sha256")}
        result.update(paths=[], applied=[], pending=[], conflicts=[], backups=[])
        if record.get("receipt"):
            return record["receipt"]
        for item in record["items"]:
            path = item["path"]
            result["paths"].append(path)
            try:
                with self._parent(path) as parent:
                    self._check_parent(record, item, parent)
                    try:
                        os.stat(item["temporary"], dir_fd=parent, follow_symlinks=False)
                    except FileNotFoundError:
                        pass
                    else:
                        result["backups"].append(str(Path(path).with_name(item["temporary"])))
                    position, _ = self._position(parent, item, record["staged"])
            except FileNotFoundError:
                position = "pending" if item["parent"] is None else "conflicts"
            except (OSError, ValueError):
                position = "conflicts"
            result[position].append(path)
        return result

    def finish(self, record: dict, state: str) -> dict:
        record["state"] = state
        result = self.receipt(record)
        record["receipt"] = result
        self.journal.save(record)
        return result

    def apply(self, record: dict, changes: tuple[FileChange, ...]) -> dict:
        record["state"] = "interrupted"
        self.journal.save(record)
        try:
            for item, change in zip(record["items"], changes, strict=True):
                self._install(record, item, change)
            if len(self.receipt(record)["applied"]) != len(changes):
                raise ValueError("Changed during application")
        except (OSError, ValueError):
            return self.recover(record)
        # The durable commit point separates rollback from backup cleanup.
        record["state"] = "cleanup_pending"
        self.journal.save(record)
        return self.recover(record)

    def recover(self, record: dict) -> dict:
        committed = record["state"] == "cleanup_pending"
        for item in reversed(record["items"]):
            path = item["path"]
            if path not in record["staged"]:
                continue
            try:
                with self._parent(path) as parent:
                    self._check_parent(record, item, parent)
                    self._recover_file(parent, item, record["staged"], committed)
            except (ValueError, OSError):
                # Keep any unmatched backup intact and report the path in the receipt.
                continue
        if not committed:
            for path, inode in reversed(record["dirs"].items()):
                try:
                    with self._parent(path) as parent:
                        name = Path(path).name
                        if os.stat(name, dir_fd=parent, follow_symlinks=False).st_ino == inode:
                            os.rmdir(name, dir_fd=parent)
                            os.fsync(parent)
                except OSError:
                    continue  # A subsequent user file makes a directory nonempty.
        result = self.receipt(record)
        matching = result["applied" if committed else "pending"]
        if not result["backups"] and len(matching) == len(record["items"]):
            return self.finish(record, "applied" if committed else "rolled_back")
        if not committed:
            record["state"] = "partial"
            self.journal.save(record)
        return self.receipt(record)

    def _recover_file(self, parent: int, item: dict, staged: dict, committed: bool) -> None:
        position, backup = self._position(parent, item, staged)
        path = item["path"]
        name, temp = Path(path).name, item["temporary"]
        old, new = item["old"], staged[path]
        if committed:
            if position == "applied" and backup and _file(parent, temp) == old:
                os.unlink(temp, dir_fd=parent)
                os.fsync(parent)
            return
        if position == "applied":
            if old and not backup:
                return
            _switch(parent, name, temp, new, old)
        if _file(parent, name) == old and new and _file(parent, temp) == new:
            os.unlink(temp, dir_fd=parent)
            os.fsync(parent)
