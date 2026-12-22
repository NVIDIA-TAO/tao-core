# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind a user-selected copy to one existing session. The gateway never opens a prompt path."""

import hashlib
import json
import os
import re
import secrets
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.contracts.script_provenance import project_identity
from khai.core.contracts.targets import MAX_FILE_BYTES, valid_path
from khai.core.errors import ValidationError
from khai.core.interfaces.sandbox import MAX_SNAPSHOT_BYTES
from khai.harness.tools._file_inspect import walk_text
from khai.harness.tools._workspace import _snapshot, check_path
from khai.integrations.storage.local_datasets import DirectoryRef, directory

from khai.apps.bootstrap.attachment_files import read_text_file, stage_artifact
from khai.apps.bootstrap.host_inputs import (
    _MAX_BYTES,
    _check_snapshot,
    _check_workspace,
    _claim,
    _encode,
    _encode_project,
    _publish,
    _validate_paths,
)

_SCHEMA = "khai.session-attachment.v1"


def snapshot_id(project: str, sha256: str) -> str:
    """Identify an immutable input across CLI turns without exposing the source path."""
    return hashlib.sha256(_encode([project, sha256])).hexdigest()


@dataclass(frozen=True)
class Attachment:
    """A verified CPU tree or a private staged artifact with its expected content identity."""

    work_id: str
    project: str
    receipt: dict[str, Any]
    payload: bytes = field(repr=False, default=b"")
    staged: Path | None = field(repr=False, default=None)


def _eligible(work: Path, path: Path, protected: tuple[Path, ...]) -> None:
    _validate_paths(work, (path,), protected)
    for part in path.parts[1:]:
        check_path(part)


def _source(path: Path) -> os.stat_result:
    with directory(path.parent) as parent:
        return os.stat(path.name, dir_fd=parent, follow_symlinks=False)


def _snapshot_one(path: Path, info: os.stat_result, ref: DirectoryRef) -> tuple[bytes, dict]:
    if stat.S_ISDIR(info.st_mode):
        with directory(path) as root:
            if not os.path.samestat(info, os.fstat(root)):
                raise ValueError
            files, _, excluded, _ = _snapshot(root, walk_text)
    else:
        files, excluded = {path.name: read_text_file(path)}, {}
    project, _ = _encode_project(files, MAX_SNAPSHOT_BYTES)
    encoded = _encode(project)
    payload = b"[" + encoded + b"]"
    if len(payload) > MAX_SNAPSHOT_BYTES:
        raise ValueError
    _check_snapshot(payload, 1)
    ident = snapshot_id(project_identity(*ref), hashlib.sha256(encoded).hexdigest())
    return payload, {"files": len(files), "excluded": excluded, "snapshot_id": ident}


@contextmanager
def request_attachment(
    work: Path, session_id: str, path: Path, mode: str,
) -> Iterator[tuple[str, dict]]:
    """After explicit terminal consent, keep one reviewed copy live for exactly one claim."""
    with ExitStack() as stack:
        try:
            parent = stack.enter_context(directory(work))
            _check_workspace(parent, private=True)
            _eligible(work, path, ())
            info = _source(path)
            ref = DirectoryRef(str(path), info.st_dev, info.st_ino)
            header = {
                "schema": _SCHEMA, "nonce": secrets.token_hex(16), "session": session_id, "mode": mode,
                "work_id": project_identity(*DirectoryRef.of(work, parent)), "source": ref,
            }
            if mode == "snapshot":
                payload, review = _snapshot_one(path, info, ref)
            elif mode == "artifact":
                name, metadata = stack.enter_context(stage_artifact(work, path))
                header.update(staged=name, artifact=metadata)
                payload = b""
                review = {**metadata, "artifact_id": metadata["sha256"]}
            else:
                raise ValueError
            current = _source(path)
            if not os.path.samestat(info, current) or info.st_ctime_ns != current.st_ctime_ns:
                raise ValueError
            data = _encode(header)
            if len(data) >= _MAX_BYTES:
                raise ValueError
            token = _publish(stack, parent, data + b"\n" + payload)
        except ValidationError:
            raise
        except (OSError, ValueError):
            raise ValidationError(
                "invalid_host_inputs", "Cannot attach that path. Choose a stable, non-sensitive local file "
                "or directory outside the private workspace. CPU snapshots must contain eligible UTF-8 text "
                "and fit the session limits.",
            ) from None
        yield token, review


def _artifact_receipt(meta: dict) -> dict:
    if (
        not isinstance(meta, dict) or meta.keys() != {"name", "files", "size", "archive", "sha256"}
        or not valid_path(meta["name"]) or "/" in meta["name"]
        or type(meta["size"]) is not int or not 0 <= meta["size"] <= MAX_FILE_BYTES
        or type(meta["archive"]) is not bool or type(meta["files"]) is not int or meta["files"] < 1
        or not re.fullmatch("[a-f0-9]{64}", meta["sha256"])
    ):
        raise ValueError
    return {**meta, "artifact_id": meta["sha256"]}


def consume_attachment(
    work: Path, token: str, session_id: str, protected: tuple[Path, ...],
) -> Attachment:
    """Recheck scope, protected paths and copy policy before a session can use this input."""
    data, work_id = _claim(work, token, limit=_MAX_BYTES + MAX_SNAPSHOT_BYTES, private=True)
    try:
        raw, separator, payload = data.partition(b"\n")
        header = json.loads(raw)
        fields = {"schema", "nonce", "session", "mode", "work_id", "source"}
        if (
            not separator or len(raw) >= _MAX_BYTES or not isinstance(header, dict)
            or header["schema"] != _SCHEMA or header["session"] != session_id
            or header["work_id"] != work_id or _encode(header) != raw
            or not re.fullmatch("[0-9a-f]{32}", header["nonce"])
        ):
            raise ValueError
        ref = DirectoryRef(*header["source"])
        if type(ref.device) is not int or type(ref.inode) is not int:
            raise ValueError
        _eligible(work, Path(ref.path), protected)
        project = project_identity(*ref)
        if header["mode"] == "snapshot" and header.keys() == fields and len(payload) <= MAX_SNAPSHOT_BYTES:
            [tree] = _check_snapshot(payload, 1)
            ident = snapshot_id(project, hashlib.sha256(_encode(tree)).hexdigest())
            return Attachment(work_id, project, {"files": len(tree), "snapshot_id": ident}, payload)
        if (
            header["mode"] != "artifact" or payload or header.keys() != fields | {"staged", "artifact"}
            or not re.fullmatch(r"\.khai-stage-[a-f0-9]{32}", header["staged"])
        ):
            raise ValueError
        return Attachment(work_id, project, _artifact_receipt(header["artifact"]), staged=work / header["staged"])
    except (KeyError, OSError, ValueError, TypeError, RuntimeError, RecursionError):
        raise ValidationError("invalid_host_inputs", "Invalid or mismatched session attachment") from None
