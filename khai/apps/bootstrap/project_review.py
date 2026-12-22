# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Approve an immutable export at the local terminal. Never expose a gateway write operation."""

import fcntl
import os
import secrets
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from khai.apps.bootstrap.host_inputs import _check_workspace, _pin
from khai.core.contracts.script_provenance import (
    PROJECT_POLICY_VERSION,
    patch_sha256,
    project_identity,
    valid_project_metadata,
    valid_record_id,
)
from khai.core.errors import ConflictError, KhaiError, ValidationError
from khai.harness.tools.project_review import plan_project
from khai.integrations.storage.local_datasets import directory
from khai.integrations.storage.project_apply import ProjectJournal, ProjectWriter

_RECOVERABLE = {"interrupted", "partial", "cleanup_pending"}


def _identity(path: Path, fd: int) -> str:
    info = os.fstat(fd)
    return project_identity(str(path), info.st_dev, info.st_ino)


def _recheck(work: Path, root: Path, scope: dict) -> None:
    with directory(root) as project, directory(work) as private:
        _check_workspace(private)
        if scope["project_id"] != _identity(root, project) or scope["work_id"] != _identity(work, private):
            raise ConflictError("project_replaced", "The project or CLI workspace was replaced.")


def _validate(export: dict, scope: dict) -> None:
    if not isinstance(export, dict) or any(export.get(key) != value for key, value in scope.items()):
        raise ConflictError("wrong_project", "Use the original granted directory and gateway workspace.")
    metadata = {key: value for key, value in export.items()
                if key not in ("patch", "patch_sha256", "record_id", "session_id")}
    if (not valid_project_metadata(metadata) or not export.get("patch")
            or not export.get("patch_sha256") or patch_sha256(export["patch"]) != export["patch_sha256"]):
        raise ValidationError("invalid_patch", "A complete, nonempty, bound project patch is required.")
    if export["policy_version"] != PROJECT_POLICY_VERSION:
        raise ConflictError("policy_changed", "The project policy changed. Create a new export.")
    if time.time() >= export["expires_at"]:
        raise ConflictError("review_expired", "This export has expired. Create a new export.")


def _plan(writer: ProjectWriter, export: dict):
    try:
        return plan_project(writer.root, export["patch"], export["base_sha256"], export["workspace_sha256"])
    except ValueError:
        raise ConflictError(
            "project_changed", "The original files or proposed changes do not match the saved export. "
            "Check the diff and create a new export from the current project.",
        ) from None


def _review(
    work: Path, root: Path, writer: ProjectWriter, scope: dict, fetch: Callable[[], dict],
    decide: Callable[[dict], bool], status: bool, recover: bool,
) -> dict:
    record = writer.journal.load()
    if record:
        if any(record.get(k) != v for k, v in scope.items()):
            raise ConflictError("wrong_project", "The saved receipt belongs to a different directory.")
        if status or record["state"] != "review" or recover:
            receipt = writer.receipt(record)
            if recover and not status and record["state"] in _RECOVERABLE:
                if decide({**receipt, "recovery": True}) is True:
                    _recheck(work, root, scope)
                    return writer.recover(record)
            return receipt
    elif status or recover:
        raise ValidationError("review_missing", "No local review receipt for these full session and export IDs.")

    export = dict(fetch())
    _validate(export, scope)
    proposal = {k: v for k, v in export.items() if k != "patch"}
    changes = _plan(writer, export)
    items = writer.inspect(changes)
    if record is None:
        record = {
            "version": 1, **proposal, "state": "review", "staged": {}, "dirs": {},
            "items": [{**item, "temporary": ".khai-" + secrets.token_hex(16)} for item in items],
        }
        writer.journal.save(record)
    elif (any(record.get(k) != v for k, v in proposal.items())
          or [{k: v for k, v in row.items() if k != "temporary"} for row in record["items"]] != items):
        raise ConflictError("proposal_changed", "This proposal changed. Create a fresh export.")

    if decide({**export, "paths": [item["path"] for item in items]}) is not True:
        return writer.finish(record, "denied")

    # An approval is never a standing grant. Re-fetch the exact export and recheck
    # the entire base after the user finishes reading, before staging any checkout files.
    record["state"] = "not_applied"
    writer.journal.save(record)
    current = fetch()
    _validate(current, scope)
    _recheck(work, root, scope)
    if current != export:
        raise ConflictError("proposal_changed", "The reviewed export changed. Nothing was applied.")
    checked = _plan(writer, export)
    if changes != checked or writer.inspect(checked) != items:
        raise ConflictError("project_changed", "A target changed during review. Nothing was applied.")
    _validate(export, scope)
    return writer.apply(record, changes)


def review_project(
    work: Path, root: Path, session_id: str, record_id: str, fetch: Callable[[], dict],
    decide: Callable[[dict], bool], *, status: bool = False, recover: bool = False,
) -> dict:
    """Pin both roots, serialize decisions and make the prior receipt authoritative on retry."""
    if not valid_record_id(record_id) or not session_id or status and recover:
        raise ValidationError("invalid_review", "Expected a session and full workspace_diff record ID.")
    try:
        with ExitStack() as stack:
            private = stack.enter_context(directory(work))
            _check_workspace(private)
            (grant,) = _pin(stack, work, (root,), ())
            project = stack.enter_context(directory(root))
            if any(part.startswith(".") for part in root.parts) or (grant.device, grant.inode) != (
                os.fstat(project).st_dev, os.fstat(project).st_ino,
            ):
                raise ValueError("Unsafe project")
            for fd in (private, project):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            scope = {
                "work_id": _identity(work, private), "project_id": _identity(root, project),
                "record_id": record_id, "session_id": session_id,
            }
            writer = ProjectWriter(project, ProjectJournal(private, session_id, record_id), path=root)
            return _review(work, root, writer, scope, fetch, decide, status, recover)
    except KhaiError:
        raise
    except BlockingIOError:
        raise ConflictError("project_busy", "Another local review is active. Check its receipt later.") from None
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        raise ValidationError(
            "unsafe_project", "Could not confirm the checkout, patch or receipt. Check --status before retrying.",
        ) from None
