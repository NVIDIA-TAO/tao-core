# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn trusted CV site grants into per-session script inputs, without mounting shared roots."""

import asyncio
import json
import os
import stat
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.errors import KhaiError, ValidationError
from khai.core.validation import schema_issues
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.cv.report.layout import PLAN_FILE
from khai.harness.cv.plan.gateway import plan_paths
from khai.harness.cv.site import CvConfig
from khai.harness.tools.registry import execution_owner
from khai.integrations.sandbox.session_confine import SYSTEM_READ
from khai.integrations.sandbox.local_session import LocalSandbox
from khai.integrations.storage.local_datasets import DirectoryRef, directory, publish_dataset

INPUTS_FILE = "script-inputs.json"
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_RECORD_BYTES = 16 * 1024**2
_NAMES = {
    "type": "array", "uniqueItems": True, "maxItems": 128,
    "items": {"type": "string", "pattern": r"^[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}\Z"},
}
_INPUTS = {
    "type": "object", "additionalProperties": False, "required": ["schema", "sessions"],
    "properties": {
        "schema": {"const": "khai.cv.script-inputs.v1"},
        "sessions": {
            "type": "object", "propertyNames": {"pattern": r"\S"},
            "additionalProperties": {
                "type": "object", "additionalProperties": False,
                "properties": {kind: _NAMES for kind in ("datasets", "plans", "derived", "publish")},
            },
        },
    },
}


@dataclass(frozen=True)
class CvScriptGrants:
    """A startup snapshot. The sandbox rechecks the directory identities on each launch."""

    inputs: Mapping[str, tuple[DirectoryRef, ...]]
    destinations: Mapping[str, frozenset[str]]
    store: DirectoryRef
    closed: Callable[[], Sequence[str]] = tuple

    def __call__(self, owner: str) -> tuple[DirectoryRef, ...]:
        grants = self.inputs.get(owner, ())
        for closed in map(Path, self.closed()):
            for grant in grants:
                root = Path(grant.path)
                if root.is_relative_to(closed) or closed.is_relative_to(root):
                    raise ValidationError("closed_script_input", "A plan protects a granted input")
        return grants

    async def publish(self, sandbox: LocalSandbox, session: SessionKey, name: str) -> Path:
        """Trusted application action only. Publish a new dataset from private derived/<name>."""
        owner = execution_owner(session)
        if name not in self.destinations.get(owner, ()):
            raise ValidationError("dataset_not_granted", "No publication grant for this session and name")
        async with sandbox.workspace(owner) as folder:
            cancelled = threading.Event()
            task = asyncio.create_task(
                asyncio.to_thread(publish_dataset, folder / "derived", self.store, name, cancelled)
            )
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled.set()
                # Hold the lease until the copy has stopped, even if the caller went away.
                while not task.done():
                    with suppress(asyncio.CancelledError, KhaiError):
                        await asyncio.shield(task)
                raise


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Repeated key")
    return result


def _read(parent: int, name: str, limit: int = MAX_RECORD_BYTES) -> Any:
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent), "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValidationError("invalid_script_inputs", "Expected a regular file")
        data = file.read(limit + 1)
        if len(data) > limit:
            raise ValidationError("invalid_script_inputs", "Script grant or plan record exceeds its size limit")
        try:
            return json.loads(data, object_pairs_hook=_unique_keys)
        except (ValueError, RecursionError):
            raise ValidationError("invalid_script_inputs", "Expected valid JSON with unique keys") from None


def _roots(cv: KhaiCvToolSettings, work: Path, protected_paths: tuple[Path, ...]) -> dict[str, Path]:
    config = CvConfig.load(work)
    paths = plan_paths(config)
    if "datasets" not in paths:
        raise ValidationError("invalid_script_inputs", "A local CV data store is required for script inputs")
    roots = {"datasets": Path(paths["datasets"]), "plans": Path(paths["plans"]), "derived": work / "derived"}
    # plan_paths resolves the configured store. Reject site paths that select a different
    # directory by following links before the provider has a chance to pin it.
    with directory(config.site.parent) as parent:
        try:
            site = _read(parent, config.site.name)
        except FileNotFoundError:
            site = {}
        configured = site.get("stores", {}).get("data", {}).get("root", "data")
    if config.site.parent / configured != roots["datasets"]:
        raise ValidationError("invalid_script_inputs", "The dataset store cannot be a link or contain traversal")
    protected = [
        *map(Path, SYSTEM_READ), Path("/proc"), Path("/dev"), Path("/sys"),
        Path(tempfile.gettempdir()) / "khai-exec", *(path.resolve() for path in protected_paths),
        Path(paths["models"]), config.db, work / "logs",
    ]
    if config.data_gear_root:
        protected.append(config.data_gear_root)
    for kind, root in roots.items():
        others = [path for key, path in roots.items() if key != kind]
        if kind != "plans":
            others.append(config.db.parent)
        for path in protected + others:
            if root.is_relative_to(path) or path.is_relative_to(root):
                raise ValidationError("invalid_script_inputs", "CV script roots overlap protected paths")
    return roots


def _grant(path: Path, plan_owner: str | None) -> DirectoryRef:
    with directory(path) as fd:
        if plan_owner is not None:
            record = _read(fd, PLAN_FILE)
            if (
                not isinstance(record, dict) or record.get("plan_id") != path.name
                or record.get("owner") != plan_owner
            ):
                raise ValidationError("invalid_script_inputs", "Plan is not owned by the granted session")
        return DirectoryRef.of(path, fd)


def cv_script_grants(
    cv: KhaiCvToolSettings, scope: AccessScope, *, protected_paths: tuple[Path, ...] = (),
    closed: Callable[[], Sequence[str]] = tuple,
) -> CvScriptGrants | None:
    """Read optional operator configuration. Missing grants confer no access to the site."""
    work = cv.work_dir
    if work is None:
        return None
    try:
        try:
            with directory(work) as fd:
                raw = _read(fd, INPUTS_FILE, MAX_MANIFEST_BYTES)
        except FileNotFoundError:
            return None
        if schema_issues(_INPUTS, raw):
            raise ValidationError("invalid_script_inputs", "Invalid script-inputs.json or unsupported schema")
        roots = _roots(cv, work, protected_paths)
        inputs, destinations = {}, {}
        for session_id, grants in raw["sessions"].items():
            owner = execution_owner(SessionKey(scope=scope, session_id=session_id))
            inputs[owner] = tuple(
                _grant(root / name, session_id if kind == "plans" else None)
                for kind, root in roots.items() for name in grants.get(kind, ())
            )
            destinations[owner] = frozenset(grants.get("publish", ()))
        store = _grant(roots["datasets"], None)
    except (OSError, KeyError, TypeError):
        raise ValidationError("invalid_script_inputs", "Cannot open the script grants or a named input") from None
    return CvScriptGrants(MappingProxyType(inputs), MappingProxyType(destinations), store, closed)
