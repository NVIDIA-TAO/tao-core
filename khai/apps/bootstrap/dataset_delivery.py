# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind the approved split job to a new dataset directory controlled by the gateway."""

import asyncio
import json
import threading
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from khai.apps.bootstrap.cv_sandbox import _grant, _roots, cv_script_grants
from khai.core.contracts.scope import SessionKey
from khai.core.errors import KhaiError, ValidationError
from khai.core.validation import digest
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.tools.registry import execution_owner
from khai.harness.tools.skill_workflows import Delivery
from khai.integrations.storage.dataset_splits import publish_split, split_group_fields
from khai.integrations.storage.local_datasets import DirectoryRef
from khai.integrations.storage.target_store import TargetStore

_FIELD = {"type": "string", "pattern": r"^[A-Za-z_][A-Za-z0-9_]{0,63}\Z"}


class DatasetDelivery:
    """Bind only the built-in data-gear workflow. Never take an output path from a caller or job."""

    options_schema = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "ratios": {
                "type": "array", "minItems": 3, "maxItems": 3,
                "items": {"type": "integer", "minimum": 1, "maximum": 1_000_000},
            },
            "seed": {"type": "integer", "minimum": 0, "maximum": 2**64 - 1},
            "group_by": {
                "description": "Keep matching values together for each selected field, or parent directory.",
                "oneOf": [_FIELD, {
                    "type": "array", "minItems": 1, "maxItems": 8, "uniqueItems": True, "items": _FIELD,
                }],
            },
            "stratify_by": {**_FIELD, "description": "KHAI row field containing a list of label IDs."},
        },
    }

    def __init__(
        self, artifacts: TargetStore, cv: KhaiCvToolSettings | None, protected: tuple[Path, ...],
    ) -> None:
        self.artifacts = artifacts
        self.cv = cv
        self.protected = protected

    def _destination(self, session: SessionKey, request: str) -> tuple[DirectoryRef, str]:
        owner = execution_owner(session)
        name = f"split-{request}-{digest({'owner': owner})[:16]}"
        if self.cv is None:
            return self.artifacts.dataset_root(owner), name
        if self.cv.work_dir is None:
            raise ValidationError("dataset_store_required", "Dataset splitting requires a local CV data store")
        # Respect an existing operator allowlist. With no manifest, only the built-in
        # reviewed split may create a fresh, session-specific name in the configured store.
        grants = cv_script_grants(self.cv, session.scope, protected_paths=self.protected)
        if grants is not None:
            if request not in grants.destinations.get(owner, ()):
                raise ValidationError("dataset_not_granted", "Use a request_id granted for dataset publication")
            return grants.store, request
        try:
            roots = _roots(self.cv, self.cv.work_dir, self.protected)
            return _grant(roots["datasets"], None), name
        except (OSError, ValueError, KeyError, TypeError):
            raise ValidationError("dataset_store_required", "Check the local CV data store") from None

    async def prepare(
        self, session: SessionKey, request: str, options: Mapping[str, Any], command: dict[str, Any],
    ) -> Delivery:
        """Review the exact settings and destination identity without sending host paths to the worker."""
        stratify_by = options.get("stratify_by")
        fields = split_group_fields(options.get("group_by"), stratify_by)
        store, name = await asyncio.to_thread(self._destination, session, request)
        kind = "local CV data store" if self.cv else "private gateway dataset store"
        identity = digest(store._asdict())
        ratios = tuple(map(int, options.get("ratios", (80, 10, 10))))
        seed = int(options.get("seed", 42))
        arguments = ["--ratios", *map(str, ratios), "--seed", str(seed)]
        for field in fields:
            arguments.extend(["--group-by", field])
        if stratify_by is not None:
            arguments.extend(["--stratify-by", stratify_by])
        prefix = (
            f"# Approval includes creating {name}/ in the {kind} (store identity {identity}).\n"
            "# The gateway writes training/, proxy/ and benchmark/ from the approved source. No overwrite.\n"
        )
        prefix += f"import sys\nsys.argv.extend({json.dumps(arguments)})\n"
        command["script"] = prefix + command["script"]
        source = command["inputs"]["dataset.tar"]

        async def publish(outputs: Mapping[str, str]) -> dict[str, Any]:
            cancelled = threading.Event()
            task = asyncio.create_task(asyncio.to_thread(
                publish_split, self.artifacts, execution_owner(session), source, outputs["report"],
                store, name, cancelled, ratios=ratios, seed=seed, group_by=fields or None,
                stratify_by=stratify_by,
            ))
            try:
                result = await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled.set()
                while not task.done():
                    with suppress(asyncio.CancelledError, KhaiError):
                        await asyncio.shield(task)
                raise
            return {**result, "managed_cv": self.cv is not None}

        return Delivery(command, publish)
