# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local grants for the lifetime of one gateway session."""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.scope import SessionKey
from khai.core.errors import ValidationError
from khai.harness.tools.registry import execution_owner

if TYPE_CHECKING:
    from khai.integrations.sandbox.cpu import CpuSession
    from khai.integrations.sandbox.gpu import GpuExecution
    from khai.integrations.sandbox.session import OpenShellSandbox
    from khai.integrations.storage.target_store import TargetStore


@dataclass(frozen=True, kw_only=True)
class HostSessionInputs:
    """Apply explicit local grants to private workspaces and the owner-scoped target store."""

    sandbox: "OpenShellSandbox | CpuSession | None"
    work: Path
    protected: tuple[Path, ...]
    gpu: "GpuExecution | None" = None
    target_store: "TargetStore | None" = None
    closed: Callable[[], Sequence[str]] = tuple

    def _protected_paths(self) -> tuple[Path, ...]:
        # A plan can close a test set after startup, even in an external data store.
        return (*self.protected, *map(Path, self.closed()))

    def input_options(self) -> tuple[str, ...]:
        """Advertise only routes which accept copies during interactive chat."""
        from khai.integrations.sandbox.cpu import CpuSession

        options = []
        if isinstance(self.sandbox, CpuSession):
            options.append("snapshot")
        if self.target_store is not None:
            options.append("artifact")
        return tuple(options)

    def snapshot_ids(self, key: SessionKey) -> list[str]:
        """Return opaque identifiers for the current immutable copies, in input order."""
        from khai.apps.bootstrap.attachments import snapshot_id

        if not self.active(key) or "snapshot" not in self.input_options():
            return []
        state = self.sandbox.describe(execution_owner(key))
        return [
            snapshot_id(project, item["sha256"])
            for project, item in zip(state["project_ids"], state["inputs_at_grant"], strict=True)
        ]

    async def attach(self, key: SessionKey, token: str) -> dict[str, Any]:
        """Append one read-only CPU snapshot or publish a verified artifact for this owner."""
        from khai.apps.bootstrap.attachments import consume_attachment
        from khai.integrations.sandbox.cpu import CpuSession

        protected = await asyncio.to_thread(self._protected_paths)
        item = await asyncio.to_thread(consume_attachment, self.work, token, key.session_id, protected)
        owner = execution_owner(key)
        if item.staged is None and isinstance(self.sandbox, CpuSession):
            current = self.snapshot_ids(key)
            if item.receipt["snapshot_id"] in current:
                index = current.index(item.receipt["snapshot_id"])
            else:
                (index,) = await self.sandbox.append_inputs(
                    owner, item.payload, project_ids=(item.project,), work_id=item.work_id,
                )
            return {**item.receipt, "input_index": index}
        if item.staged is not None and self.target_store is not None:
            name = item.receipt["name"]
            expected = {name: (item.receipt["sha256"], item.receipt["size"])}
            publication = asyncio.create_task(asyncio.to_thread(
                self.target_store.publish, owner, {name: item.staged}, expected=expected,
            ))
            try:
                await asyncio.shield(publication)
            except asyncio.CancelledError:
                # Keep the session reserved until the private store has committed or rolled back.
                await asyncio.gather(publication, return_exceptions=True)
                raise
            except ValueError:
                raise ValidationError("invalid_host_inputs", "Could not verify the staged artifact") from None
            return item.receipt
        raise ValidationError("host_inputs_unavailable", "The selected input route is unavailable")

    async def prepare(self, key: SessionKey, token: str) -> None:
        """Consume one local approval before chat, keeping CPU snapshots separate from GPU grants."""
        from khai.apps.bootstrap.host_inputs import consume_grant, consume_session_grant
        from khai.integrations.sandbox.cpu import CpuSession

        owner = execution_owner(key)
        snapshot = None
        protected = await asyncio.to_thread(self._protected_paths)
        if self.sandbox is None or isinstance(self.sandbox, CpuSession):
            snapshot, ids, work_id, grant = await asyncio.to_thread(
                consume_session_grant, self.work, token, protected,
            )
            if snapshot is not None and self.sandbox is None:
                raise ValidationError("invalid_host_inputs", "This gateway has no CPU session workspace")
            inputs = ()
        else:
            inputs, grant, work_id = await asyncio.to_thread(consume_grant, self.work, token, protected)
        if grant and self.gpu is None:
            raise ValidationError("gpu_unavailable", "This gateway has no GPU script environment configured")
        if snapshot is not None:
            await self.sandbox.prepare_inputs(owner, snapshot, project_ids=ids, work_id=work_id)
        elif inputs:
            await self.sandbox.prepare_inputs(owner, inputs, work_id=work_id)
        if grant:
            try:
                await self.gpu.prepare(owner, grant.worker, grant.device, grant.seconds, inputs)
            except BaseException:
                if inputs or snapshot is not None:
                    await self.sandbox.release_inputs(owner)
                raise

    def active(self, key: SessionKey) -> bool:
        """Report availability without disclosing any path."""
        return self.sandbox is not None and self.sandbox.has_inputs(execution_owner(key))

    async def release(self, key: SessionKey) -> None:
        """Dispose of the owner's input sandbox."""
        owner = execution_owner(key)
        try:
            if self.gpu is not None:
                await self.gpu.release(owner)
        finally:
            if self.sandbox is not None:
                await self.sandbox.release_inputs(owner)
