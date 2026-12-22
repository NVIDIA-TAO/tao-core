# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disposable and session-scoped CPU commands through an enrolled OpenShell worker."""

import asyncio
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.contracts.worker_channels import WorkerRegistration
from khai.core.errors import ConflictError, ProviderError, ValidationError
from khai.core.interfaces.sandbox import MAX_SNAPSHOT_BYTES
from khai.integrations.compute.connections import WorkerEndpoint
from khai.integrations.compute.script_jobs import ScriptJobs


class CpuExecution:
    """Serialize disposable calls on a single enrolled worker. Never fall back to local execution."""

    disposable = True
    writable: tuple[str, ...] = ()

    def __init__(self, listener: WorkerEndpoint, journals: Path, image: str) -> None:
        self._listener = listener
        self._jobs = ScriptJobs(listener, journals)
        self._image = image
        self._closed = False
        self._slot = asyncio.Lock()

    def describe(self, owner: str) -> dict[str, Any]:
        """Identify the execution environment without revealing worker addresses or keys."""
        return {"backend": "openshell", "image": self._image, "persistent": False}

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int
    ) -> dict[str, Any]:
        """Run a script on stdin under the approved interpreter."""
        return await self._run(interpreter, timeout_seconds, script=script, owner=owner)

    async def run_argv(
        self, owner: str, argv: tuple[str, ...], timeout_seconds: int
    ) -> dict[str, Any]:
        """Pass literal arguments to the sandbox launcher without shell expansion."""
        return await self._run("argv", timeout_seconds, argv=argv, owner=owner)

    def _worker(self) -> WorkerRegistration:
        peers = self._listener.workers()
        if self._closed or len(peers) != 1 or peers[0].runtime != "openshell":
            raise ProviderError("sandbox_unavailable", "The enrolled OpenShell CPU worker is unavailable")
        return peers[0]

    async def _run(
        self, interpreter: str, timeout_seconds: int, *, owner: str, script: str = "",
        argv: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        async with self._slot:
            return await self._jobs.run_cpu(
                self._worker(), self._image, interpreter=interpreter, timeout_seconds=timeout_seconds,
                script=script, argv=argv,
            )

    async def close(self) -> None:
        """Stop new submissions and wait for any owner still settling a Project."""
        self._closed = True
        async with self._slot:
            return


@dataclass
class _Workspace:
    contents: bytes = field(default=b"{}", repr=False)
    inputs: bytes = field(default=b"[]", repr=False)
    project_ids: tuple[str, ...] = ()
    work_id: str | None = None
    fingerprints: tuple[dict[str, Any], ...] = ()
    quarantined: bool = False


def _granted(
    inputs: bytes, project_ids: tuple[str, ...], work_id: str, previous: _Workspace | None = None,
) -> _Workspace:
    """Fingerprint the authorized copy. No original path is interpreted or retained here."""
    try:
        if (
            type(inputs) is not bytes or not 0 < len(inputs) <= MAX_SNAPSHOT_BYTES
            or not 1 <= len(project_ids) <= 8
            or any(not re.fullmatch("[0-9a-f]{64}", key) for key in (*project_ids, work_id))
        ):
            raise ValueError
        trees = json.loads(inputs.decode())
        if not isinstance(trees, list) or len(trees) != len(project_ids):
            raise ValueError
        if previous and previous.project_ids:
            if previous.work_id != work_id or len(previous.project_ids) + len(project_ids) > 8:
                raise ValueError
            project_ids = previous.project_ids + project_ids
            trees = json.loads(previous.inputs) + trees
            inputs = json.dumps(trees, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        if len(set(project_ids)) != len(project_ids) or len(inputs) > MAX_SNAPSHOT_BYTES:
            raise ValueError
        # The worker reconstructs implicit parents separately under each numbered root.
        remaining = 4096
        fingerprints = []
        for index, tree in enumerate(trees):
            if not tree or len(tree) > remaining:
                raise ValueError
            parents = set()
            for name in tree:
                parents.update(path for path in Path(name).parents if path.parts)
                if len(tree) + len(parents) > remaining:
                    raise ValueError
            remaining -= len(tree) + len(parents)
            encoded = json.dumps(tree, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            size = sum(len(data) // 4 * 3 - data.count("=") for data, _ in tree.values())
            fingerprints.append({
                "index": index, "status": "complete", "sha256": hashlib.sha256(encoded).hexdigest(),
                "files": len(tree), "bytes": size,
            })
    except (ValueError, TypeError, AttributeError, RecursionError):
        raise ValidationError("invalid_host_inputs", "Invalid CPU input snapshot") from None
    return _Workspace(
        contents=previous.contents if previous else b"{}",
        inputs=inputs, project_ids=project_ids, work_id=work_id, fingerprints=tuple(fingerprints),
    )


class CpuSession(CpuExecution):
    """Carry a bounded private working copy between fresh, independently confined Projects."""

    disposable = False
    session_workspace = True
    _MAX_OWNERS = 16

    def __init__(
        self, listener: WorkerEndpoint, journals: Path, image: str, *, unified: bool = False,
    ) -> None:
        super().__init__(listener, journals, image)
        self._unified = unified
        self._owners: dict[str, _Workspace] = {}

    def describe(self, owner: str) -> dict[str, Any]:
        """Expose fingerprints and grant identities solely to the trusted session tools."""
        state = self._owners.get(owner) or _Workspace()
        availability = {}
        if self._unified:
            try:
                self._worker()
            except ProviderError:
                availability["available"] = False
            else:
                availability["available"] = not state.quarantined
        return {
            **availability,
            **super().describe(owner), "persistent": True,
            "inputs_at_grant": [dict(item) for item in state.fingerprints],
            "project_ids": list(state.project_ids), "work_id": state.work_id,
        }

    def has_inputs(self, owner: str) -> bool:
        """Check the owner's current grant without consulting any host paths."""
        state = self._owners.get(owner)
        return bool(state and state.project_ids)

    def _reserve(self, owner: str, new: _Workspace) -> _Workspace:
        if self._closed or not owner or (owner not in self._owners and len(self._owners) >= self._MAX_OWNERS):
            raise ProviderError("sandbox_unavailable", "No CPU session workspace is available")
        self._owners[owner] = new
        return new

    async def prepare_inputs(
        self, owner: str, inputs: bytes, *, project_ids: tuple[str, ...], work_id: str,
    ) -> None:
        """Attach a checked, immutable CLI snapshot only to a fresh owner."""
        async with self._slot:
            if owner in self._owners:
                raise ValidationError("invalid_host_inputs", "An existing session cannot receive new inputs")
            state = await asyncio.to_thread(_granted, inputs, project_ids, work_id)
            self._reserve(owner, state)

    async def append_inputs(
        self, owner: str, inputs: bytes, *, project_ids: tuple[str, ...], work_id: str,
    ) -> tuple[int, ...]:
        """Append an approved batch between Jobs. Publish all new indexes or leave the session intact."""
        async with self._slot:
            previous = self._owners.get(owner)
            if previous and previous.quarantined:
                raise ProviderError("sandbox_quarantined", "Unconfirmed CPU cleanup. Do not retry.")
            state = await asyncio.to_thread(_granted, inputs, project_ids, work_id, previous)
            self._reserve(owner, state)
            return tuple(range(len(state.project_ids) - len(project_ids), len(state.project_ids)))

    async def release_inputs(self, owner: str) -> None:
        """Drain any live Job, then revoke input access and erase the owner's private copy."""
        async with self._slot:
            state = self._owners.get(owner)
            if state and state.quarantined:
                raise ProviderError("cleanup_uncertain", "Reconcile the CPU Project before reuse")
            self._owners.pop(owner, None)

    async def _run(
        self, interpreter: str, timeout_seconds: int, *, script: str = "", argv: tuple[str, ...] = (),
        owner: str, output: Callable[[str, bytes], None] | None = None,
    ) -> dict[str, Any]:
        async with self._slot:
            state = self._owners.get(owner)
            if state and state.quarantined:
                raise ProviderError("sandbox_quarantined", "Unconfirmed CPU cleanup. Do not retry.")
            worker = self._worker()
            if state is None:
                state = self._reserve(owner, _Workspace())
            try:
                result, updated = await self._jobs.run_session(
                    worker, self._image, workspace=state.contents, inputs=state.inputs,
                    interpreter=interpreter, script=script, argv=argv, timeout_seconds=timeout_seconds,
                    output=output,
                )
            except asyncio.CancelledError:
                self._owners.pop(owner, None)
                raise
            except (ConflictError, ValidationError):
                if state.contents == b"{}" and not state.project_ids:
                    self._owners.pop(owner, None)
                raise
            except ProviderError as error:
                if error.code == "cleanup_uncertain":
                    self._owners[owner] = _Workspace(quarantined=True)
                elif error.code == "cpu_execution_unknown":
                    self._owners.pop(owner, None)
                    raise ProviderError(
                        error.code, "CPU execution unconfirmed. Workspace and inputs reset. Do not retry."
                    ) from None
                raise
            if result.get("cleanup") != "confirmed":
                self._owners[owner] = _Workspace(quarantined=True)
                raise ProviderError("cleanup_uncertain", "CPU cleanup is unconfirmed. Do not retry.")
            if result.get("stopped"):
                self._owners.pop(owner, None)
                return {**result, "workspace_reset": True}
            state.contents = updated
            if state.contents == b"{}" and not state.project_ids:
                self._owners.pop(owner, None)
            return result

    async def run_argv(
        self, owner: str, argv: tuple[str, ...], timeout_seconds: int, *,
        output: Callable[[str, bytes], None] | None = None, stop: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        """Preserve literal arguments for both foreground and managed session commands."""
        return await self._command(owner, "argv", timeout_seconds, output, stop, argv=argv)

    async def run_process(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int,
        output: Callable[[str, bytes], None], stop: asyncio.Event,
    ) -> dict[str, Any]:
        """Stream raw script output and keep the slot until a requested stop settles."""
        return await self._command(owner, interpreter, timeout_seconds, output, stop, script=script)

    async def _command(
        self, owner: str, interpreter: str, timeout_seconds: int,
        output: Callable[[str, bytes], None] | None, stop: asyncio.Event | None,
        *, script: str = "", argv: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        if stop is None:
            return await self._run(
                interpreter, timeout_seconds, script=script, argv=argv, owner=owner, output=output,
            )
        cancelled = {
            "exit_code": None, "stopped": "cancelled", "cleanup": "confirmed",
            "stdout": "", "stderr": "", "truncated": True,
        }
        if stop.is_set():
            return cancelled
        run = asyncio.create_task(self._run(
            interpreter, timeout_seconds, script=script, argv=argv, owner=owner, output=output,
        ))
        signal = asyncio.create_task(stop.wait())
        try:
            await asyncio.wait((run, signal), return_when=asyncio.FIRST_COMPLETED)
        finally:
            signal.cancel()
            if not run.done():
                run.cancel()
            await asyncio.gather(run, signal, return_exceptions=True)
        if run.cancelled():
            return {**cancelled, "workspace_reset": owner not in self._owners}
        return run.result()

    async def close(self) -> None:
        """Revoke all session data once active submissions settle."""
        await super().close()
        self._owners.clear()
