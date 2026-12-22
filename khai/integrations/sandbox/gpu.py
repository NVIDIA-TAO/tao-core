# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in GPU scripts on a local registered worker. No CV plan or worker credentials."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from khai.core.contracts.jobs import BindMount
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.targets import gpu_uuid_resource_id
from khai.core.contracts.worker_channels import WorkerRegistration, machine_identity, same_machine
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError, ValidationError
from khai.core.interfaces.sandbox import INTERPRETERS
from khai.integrations.compute.connections import WorkerEndpoint
from khai.integrations.compute.script_jobs import ScriptJobs
from khai.integrations.sandbox.gpu_launcher import launcher_argv
from khai.integrations.sandbox.openshell import MAX_SCRIPT_BYTES
from khai.integrations.storage.local_datasets import DirectoryRef, directory
from khai.integrations.storage.script_artifacts import ScriptStorage

Progress = Callable[[dict[str, Any]], None]
_PROBE_SECONDS = 45
_MAX_SESSIONS = 16


@dataclass
class _Session:
    registration: WorkerRegistration
    device: int
    remaining: int
    inputs: tuple[DirectoryRef, ...]
    probe: dict[str, Any] = field(default_factory=dict)
    status: dict[str, Any] = field(default_factory=dict)
    running: asyncio.Task | None = None
    stopping: bool = False
    cancelled: bool = False
    blocked: bool = False
    workspace_started: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _identity(path: Path) -> DirectoryRef:
    with directory(path) as fd:
        return DirectoryRef.of(path, fd)


def _reserve_gpu(marker: Path, alternate: Path | None) -> None:
    """Acquire this mode's marker and respect unfinished work in the other mode."""
    marker.touch(mode=0o600, exist_ok=False)
    if alternate is not None:
        # Check after exclusive creation so that simultaneous starts under different
        # policies cannot both observe an idle GPU. Even a dangling link blocks reuse.
        try:
            alternate.lstat()
        except FileNotFoundError:
            return
        except OSError:
            marker.unlink()
            raise
        marker.unlink()
        raise FileExistsError


def _probe(result: dict[str, Any], count: int) -> dict[str, Any]:
    """Accept only bounded, non-secret discovery fields from the trusted image."""
    try:
        if result.get("exit_code") != 0 or result.get("truncated"):
            raise ValueError
        info = json.loads(result["stdout"])
        if (info["schema"] != "khai.gpu-probe.v1" or info["cuda"] is not True
                or type(info["memory_bytes"]) is not int or info["memory_bytes"] <= 0
                or not isinstance(info["gpu_name"], str) or not info["gpu_name"].isprintable()
                or not 1 <= len(info["gpu_name"]) <= 128 or not isinstance(info["model_inputs"], list)
                or any(type(i) is not int or not 0 <= i < count for i in info["model_inputs"])):
            raise ValueError
        packages = {name: info["packages"][name] for name in (
            "torch", "transformers", "Pillow", "numpy", "safetensors", "sentencepiece",
        )}
        if not packages["torch"] or any(
            v is not None and not re.fullmatch(r"[a-zA-Z0-9.+_-]{1,128}", v) for v in packages.values()
        ):
            raise ValueError
        verified = {k: info[k] for k in ("gpu_name", "memory_bytes", "model_inputs", "cuda")}
        for key in ("python_version", "torch_cuda_version"):
            if key in info and info[key] is not None:
                if not re.fullmatch(r"[0-9][a-zA-Z0-9.+_-]{0,63}", info[key]):
                    raise ValueError
                verified[key] = info[key]
        return {**verified, "packages": packages}
    except (ValueError, KeyError, TypeError, RecursionError):
        raise CapabilityError(
            "gpu_probe_failed", "The worker could not verify CUDA, PyTorch and the requested input mounts",
        ) from None


def _cancelled() -> dict[str, Any]:
    return {"exit_code": None, "stopped": "cancelled", "cleanup": "confirmed"}


async def _interrupt(job: asyncio.Task, stop: asyncio.Event) -> bool:
    """Pin the stop request to this Job, even if the session later starts another one."""
    await stop.wait()
    return job.cancel()


class GpuExecution:
    """Session-scoped GPU grants. Instantiate off the event loop for storage and machine identity."""

    def __init__(
        self, listener: WorkerEndpoint, scope: AccessScope, root: Path, image: str,
        *, inputs_active: Callable[[str], bool] | None = None, openshell: bool = False,
        physical_reservations: bool = False,
    ) -> None:
        self._listener = listener
        self._scope = scope
        self._openshell = openshell
        if physical_reservations and not openshell:
            raise ValidationError("invalid_config", "Physical reservations require enrolled OpenShell GPUs")
        self._physical_reservations = physical_reservations
        self._machine = None if openshell else machine_identity()
        self._inputs_active = inputs_active
        self.root = root
        self.image = image
        self._storage = ScriptStorage(root)
        self._jobs = ScriptJobs(listener, root / "journals")
        self._sessions: dict[str, _Session] = {}
        self._closed = False

    def _workers(self) -> list[WorkerRegistration]:
        return [w for w in self._listener.workers() if w.scope == self._scope
                and (w.runtime == "openshell-gpu" if self._openshell else
                     w.runtime == "docker" and same_machine(w, self._machine))
                and self._listener.is_connected(w.worker_id)
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", w.worker_id)]

    def inventory(self) -> dict[str, Any]:
        """Report advertised devices. Registration alone never proves runtime readiness."""
        return {"image": self.image, "workers": [
            {"worker": w.worker_id, "devices": [
                {"index": g.index, "name": g.name, "memory_mib": g.memory_mib} for g in w.gpus
            ]} for w in self._workers()
        ]}

    def active(self, owner: str) -> bool:
        """Check for a grant including one that needs cleanup."""
        return owner in self._sessions

    def _authorized(self, owner: str, session: _Session) -> bool:
        """A reset of the primary sandbox also invalidates its shared directory grants."""
        if session.inputs and self._inputs_active and not self._inputs_active(owner):
            session.stopping = True
        return not self._closed and not session.stopping and not session.blocked

    def describe(self, owner: str) -> dict[str, Any]:
        """Report only the calling session's verified runtime and latest job state."""
        session = self._sessions.get(owner)
        if not session or not session.probe:
            return {"available": False, "reason": "Use session new --gpu-worker to authorize PyTorch"}
        available = (self._authorized(owner, session) and session.remaining > 0
                     and session.registration in self._workers())
        return {
            "available": available, "worker": session.registration.worker_id, "device": session.device,
            "seconds_remaining": session.remaining, "image": self.image, "job": dict(session.status),
            **session.probe,
        }

    async def prepare(
        self, owner: str, worker: str, device: int, seconds: int, inputs: tuple[DirectoryRef, ...],
    ) -> None:
        """Verify the selected device with the same mounts and runtime as a real script."""
        if self._openshell and inputs:
            raise ValidationError("invalid_host_inputs", "OpenShell GPU scripts cannot mount host inputs")
        if self._closed or owner in self._sessions or len(self._sessions) >= _MAX_SESSIONS:
            raise ConflictError("gpu_session_unavailable", "Cannot allocate a new GPU session")
        registration = next((w for w in self._workers() if w.worker_id == worker), None)
        if not registration or not any(g.index == device for g in registration.gpus):
            raise CapabilityError("gpu_unavailable", "No matching device on a connected local worker")
        if type(seconds) is not int or not 1 <= seconds <= 3600 or type(device) is not int:
            raise ValidationError("invalid_gpu_grant", "Invalid GPU approval")
        session = self._sessions[owner] = _Session(registration, device, seconds, inputs)
        try:
            async with session.lock:
                result = await self._launch(owner, session, "probe", "# runtime probe", _PROBE_SECONDS, None)
                session.probe = _probe(result, len(inputs))
                session.status = {"state": "ready"}
        except BaseException:
            await self.release(owner)
            raise

    def _stage(
        self, owner: str, session: _Session, interpreter: str, script: str, timeout: int,
    ) -> tuple[Path, tuple[BindMount, ...], tuple[str, ...]]:
        for ref in session.inputs:
            path = Path(ref.path)
            if (path.is_relative_to(self.root) or self.root.is_relative_to(path)
                    or any(path.is_relative_to(p) or p.is_relative_to(path) for p in (
                        Path("/sandbox"), Path("/khai-command"), Path("/opt"), Path("/root"), Path("/var"),
                    )) or _identity(path) != ref):
                raise ValidationError("invalid_host_inputs", "An input directory is reserved or changed")
        workspace = _identity(self._storage.workspace(owner))
        command = self._storage.command(owner, script)
        try:
            mounts = (
                BindMount(source=workspace.path, target="/sandbox/work" if self._openshell else "/sandbox",
                          read_only=False),
                BindMount(source=str(command), target="/khai-command"),
                *(BindMount(source=ref.path, target=ref.path) for ref in session.inputs),
            )
            argv = launcher_argv(
                interpreter, session.inputs, workspace, _identity(command), timeout,
                openshell=self._openshell,
            )
            return command, mounts, argv
        except BaseException:
            self._storage.clear_command(command)
            raise

    async def _launch(
        self, owner: str, session: _Session, interpreter: str, script: str,
        timeout: int, progress: Progress | None, stop: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        def update(event: dict[str, Any]) -> None:
            session.status = {k: event[k] for k in ("state", "job_id") if k in event}
            if progress:
                progress(event)

        # An interrupted gateway cannot silently reuse the same GPU after a crash.
        marker = self.root / f".active-gpu-{session.device}"
        alternate = None
        if self._openshell:
            # Local device indexes can coincide on different enrolled hosts.
            device = next(g for g in session.registration.gpus if g.index == session.device)
            alternate = self.root / f".active-gpu-{gpu_uuid_resource_id(device.uuid)}"
            if self._physical_reservations:
                marker, alternate = alternate, marker
        try:
            await _blocking(_reserve_gpu, marker, alternate, rollback=lambda _: marker.unlink())
        except FileExistsError:
            raise ConflictError("gpu_busy", "GPU in use or awaiting cleanup reconciliation") from None
        except OSError:
            raise ProviderError("gpu_storage_failed", "Could not reserve the GPU") from None
        command = None
        try:
            session.workspace_started = True
            command, mounts, argv = await _blocking(
                self._stage, owner, session, interpreter, script, timeout,
                rollback=lambda staged: self._storage.clear_command(staged[0]),
            )
            if stop is not None and stop.is_set():
                return _cancelled()
            if session.registration not in self._workers():
                raise CapabilityError("gpu_unavailable", "Worker disconnected. Request a new session.")
            if not self._authorized(owner, session):
                raise CapabilityError("gpu_unavailable", "This GPU session is closing")
            session.running = asyncio.create_task(self._jobs.run(
                registration=session.registration, image=self.image, gpu=session.device, mounts=mounts,
                argv=argv, timeout_seconds=timeout, on_event=update,
            ))
            watcher = asyncio.create_task(_interrupt(session.running, stop)) if stop is not None else None
            try:
                result = await session.running
                if result.get("cleanup") != "confirmed":
                    raise ProviderError("cleanup_uncertain", "GPU cleanup is unconfirmed. Do not retry.")
                return result
            except asyncio.CancelledError:
                # ScriptJobs settles the Project before propagating cancellation. Unconfirmed
                # termination raises cleanup_uncertain instead and must retain the device marker.
                if watcher is not None and watcher.done() and watcher.result():
                    return _cancelled()
                raise
            except KhaiError as error:
                session.blocked = error.code == "cleanup_uncertain"
                raise
            except Exception:
                session.blocked = True
                raise ProviderError("cleanup_uncertain", "GPU cleanup unconfirmed. Do not retry.") from None
            finally:
                session.running = None
                if watcher is not None:
                    watcher.cancel()
                    await asyncio.gather(watcher, return_exceptions=True)
        except OSError:
            raise ProviderError("gpu_storage_failed", "Could not prepare the private GPU workspace") from None
        finally:
            if not session.blocked:
                try:
                    if command:
                        await _blocking(self._storage.clear_command, command)
                finally:
                    await _blocking(marker.unlink)

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int,
        artifacts: tuple[str, ...], progress: Progress | None,
    ) -> dict[str, Any]:
        """Run one script under an existing grant. Never switch environments on failure."""
        return await self.run_process(owner, interpreter, script, timeout_seconds, artifacts, progress, None)

    async def run_process(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int,
        artifacts: tuple[str, ...], progress: Progress | None, stop: asyncio.Event | None,
    ) -> dict[str, Any]:
        """Forward sampled output and stop a single command without revoking its session grant."""
        session = self._sessions.get(owner)
        if not session or not self.describe(owner)["available"]:
            raise CapabilityError("gpu_unavailable", "GPU access unavailable. Check execution_environments.")
        if ((interpreter not in INTERPRETERS and not (self._openshell and interpreter == "argv"))
                or len(script.encode()) > MAX_SCRIPT_BYTES
                or type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 600):
            raise ValidationError("invalid_gpu_script", "Invalid GPU script, interpreter or time limit")
        if session.lock.locked():
            raise ConflictError("gpu_busy", "Another script is active for this session")
        async with session.lock:
            if stop is not None and stop.is_set():
                session.status = {"state": "cancelled"}
                return _cancelled()
            started = time.monotonic()
            refused = False
            session.status = {"state": "preparing"}
            try:
                result = await self._launch(
                    owner, session, interpreter, script, min(timeout_seconds, session.remaining),
                    progress, stop,
                )
                if artifacts and result.get("exit_code") == 0 and not result.get("stopped"):
                    try:
                        result["artifacts"] = await _blocking(self._storage.publish, owner, artifacts)
                    except (KhaiError, OSError):
                        result["artifact_error"] = "Script completed. Could not publish the selected files."
                session.status = {**session.status, "state": result.get("stopped") or (
                    "succeeded" if result.get("exit_code") == 0 else "failed"
                )}
                return result
            except asyncio.CancelledError:
                session.status = {**session.status, "state": "cancelled"}
                if session.cancelled:
                    return _cancelled()
                raise
            except KhaiError as error:
                refused = isinstance(error, ConflictError) and error.code in ("gpu_busy", "worker_busy")
                session.status = {**session.status, "state": error.code}
                raise
            finally:
                if not refused:
                    elapsed = max(1, math.ceil(time.monotonic() - started))
                    session.remaining = max(0, session.remaining - elapsed)

    async def artifacts(self, owner: str) -> list[dict[str, Any]]:
        """List durable files with verified local paths for the trusted CLI."""
        return await asyncio.to_thread(self._storage.list_artifacts, owner, with_paths=True)

    async def cancel(self, owner: str) -> None:
        """Stop the running command, disable subsequent GPU launches and wait for cleanup."""
        session = self._sessions.get(owner)
        if not session or not session.running:
            raise ConflictError("no_running_script", "No GPU script is running")
        if not session.cancelled:
            session.stopping = True
            session.cancelled = True
            session.running.cancel()
        async with session.lock:
            if session.blocked:
                raise ProviderError("cleanup_uncertain", "GPU cleanup is unconfirmed. Do not retry.")

    async def release(self, owner: str) -> None:
        """Wait for confirmed cleanup before discarding private script files. Retain exported artifacts."""
        session = self._sessions.get(owner)
        if session:
            session.stopping = True
            async with session.lock:
                if self._sessions.get(owner) is not session:
                    return  # Concurrent detach or shutdown already released this grant.
                if session.blocked:
                    raise ProviderError("cleanup_uncertain", "GPU cleanup is unconfirmed. Do not retry.")
                # A rejected probe never owned an earlier gateway's quarantined scratch.
                if session.workspace_started:
                    await _blocking(self._storage.release, owner)
                self._sessions.pop(owner, None)

    async def close(self) -> None:
        """Finish GPU shutdown before the worker listener is closed."""
        self._closed = True
        for session in list(self._sessions.values()):
            if session.running and not session.cancelled:
                session.stopping = True
                session.cancelled = True
                session.running.cancel()
        outcomes = await asyncio.gather(
            *(self.release(o) for o in list(self._sessions)), return_exceptions=True,
        )
        if any(isinstance(r, BaseException) for r in outcomes):
            raise ProviderError("cleanup_uncertain", "Some GPU workspaces require reconciliation")


async def _blocking(fn, *args, rollback=None, **kwargs):
    """A cancelled caller must wait for in-flight filesystem operations before removing mounts."""
    operation = asyncio.create_task(asyncio.to_thread(fn, *args, **kwargs))
    cancelled = False
    while not operation.done():
        try:
            await asyncio.shield(operation)
        except asyncio.CancelledError:
            cancelled = True
    result = operation.result()
    if cancelled:
        if rollback is not None:
            await _blocking(rollback, result)
        raise asyncio.CancelledError
    return result
