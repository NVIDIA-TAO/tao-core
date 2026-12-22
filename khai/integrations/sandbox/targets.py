# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute approved, immutable script jobs on isolated target workers."""

import asyncio
import json
import os
import re
import secrets
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.targets import (
    DEFAULT_TIMEOUT,
    GPU_WIRE_SCHEMA,
    MAX_ARGUMENT_BYTES,
    MAX_BATCH_BYTES,
    MAX_FILES,
    MAX_TIMEOUT,
    TARGET_PAGE_SIZE,
    WIRE_SCHEMA,
    valid_gpu_identity,
    valid_path,
)
from khai.core.contracts.worker_channels import WorkerRegistration, gpu_matches
from khai.core.errors import KhaiError, ValidationError
from khai.core.validation import digest
from khai.integrations.sandbox.target_config import inventory_digest, trust_digest, workers
from khai.integrations.sandbox.target_transport import Worker, transfer
from khai.integrations.storage.target_store import TargetStore

if TYPE_CHECKING:
    from khai.integrations.compute.connections import WorkerEndpoint
    from khai.integrations.sandbox.worker_inventory import WorkerInventory

_IO_ERRORS = (ValueError, OSError, EOFError, asyncio.TimeoutError, RecursionError)
_RUNTIME_TTL_SECONDS = 60
_RUNTIME_FIELDS = (
    "architecture", "python", "cuda", "gpu", "gpu_uuid", "compute_capability", "memory_mib",
    "shared_memory", "tensorrt", "packages", "tools",
)
_RuntimeKey = tuple[str | None, int | None, str | None]


@dataclass(frozen=True)
class _RuntimeSnapshot:
    """Only the successful, session-independent runtime report. Never a reservation or grant."""

    image: str
    trust_sha256: str | None
    registration: WorkerRegistration | None
    checked_at: float
    report: str


def _runtime_key(worker: Worker) -> _RuntimeKey:
    return worker.worker_id, worker.device, worker.environment


def _registered_device(worker: Worker, registration: WorkerRegistration) -> dict[str, Any]:
    """Expose only the selected GPU, without any other devices or enrollment details."""
    if worker.device is None:
        return {}
    gpu = next(g for g in registration.gpus if g.index == worker.device)
    return {"registered_gpu": {
        "index": gpu.index, "name": gpu.name, "uuid": gpu.uuid, "memory_mib": gpu.memory_mib,
        "shared_memory": gpu.shared_memory,
    }}


def _command(interpreter: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical command for both review and submission, independent of the calling tool."""
    if set(arguments) - {
        "target",
        "environment",
        "timeout_seconds",
        "inputs",
        "artifacts",
        "script",
        "argv",
        "approval_id",
    }:
        raise ValueError("Unexpected target option")
    script = arguments.get("script", "")
    argv = arguments.get("argv", [])
    timeout = arguments.get("timeout_seconds", DEFAULT_TIMEOUT)
    if (
        type(timeout) is not int
        or not 1 <= timeout <= MAX_TIMEOUT
        or not isinstance(script, str)
        or not isinstance(argv, list)
        or len(argv) > 1024
        or any(not isinstance(value, str) or "\x00" in value for value in (script, *argv))
        or sum(len(s.encode()) for s in (script, *argv)) > MAX_ARGUMENT_BYTES
    ):
        raise ValueError("Invalid target command or timeout")
    if interpreter == "argv":
        if "script" in arguments or not argv or not argv[0]:
            raise ValueError("A direct command requires argv only")
    elif interpreter not in ("python", "bash") or not script or "argv" in arguments:
        raise ValueError("A Python or Bash job requires a script only")
    return {"interpreter": interpreter, "script": script, "argv": list(argv), "timeout_seconds": timeout}


def _names(values: list[str]) -> None:
    if (
        len(values) > MAX_FILES
        or not all(valid_path(name) for name in values)
        or len(set(values)) != len(values)
        or any(a.startswith(b + "/") for a in values for b in values)
    ):
        raise ValueError("Choose distinct, non-overlapping relative artifact paths")


def _message(worker: Worker, job_id: str, **params: Any) -> dict[str, Any]:
    return {"schema": WIRE_SCHEMA, "job_id": job_id, "image": worker.image, "device": worker.device, **params}


def _gpu_identity(runtime: Mapping[str, Any]) -> dict:
    return {key: runtime[key] for key in ("gpu", "compute_capability", "gpu_uuid") if key in runtime}


def _details(worker: Worker) -> dict[str, Any]:
    if worker.worker_id is None:
        return {}
    return {
        **({"transport": "openshell-target", "target_id": worker.target_id} if worker.target_id else {}),
        "worker_id": worker.worker_id,
        "resource": "cpu" if worker.device is None else "gpu",
        "environment": worker.environment,
    }


def _destination(worker: Worker) -> dict:
    """Return a public inventory entry without exposing operator SSH settings."""
    info = {
        "image": worker.image,
        "device": worker.device,
        "architecture": worker.architecture,
        "approval_required": True,
        "max_timeout_seconds": MAX_TIMEOUT,
        "available": False,
        **_details(worker),
    }
    if worker.worker_id is not None:
        info["environments"] = [name for name, _ in worker.profiles]
        if worker.gpu_type:
            info["gpu_type"] = worker.gpu_type
    return info


def _compatible(worker: Worker, runtime: object) -> bool:
    if not isinstance(runtime, dict) or runtime.get("architecture") != worker.architecture:
        return False
    if worker.device is None:
        return worker.worker_id is None or runtime.get("cuda") is False
    if runtime.get("cuda") is not True:
        return False
    if worker.worker_id is None:
        return True  # Legacy workers report only CUDA availability.
    if worker.gpu_uuid and runtime.get("gpu_uuid") != worker.gpu_uuid[4:].replace("-", "").lower():
        return False
    return valid_gpu_identity(_gpu_identity(runtime)) and (
        worker.gpu_type is None or gpu_matches(runtime["gpu"], worker.gpu_type)
    )


@contextmanager
def _device_guard(worker: Worker, *, read_only: bool = False) -> Iterator[None]:
    """Serialize a probe with the transition to a durable job, even across CLI processes."""
    if worker.device is None:
        yield
        return
    import fcntl

    resource = worker.resource_id
    path = worker.root / "state" / f"gpu-{resource}.lock"
    # Keep lock files in place. Unlinking them can let two probes lock different inodes.
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        mode = fcntl.LOCK_SH if read_only else fcntl.LOCK_EX
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


class TargetExecution:
    """A private, owner-scoped human review boundary shared by scripts and managed processes."""

    def __init__(
        self, root: Path, *, listener: "WorkerEndpoint | None" = None, registered: bool | None = None,
        inventory: "WorkerInventory | None" = None,
    ) -> None:
        self._unified = inventory is not None
        self._members = {w.worker_id: w for w in inventory.members} if inventory else {}
        if inventory is not None and (inventory.root != root or not inventory.targets):
            raise ValidationError("invalid_config", "No named targets in this worker inventory")
        self._workers = dict(inventory.targets) if inventory is not None else workers(root)
        first = next(iter(self._workers.values()))
        self.registered = first.target_id is not None
        self.trusted_ws = self.registered and first.certificate_sha256 is None
        self.inventory_sha256 = first.trust_sha256 if self.registered else None
        self._discovery_digest = self.inventory_sha256
        if first.profiles and not self.registered:
            self._discovery_digest = inventory_digest(root)
        self._runtimes: dict[_RuntimeKey, _RuntimeSnapshot] = {}
        if (registered is not None and registered != self.registered) or (listener and not self.registered):
            raise ValidationError("invalid_config", "Target inventory does not match the execution mode")
        self._listener = listener
        self._root = root
        try:
            self.store = TargetStore(root / "state")
        except ValueError as error:
            raise ValidationError("invalid_config", "Target state is unavailable") from error

    def _registration(self, worker: Worker) -> WorkerRegistration:
        listener = self._listener
        if not listener or listener.open_enrollment or not worker.worker_id:
            raise ValueError("A pinned target listener is required")
        member = self._members.get(worker.worker_id)
        if self._unified and (member is None or "targets" not in member.capabilities):
            raise ValueError("Worker has no target grant")
        runtime = member.runtime if member else "openshell-target"
        images = member.target_images if member else ()
        binding = listener.binding(worker.worker_id)
        if (
            binding.runtime != runtime or binding.target_id != worker.target_id
            or binding.target_images != images or (images and worker.image not in images)
            or binding.certificate_sha256 != worker.certificate_sha256
            or dict(binding.gpu_devices) != dict(worker.gpu_devices)
        ):
            raise ValueError("Target binding mismatch")
        for registration in listener.workers():
            if (
                registration.worker_id == worker.worker_id and registration.target_id == binding.target_id
                and registration.runtime == runtime and registration.scope == binding.scope
                and registration.supports_targets and registration.target_images == images
                and {str(g.index): g.uuid for g in registration.gpus} == dict(worker.gpu_devices)
            ):
                return registration
        raise ValueError("Target worker unavailable")

    async def _transfer(
        self, worker: Worker, message: dict, files: dict[str, Path], staging: Path, stop: asyncio.Event,
        expected: WorkerRegistration | None,
    ) -> dict[str, Any]:
        if not self.registered:
            return await transfer(worker, message, files, staging, stop)
        from khai.integrations.compute.target_jobs import registered_transfer

        try:
            current = await asyncio.to_thread(inventory_digest, self._root, unified=self._unified)
            if current != worker.trust_sha256:
                raise ValueError("Target inventory changed")
            registration = self._registration(worker)
            if expected is not None and registration is not expected:
                raise ValueError("Target worker changed")
        except (KhaiError, *_IO_ERRORS):
            return {
                "cleanup": "confirmed", "error": "target_unavailable", "exit_code": None, "artifacts": [],
            }
        try:
            return await registered_transfer(
                self._listener, registration, self._root / "state" / "compute" / registration.worker_id,
                message, files, staging, stop,
            )
        except KhaiError:
            raise OSError("Unconfirmed target result") from None

    async def _probe(
        self, worker: Worker, stop: asyncio.Event, job_id: str | None = None,
        *, expected: WorkerRegistration | None = None,
    ) -> dict[str, Any]:
        # All live probes, including approval and launch preflights, supersede previous evidence.
        key = _runtime_key(worker)
        self._runtimes.pop(key, None)
        message = _message(
            worker,
            job_id or secrets.token_hex(16),
            interpreter="probe",
            script="",
            argv=[],
            inputs=[],
            artifacts=[],
            timeout_seconds=30,
        )
        info = {**_destination(worker), "cleanup": "uncertain"}
        try:
            with tempfile.TemporaryDirectory() as staging:
                response = await asyncio.wait_for(
                    self._transfer(worker, message, {}, Path(staging), stop, expected),
                    timeout=120 if self.registered else 45,
                )
            info["cleanup"] = response["cleanup"]
            if (
                response.get("exit_code") != 0
                or response["cleanup"] != "confirmed"
                or response.get("truncated")
                or response.get("stopped")
                or response.get("error")
            ):
                return {**info, "error": response.get("error", "probe_failed")}
            runtime = json.loads(response.get("stdout", ""))
            if not _compatible(worker, runtime):
                return {**info, "error": "capability_mismatch"}
            if self.registered:
                try:
                    if self._registration(worker) is not expected:
                        return {**info, "error": "target_unavailable"}
                except (KhaiError, *_IO_ERRORS):
                    return {**info, "error": "target_unavailable"}
            if worker.profiles and not stop.is_set():
                # This cache is shared across sessions. Store only runtime facts and give each
                # reader its own copy, even for nested package and tool versions.
                report = json.dumps({k: runtime[k] for k in _RUNTIME_FIELDS if k in runtime})
                self._runtimes[key] = _RuntimeSnapshot(
                    worker.image, worker.trust_sha256, expected, time.monotonic(), report,
                )
            return {**info, "available": True, "runtime": runtime}
        except _IO_ERRORS:
            return {**info, "error": "probe_failed"}

    @property
    def target_profiles(self) -> dict[str, tuple[str, ...]] | None:
        """Expose allowed IDs and profile names without exposing worker credentials or hosts."""
        if not next(iter(self._workers.values())).profiles:
            return None
        return {key: tuple(name for name, _ in w.profiles) for key, w in self._workers.items()}

    def _select(self, target: str, environment: str | None) -> Worker:
        if not isinstance(target, str) or target not in self._workers:
            raise ValueError("Unknown execution target")
        worker = self._workers[target]
        if environment is None:
            return worker
        profiles = dict(worker.profiles)
        if not isinstance(environment, str) or environment not in profiles:
            raise ValueError("Unknown target environment")
        return replace(worker, environment=environment, image=profiles[environment])

    def _cached(self, worker: Worker, registration: WorkerRegistration | None) -> dict[str, Any]:
        key = _runtime_key(worker)
        snapshot = self._runtimes.get(key)
        if snapshot is not None:
            age = time.monotonic() - snapshot.checked_at
            # The listener holds one immutable registration object per connection. A reconnect
            # can have identical fields (including instance_id) but must be verified afresh.
            if (
                snapshot.image == worker.image and snapshot.trust_sha256 == worker.trust_sha256
                and snapshot.registration is registration
                and 0 <= age < _RUNTIME_TTL_SECONDS
            ):
                # Aliases may allow different profiles or require a different GPU model.
                runtime = json.loads(snapshot.report)
                if not _compatible(worker, runtime):
                    return {"error": "capability_mismatch"}
                return {
                    "available": True, "cached": True, "cache_age_seconds": int(age),
                    "runtime": runtime,
                }
            self._runtimes.pop(key, None)
        return {"readiness": "unknown"}

    async def _available(self, worker: Worker, *, probe: bool) -> dict[str, Any]:
        """Check reservations every time. Only requested probes may launch work here."""
        try:
            with _device_guard(worker, read_only=not probe):
                if worker.device is not None:
                    resource = worker.resource_id
                    if await asyncio.to_thread(self.store.busy, resource):
                        return {**_destination(worker), "error": "device_reserved"}
                if not probe:
                    return _destination(worker)
                registration = self._registration(worker) if self.registered else None
                return await self._probe(worker, asyncio.Event(), expected=registration)
        except BlockingIOError:
            return {**_destination(worker), "error": "device_reserved"}
        except (KhaiError, *_IO_ERRORS):
            return {**_destination(worker), "error": "probe_failed"}

    def _discovery_status(self, worker: Worker, info: dict[str, Any], *, refresh: bool) -> dict[str, Any]:
        # Check the connection *after* awaiting the reservation lookup or probe. Either can
        # span a reconnect, even when the worker's process and GPU identifiers are unchanged.
        registration = None
        if self.registered:
            try:
                registration = self._registration(worker)
            except (KhaiError, *_IO_ERRORS):
                self._runtimes.pop(_runtime_key(worker), None)
                return {**_destination(worker), "connected": False, "error": "target_unavailable",
                        "readiness": "unavailable", "cached": False}
            info.update(connected=True, **_registered_device(worker, registration))
        if not refresh and "error" not in info:
            info.update(self._cached(worker, registration))
        info.setdefault("cached", False)
        info.setdefault("readiness", "ready" if info["available"] else "unavailable")
        return info

    def _discovery_trust(self) -> str:
        current = inventory_digest(self._root, unified=self._unified)
        if current != self._discovery_digest:
            raise ValueError("Target inventory changed")
        return current if self.registered else trust_digest(self._root)

    async def describe(
        self,
        owner: str,
        *,
        target: str | None = None,
        environment: str | None = None,
        cursor: int | None = None,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Read live registrations and cached reports. Operators may refresh a full inventory."""
        try:
            if type(refresh) is not bool:
                raise ValueError
            if target is not None:
                if cursor is not None:
                    raise ValueError
                selected = {target: self._select(target, environment)}
            elif environment is not None:
                raise ValueError
            elif cursor is not None:
                if type(cursor) is not int or not 0 <= cursor < len(self._workers):
                    raise ValueError
                selected = dict(list(self._workers.items())[cursor : cursor + TARGET_PAGE_SIZE])
            else:
                selected = self._workers
        except ValueError:
            raise ValidationError("target_rejected", "Invalid target, environment or cursor") from None
        if self._discovery_digest is not None:
            try:
                trust = await asyncio.to_thread(self._discovery_trust)
            except _IO_ERRORS:
                self._runtimes.clear()
                return {
                    key: {**_destination(worker), "readiness": "unavailable", "cached": False,
                          "error": "inventory_changed"}
                    for key, worker in selected.items()
                }
            if not self.registered:
                selected = {key: replace(worker, trust_sha256=trust) for key, worker in selected.items()}
        limit = asyncio.Semaphore(TARGET_PAGE_SIZE)
        locks: dict[str, asyncio.Lock] = {}

        async def describe_one(key: str, worker: Worker) -> dict[str, Any]:
            resource = worker.resource_id if worker.device is not None else key
            async with locks.setdefault(resource, asyncio.Lock()), limit:
                # The legacy v1 tool has no named refresh operation.
                info = await self._available(worker, probe=refresh or not worker.profiles)
                return self._discovery_status(worker, info, refresh=refresh) if worker.profiles else info

        results = await asyncio.gather(*(describe_one(k, w) for k, w in selected.items()))
        return dict(zip(selected, results))

    def _prepare(
        self,
        owner: str,
        interpreter: str,
        arguments: Mapping[str, Any],
    ) -> tuple[Worker, dict[str, Any], dict[str, Path]]:
        target = arguments.get("target")
        if "environment" in arguments and not isinstance(arguments["environment"], str):
            raise ValueError("Invalid environment")
        worker = self._select(target, arguments.get("environment"))
        command = _command(interpreter, arguments)
        inputs, outputs = arguments.get("inputs", {}), arguments.get("artifacts", [])
        if not isinstance(inputs, dict) or not isinstance(outputs, list):
            raise ValueError("Invalid input or output selection")
        _names(list(inputs))
        _names(outputs)
        files = {}
        entries = []
        total = 0
        for name, artifact_id in sorted(inputs.items()):
            path = self.store.resolve(owner, artifact_id)
            size = path.stat().st_size
            total += size
            if total > MAX_BATCH_BYTES:
                raise ValueError("Input batch exceeds target limit")
            entries.append({"name": name, "sha256": artifact_id, "size": size})
            files[name] = path
        manifest = {
            "schema": "khai.target-manifest.v1",
            "target": target,
            "image": worker.image,
            "architecture": worker.architecture,
            "host": worker.host,
            "device": worker.device,
            "trust_sha256": (
                inventory_digest(self._root, unified=self._unified)
                if self.registered else trust_digest(self._root)
            ),
            "inputs": entries,
            "artifacts": sorted(outputs),
            **command,
        }
        if worker.worker_id is not None:
            manifest.update(schema="khai.target-manifest.v2", **_details(worker))
            if worker.device is not None:
                manifest.update(
                    gpu_type=worker.gpu_type, resource_id=worker.resource_id
                )
        if self.registered:
            if manifest["trust_sha256"] != worker.trust_sha256:
                raise ValueError("Target inventory changed")
            del manifest["host"]
            manifest["schema"] = "khai.target-manifest.v3"
            if self.trusted_ws:
                # Keep the execution route ("openshell-target") distinct from the wire protocol.
                manifest["worker_transport"] = "ws"
            else:
                manifest["certificate_sha256"] = worker.certificate_sha256
            if worker.device is not None:
                manifest["gpu_uuid"] = worker.gpu_uuid
        return replace(worker, trust_sha256=manifest["trust_sha256"]), manifest, files

    async def request(
        self,
        owner: str,
        interpreter: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Submit for review without authority to approve, run or change the request."""
        try:
            worker, manifest, _ = await asyncio.to_thread(self._prepare, owner, interpreter, arguments)
            if worker.worker_id is not None:
                status = await self._available(worker, probe=True)
                if not status["available"]:
                    raise ValidationError(
                        "target_rejected", "Target unavailable. Check execution_environments."
                    )
                if worker.device is not None:
                    manifest["expected_gpu"] = _gpu_identity(status["runtime"])
            approval = await asyncio.to_thread(self.store.request, owner, manifest)
        except ValidationError:
            raise
        except _IO_ERRORS:
            raise ValidationError("target_rejected", "Invalid target, command or input artifacts") from None
        return {
            "approval_id": approval,
            "manifest_sha256": digest(manifest),
            "state": "pending",
            "target": manifest["target"],
            "owner": owner,
            **_details(worker),
        }

    async def review_status(self, owner: str, approval_id: str, manifest_sha256: str) -> str:
        """Disclose only the state of the exact review bound to the caller's workflow."""
        try:
            entry = await asyncio.to_thread(self.store.inspect, approval_id)
            if (
                entry["owner"] != owner or digest(entry["manifest"]) != manifest_sha256
                or entry["state"] not in ("pending", "approved", "rejected", "consumed")
            ):
                raise ValueError
            return entry["state"]
        except (KeyError, ValueError, TypeError):
            raise ValidationError("target_rejected", "No matching target review") from None

    async def resolve(self, owner: str, approval_id: str) -> tuple[str, dict[str, Any]]:
        """Resolve a frozen job for a later turn. Execute checks it again at consumption."""
        try:
            entry = await asyncio.to_thread(self.store.inspect, approval_id)
            manifest = entry["manifest"]
            if (
                entry["owner"] != owner
                or entry["state"] != "approved"
                or manifest.get("schema") not in (
                    ("khai.target-manifest.v3",) if self.registered
                    else ("khai.target-manifest.v1", "khai.target-manifest.v2")
                )
            ):
                raise ValueError
            interpreter = manifest["interpreter"]
            payload = "argv" if interpreter == "argv" else "script"
            return interpreter, {
                "approval_id": approval_id,
                "target": manifest["target"],
                "inputs": {item["name"]: item["sha256"] for item in manifest["inputs"]},
                "artifacts": manifest["artifacts"],
                "timeout_seconds": manifest["timeout_seconds"],
                payload: manifest[payload],
                **({"environment": manifest["environment"]} if "environment" in manifest else {}),
            }
        except (KeyError, ValueError, TypeError):
            raise ValidationError("target_rejected", "No matching approved target job") from None

    async def execute(
        self,
        owner: str,
        interpreter: str,
        arguments: Mapping[str, Any],
        progress: Callable[[dict[str, Any]], None],
        stop: asyncio.Event,
    ) -> dict[str, Any]:
        """Consume approval once. A lost connection keeps the durable attempt blocked."""
        approval = arguments.get("approval_id")
        if not isinstance(approval, str) or not re.fullmatch("[a-f0-9]{32}", approval):
            raise ValidationError("target_rejected", "A human approval is required")
        try:
            worker, manifest, files = await asyncio.to_thread(self._prepare, owner, interpreter, arguments)
            if "resource_id" in manifest:
                # Only the previous, privately saved probe may supply the expected identity.
                review = await asyncio.to_thread(self.store.inspect, approval)
                expected = review["manifest"].get("expected_gpu")
                if review["owner"] != owner or not valid_gpu_identity(expected):
                    raise ValueError("Invalid GPU approval")
                manifest["expected_gpu"] = expected
            if stop.is_set():
                return {"cleanup": "confirmed", "stopped": "cancelled", "exit_code": None}
            expected_registration = self._registration(worker) if self.registered else None
            with _device_guard(worker):
                job = await asyncio.to_thread(self.store.begin, owner, manifest, approval)
        except (KhaiError, *_IO_ERRORS):
            raise ValidationError(
                "target_rejected",
                "Check the target, artifacts, exact unused approval and outstanding jobs",
            ) from None
        start = time.monotonic()
        result = {
            "job_id": job,
            **({"target": manifest["target"], **_details(worker)} if worker.worker_id is not None else {}),
            "manifest_sha256": digest(manifest),
            "cleanup": "confirmed",
            "exit_code": None,
        }
        try:
            progress({"job_id": job, "state": "preflight"})
            result["cleanup"] = "uncertain"
            if self.registered:
                status = await self._probe(worker, stop, job, expected=expected_registration)
            else:
                status = await self._probe(worker, stop, job)
            result["cleanup"] = status["cleanup"]
            if stop.is_set():
                result["stopped"] = "cancelled"
            elif not status["available"]:
                result["error"] = status["error"]
            elif "expected_gpu" in manifest and _gpu_identity(status["runtime"]) != manifest["expected_gpu"]:
                result["error"] = "gpu_identity_mismatch"
            else:
                result["runtime"] = status["runtime"]
                message = _message(
                    worker,
                    job,
                    **{
                        k: manifest[k]
                        for k in (
                            "interpreter",
                            "script",
                            "argv",
                            "inputs",
                            "artifacts",
                            "timeout_seconds",
                        )
                    },
                )
                if "expected_gpu" in manifest:
                    message.update(schema=GPU_WIRE_SCHEMA, expected_gpu=manifest["expected_gpu"])
                progress({"job_id": job, "state": "running"})
                with tempfile.TemporaryDirectory(dir=self._root) as staging:
                    result["cleanup"] = "uncertain"
                    response = await self._transfer(
                        worker, message, files, Path(staging), stop, expected_registration,
                    )
                    batch = {
                        entry["name"]: Path(staging) / entry["name"] for entry in response.pop("artifacts")
                    }
                    result.update(response)
                    if batch:
                        result["artifacts"] = await asyncio.to_thread(self.store.publish, owner, batch)
        except _IO_ERRORS:
            if result["cleanup"] == "uncertain":
                result["error"] = "unconfirmed_worker_result"
            elif result.get("exit_code") == 0:
                result["artifact_error"] = "publication_failed"
            else:
                result["error"] = "target_unavailable"
        finally:
            result["duration_ms"] = int(1000 * (time.monotonic() - start))
            await asyncio.shield(asyncio.to_thread(self.store.finish, owner, job, result))
        return result
