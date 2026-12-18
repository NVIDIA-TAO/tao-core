# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-managed OpenShell scratch execution using the optional OpenShell SDK.

One private sandbox per owner. The SDK is synchronous, so all RPCs run off the event loop.
Normal exits keep the workspace. On an interrupted stream or an unconfirmed process exit,
discard the entire sandbox and verify deletion before permitting another launch.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
from weakref import WeakValueDictionary

from khai.core.contracts.script_provenance import project_identity
from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import INTERPRETERS
from khai.integrations.sandbox import confine

if TYPE_CHECKING:
    from khai.integrations.storage.local_datasets import DirectoryRef

_T = TypeVar("_T")
_LOGGER = logging.getLogger(__name__)

LABELS = {"app": "khai-exec"}
WORKSPACE = "default"
WORKDIR = "/sandbox"
TIMEOUT_EXIT_CODE = 124
HEAD_BYTES = TAIL_BYTES = 4096
MAX_SCRIPT_BYTES = 512 * 1024
MAX_OUTPUT_BYTES = 16 * 1024 * 1024
MAX_RUNNING = 4
SYSTEM_READ_ONLY = (
    "/bin", "/usr", "/lib", "/lib64", "/proc", "/dev/urandom", "/dev/random", "/dev/zero", "/etc",
    "/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/pids.max",
)
READ_WRITE = ("/tmp", "/dev/null", "/dev/shm")
COMMANDS = {"bash": ("bash", "-s", "--"), "python": ("python3", "-")}

# Executed before any agent script in a new sandbox. The image must actually run unprivileged
# with finite CPU, memory and process ceilings, including any descendants.
PROBE = """\
import os, pathlib, shutil
def limit(name):
    return pathlib.Path('/sys/fs/cgroup', name).read_text().strip()
cpu, period = map(int, limit('cpu.max').split())
if not (
    0 < cpu <= 2 * period
    and 0 < int(limit('memory.max')) <= 4 * 1024**3
    and 0 < int(limit('pids.max')) <= 2048
    and os.getuid() != 0 and os.access('.', os.W_OK) and shutil.which('bash')
):
    raise SystemExit(1)
"""


def _probe(client: Any, name: str, command: list[str], *, input_count: int = 0) -> None:
    """Run a trusted startup check. Never forward SDK stderr or parse agent script output."""
    result = client.exec(
        name, command, workspace=WORKSPACE, workdir=WORKDIR, stdin=b"true\n",
        timeout_seconds=10, no_login_shell=True,
    )
    if result.exit_code == 0:
        return
    if result.exit_code == confine.FAILED:
        for position in range(1, input_count + 1):
            marker = f"{confine.INPUT_PERMISSION_DENIED} {position}"
            if result.stderr in (marker, marker + "\n", marker + "\r\n"):
                raise ProviderError(
                    "sandbox_input_permission_denied",
                    f"The sandbox user cannot access --read-only folder #{position}. "
                    "Check read and execute permissions on the folder and read permissions "
                    "on the files you need. The sandbox may run as a different user.",
                )
    raise ProviderError("sandbox_policy_failed", "The sandbox failed its runtime checks")


@dataclass(frozen=True)
class OpenShellSandboxSettings:
    """Image, explicit mount policy, resource requests and readiness deadline."""

    image: str = "python:3.12-slim-bookworm"
    read_only: tuple[str, ...] = ()
    writable: tuple[str, ...] = ()
    cpu: str = "2"
    memory: str = "4Gi"
    ready_timeout_seconds: float = 60.0
    max_sandboxes: int = 16

    def __post_init__(self) -> None:
        if type(self.max_sandboxes) is not int or self.max_sandboxes < 1:
            raise ValidationError("invalid_config", "max_sandboxes must be a positive integer")


@dataclass
class _Sandbox:
    """A random lookup name and the immutable identity returned by this gateway's create call."""

    name: str
    owner_hash: str
    inputs: tuple[DirectoryRef, ...] = ()
    sandbox_id: str | None = None
    ready: bool = False
    fingerprints: tuple[dict[str, Any], ...] = ()
    work_id: str | None = None


@asynccontextmanager
async def process_slot(
    owner: AbstractAsyncContextManager[_T], slots: asyncio.Semaphore, stop: asyncio.Event | None,
) -> AsyncIterator[tuple[bool, _T | None]]:
    """A queued process can stop immediately, without disturbing the current lease holder."""
    if stop is not None and stop.is_set():
        yield False, None
        return
    async with AsyncExitStack() as leases:
        async def acquire() -> _T:
            resource = await leases.enter_async_context(owner)
            await leases.enter_async_context(slots)
            return resource

        if stop is None:
            yield True, await acquire()
            return
        waiting = asyncio.create_task(acquire())
        signal = asyncio.create_task(stop.wait())
        try:
            await asyncio.wait((waiting, signal), return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiting.cancel()
            signal.cancel()
            await asyncio.gather(waiting, signal, return_exceptions=True)
        if waiting.cancelled() or stop.is_set():
            yield False, None
        else:
            yield True, waiting.result()


class OpenShellSandbox:
    """Run one script at a time per owner. Never delete another gateway's sandboxes."""

    def __init__(
        self, settings: OpenShellSandboxSettings, client_factory: Callable[[], Any] | None = None
    ) -> None:
        self._settings = settings
        self.writable = settings.writable
        self._client_factory = client_factory
        self._client: Any = None
        self._client_lock = threading.Lock()
        self._sandboxes: dict[str, _Sandbox] = {}
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._gateway = uuid.uuid4().hex[:12]
        self._executor = ThreadPoolExecutor(MAX_RUNNING, thread_name_prefix="khai-exec")
        self._running = asyncio.Semaphore(MAX_RUNNING)
        self._active: set[asyncio.Task] = set()
        self._stopping: set[asyncio.Task] = set()
        self._quarantined: set[str] = set()
        self._closed = False

    def preflight(self) -> None:
        """Prove the SDK, gateway, image, confinement and cleanup work in a disposable sandbox."""
        try:
            if self._connect().health().status != 1:  # OpenShell SERVICE_STATUS_HEALTHY
                raise ProviderError("gateway_unavailable", "The OpenShell gateway is unhealthy")
            probe = self._new_sandbox(uuid.uuid4().hex)
            try:
                self._create(probe)
            finally:
                if not self._delete(probe):
                    raise ProviderError("cleanup_uncertain", "Probe sandbox deletion is unconfirmed")
        except Exception as error:
            self._disconnect()
            if isinstance(error, ProviderError):
                raise
            reason = "missing_sandbox_sdk" if isinstance(error, ImportError) else "gateway_unavailable"
            raise ProviderError(reason, "OpenShell preflight failed") from None

    def describe(self, owner: str) -> dict[str, Any]:
        """Identify the configured image and inputs observed when this sandbox was granted."""
        sandbox = self._sandboxes.get(owner) if self.has_inputs(owner) else None
        return {
            "backend": "openshell", "image": self._settings.image,
            "inputs_at_grant": [dict(item) for item in sandbox.fingerprints] if sandbox else [],
            "project_ids": [project_identity(*ref) for ref in sandbox.inputs] if sandbox else [],
            "work_id": sandbox.work_id if sandbox else None,
        }

    def has_inputs(self, owner: str) -> bool:
        """Whether this owner has a live, successfully probed input sandbox."""
        sandbox = self._sandboxes.get(owner)
        return bool(sandbox and sandbox.ready and sandbox.inputs and owner not in self._quarantined)

    async def prepare_inputs(
        self, owner: str, inputs: tuple[DirectoryRef, ...], *, work_id: str | None = None,
    ) -> None:
        """Create and probe a new owner's read-only mounts before the session is made available."""
        if not isinstance(inputs, tuple) or not inputs or any(
            not isinstance(item, tuple) or len(item) != 3 or not isinstance(item[0], str)
            or type(item[1]) is not int or type(item[2]) is not int for item in inputs
        ):
            raise ValidationError("invalid_grant", "Expected at least one input directory")

        from khai.integrations.storage.script_inputs import fingerprint_inputs

        async def prepare() -> None:
            if owner in self._sandboxes:
                raise ValidationError("invalid_grant", "An existing sandbox cannot receive new inputs")
            await asyncio.to_thread(self._check_inputs, inputs)
            cancelled = threading.Event()
            scan = asyncio.create_task(asyncio.to_thread(fingerprint_inputs, inputs, cancelled))
            try:
                fingerprints = await asyncio.shield(scan)
            except asyncio.CancelledError:
                # Hold the owner lease until the reader has closed all host descriptors.
                cancelled.set()
                await asyncio.gather(scan, return_exceptions=True)
                raise
            sandbox = await self._start(owner, inputs)
            sandbox.fingerprints = tuple(fingerprints)
            sandbox.work_id = work_id

        await self._exclusive(owner, prepare, discard_on_cancel=True)

    async def release_inputs(self, owner: str) -> None:
        """Remove this owner's input sandbox, leaving ordinary scratch sandboxes alone."""
        async def release() -> None:
            if self.has_inputs(owner) and not await self._discard(owner):
                raise ProviderError("cleanup_uncertain", "Input sandbox deletion is unconfirmed")

        await self._exclusive(owner, release)

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int
    ) -> Mapping[str, Any]:
        return await self.run_process(owner, interpreter, script, timeout_seconds)

    async def run_process(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int,
        output: Callable[[str, bytes], None] | None = None, stop: asyncio.Event | None = None,
    ) -> Mapping[str, Any]:
        """Stream SDK chunks and verify workspace deletion before reporting a running process stopped."""
        if interpreter not in INTERPRETERS:
            raise ValidationError("invalid_interpreter", f"No interpreter is named {interpreter!r}")
        if type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ValidationError("invalid_timeout", "Script timeout must be a positive integer")
        source = script.encode()
        if len(source) > MAX_SCRIPT_BYTES:
            raise ValidationError("script_too_large", f"A script is at most {MAX_SCRIPT_BYTES} bytes")
        result = await self._exclusive(
            owner, lambda: self._run(owner, interpreter, source, timeout_seconds, output, stop), stop=stop,
        )
        if result is None:
            return {"exit_code": None, "stopped": "cancelled", "cleanup": "confirmed"}
        return result

    async def _exclusive(
        self, owner: str, operation: Callable[[], Coroutine[Any, Any, _T]],
        *, discard_on_cancel: bool = False, stop: asyncio.Event | None = None,
    ) -> _T | None:
        lock = self._locks.setdefault(owner, asyncio.Lock())
        async with process_slot(lock, self._running, stop) as (acquired, _):
            if not acquired:
                return None
            if self._closed:
                raise ProviderError("sandbox_closed", "The gateway is closing")
            if owner in self._quarantined:
                raise ProviderError("sandbox_quarantined", "Sandbox deletion is unconfirmed. Do not retry.")
            task = asyncio.create_task(operation())
            self._active.add(task)
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                self._stop(task)
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except (asyncio.CancelledError, ProviderError, ValidationError):
                        continue  # Keep the owner lease while the SDK completes cleanup.
                # The prepare task may have just completed while the session creator was cancelled.
                if discard_on_cancel and not task.cancelled() and task.exception() is None:
                    await self._discard(owner)
                raise
            finally:
                self._active.discard(task)
                self._stopping.discard(task)

    def _stop(self, task: asyncio.Task) -> None:
        """A second cancellation could interrupt a pending SDK cleanup."""
        if not task.done() and task not in self._stopping:
            self._stopping.add(task)
            task.cancel()

    async def _start(self, owner: str, inputs: tuple[DirectoryRef, ...] = ()) -> _Sandbox:
        if len(self._sandboxes) >= self._settings.max_sandboxes:
            raise ProviderError("sandbox_unavailable", "The gateway's private sandbox limit was reached")
        sandbox = self._sandboxes[owner] = self._new_sandbox(owner, inputs)
        creation = asyncio.create_task(asyncio.to_thread(self._create, sandbox))
        try:
            await asyncio.shield(creation)
        except (asyncio.CancelledError, ProviderError):
            # Cancellation cannot stop a synchronous SDK call already in progress.
            await asyncio.gather(creation, return_exceptions=True)
            if not await self._discard(owner):
                raise ProviderError("cleanup_uncertain", "Sandbox startup cleanup is unconfirmed") from None
            raise
        sandbox.ready = True
        return sandbox

    async def _run(
        self, owner: str, interpreter: str, source: bytes, timeout: int,
        output: Callable[[str, bytes], None] | None, stop: asyncio.Event | None,
    ) -> Mapping[str, Any]:
        if stop is not None and stop.is_set():
            return {"exit_code": None, "stopped": "cancelled", "cleanup": "confirmed"}
        sandbox = self._sandboxes.get(owner) or await self._start(owner)
        # A stop during synchronous startup must not dispatch the script or remove an existing grant.
        if stop is not None and stop.is_set():
            return {"exit_code": None, "stopped": "cancelled", "cleanup": "confirmed"}

        started = time.monotonic()
        stream = asyncio.get_running_loop().run_in_executor(
            self._executor, self._stream, sandbox, interpreter, source, timeout, output
        )
        try:
            if stop is not None:
                signal = asyncio.create_task(stop.wait())
                try:
                    await asyncio.wait((signal, stream), return_when=asyncio.FIRST_COMPLETED)
                finally:
                    signal.cancel()
                    await asyncio.gather(signal, return_exceptions=True)
                if not stream.done():
                    stream.cancel()
            code, stdout, stderr, truncated, out_bytes, err_bytes = await stream
        except asyncio.CancelledError:
            # Cancelling the future cannot terminate an SDK command. Only deletion proves cleanup.
            stream.cancel()
            confirmed = await self._discard(owner)
            if stop is not None and stop.is_set():
                return {
                    "exit_code": None, "stopped": "cancelled", "workspace_reset": confirmed,
                    "cleanup": "confirmed" if confirmed else "uncertain",
                    "duration_ms": int((time.monotonic() - started) * 1000),
                }
            raise
        except Exception as error:
            confirmed = await self._discard(owner)
            if confirmed and isinstance(error, ProviderError) and error.code == "sandbox_unavailable":
                raise  # Source changed before the provider received a script.
            failure = "sandbox_failed" if confirmed else "cleanup_uncertain"
            raise ProviderError(failure, "Script stream lost. Do not repeat this operation.") from None

        stopped = None
        if code is None:
            stopped = "output_limit"
        elif code == TIMEOUT_EXIT_CODE and time.monotonic() - started >= timeout:
            stopped = "timeout"
        elif code == confine.FAILED:
            # The supervisor reserves this status for uncertain termination or launcher failure.
            confirmed = await self._discard(owner)
            failure = "sandbox_failed" if confirmed else "cleanup_uncertain"
            raise ProviderError(failure, "The supervisor could not verify the script outcome")
        confirmed = not stopped or await self._discard(owner)
        return {
            "exit_code": None if stopped else code, "stopped": stopped, "stdout": stdout,
            "stderr": stderr, "truncated": truncated, "workspace_reset": bool(stopped and confirmed),
            "cleanup": "confirmed" if confirmed else "uncertain",
            "duration_ms": int((time.monotonic() - started) * 1000),
            "stdout_bytes": out_bytes, "stderr_bytes": err_bytes,
        }

    async def _discard(self, owner: str) -> bool:
        sandbox = self._sandboxes[owner]
        self._quarantined.add(owner)
        deletion = asyncio.create_task(asyncio.to_thread(self._delete, sandbox))
        try:
            return await asyncio.shield(deletion)
        finally:
            # A stop may race a timeout's normal cleanup. Resolve the original RPC before releasing.
            if await deletion:
                del self._sandboxes[owner]
                self._quarantined.remove(owner)

    async def close(self) -> None:
        """Cancel active calls and clean up only sandboxes this instance created."""
        self._closed = True
        active = tuple(self._active)
        for task in active:
            self._stop(task)
        await asyncio.gather(*active, return_exceptions=True)
        try:
            for owner in list(self._sandboxes):
                async with self._locks.setdefault(owner, asyncio.Lock()):
                    if owner in self._sandboxes:
                        await self._discard(owner)
        finally:
            await asyncio.to_thread(self._disconnect)
        if self._sandboxes:
            raise ProviderError("cleanup_uncertain", "Some OpenShell sandbox deletions remain unconfirmed")

    def _disconnect(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        self._executor.shutdown(wait=True, cancel_futures=True)

    def _connect(self) -> Any:
        with self._client_lock:
            if self._client is None:
                if self._client_factory is None:
                    from openshell import SandboxClient

                    self._client = SandboxClient.from_active_cluster(timeout=10)
                else:
                    self._client = self._client_factory()
            return self._client

    @staticmethod
    def _new_sandbox(owner: str, inputs: tuple[DirectoryRef, ...] = ()) -> _Sandbox:
        return _Sandbox(
            f"khai-exec-{uuid.uuid4().hex[:9]}", hashlib.sha256(owner.encode()).hexdigest()[:16], inputs,
        )

    def _check_inputs(self, inputs: tuple[DirectoryRef, ...]) -> None:
        # Bind sources are interpreted on the Docker host. The SDK has no public endpoint
        # accessor. Fail closed if the connected client's host:port cannot be established.
        try:
            endpoint = getattr(self._connect(), "_endpoint", "")
        except Exception:
            raise ProviderError("gateway_unavailable", "Cannot verify the OpenShell gateway") from None
        host, _, port = endpoint.rpartition(":") if isinstance(endpoint, str) else ("", "", "")
        if (host not in ("localhost", "127.0.0.1", "[::1]", "::1") or not port.isascii()
                or not port.isdecimal() or len(port) > 5 or not 0 < int(port) <= 65535):
            raise ProviderError("sandbox_unavailable", "Input mounts require a local OpenShell gateway")
        reserved = [
            Path(p) for p in (
                *SYSTEM_READ_ONLY, "/dev", "/sys", "/sbin", "/boot", "/run", "/root",
                "/opt/openshell", WORKDIR, *self._settings.writable, *self._settings.read_only,
            )
        ]
        for path, _, _ in inputs:
            folder = Path(path)
            if (folder.anchor != "/" or len(folder.parts) < 3 or ".." in folder.parts
                    or path != str(folder) or not path.isprintable()
                    or any(folder.is_relative_to(p) or p.is_relative_to(folder) for p in reserved)):
                raise ValidationError("invalid_grant", "Unsafe or overlapping input directory")
            reserved.append(folder)
        self._check_sources(inputs)

    @staticmethod
    def _check_sources(inputs: tuple[DirectoryRef, ...]) -> None:
        """Check the pinned host identities again before each launch, even for an existing bind."""
        for path, device, inode in inputs:
            try:
                fd = confine.directory(Path(path))
                try:
                    info = os.fstat(fd)
                finally:
                    os.close(fd)
            except OSError:
                raise ProviderError("sandbox_unavailable", "An input directory is unavailable") from None
            if (info.st_dev, info.st_ino) != (device, inode):
                raise ProviderError("sandbox_unavailable", "An input directory has changed")

    def _check_identity(self, sandbox: _Sandbox) -> None:
        ref = self._connect().get(sandbox.name, workspace=WORKSPACE)
        if (
            not sandbox.sandbox_id or ref.id != sandbox.sandbox_id
            or ref.labels.get("app") != LABELS["app"]
            or ref.labels.get("gateway") != self._gateway
            or ref.labels.get("owner") != sandbox.owner_hash
        ):
            raise ProviderError("sandbox_replaced", "The sandbox identity changed")

    def _create(self, sandbox: _Sandbox) -> None:
        name = sandbox.name
        labels = {**LABELS, "gateway": self._gateway, "owner": sandbox.owner_hash}
        try:
            client = self._connect()
            ref = client.create(
                workspace=WORKSPACE, name=name, labels=labels, spec=self._spec(sandbox.inputs),
            )
            sandbox.sandbox_id = ref.id
            client.wait_ready(name, workspace=WORKSPACE, timeout_seconds=self._settings.ready_timeout_seconds)
            self._check_identity(sandbox)
            _probe(client, name, ["python3", "-I", "-c", PROBE])
            _probe(client, name, self._command("bash", sandbox.inputs), input_count=len(sandbox.inputs))
        except ProviderError:
            raise
        except Exception:
            raise ProviderError("sandbox_unavailable", "The OpenShell sandbox could not be started") from None

    def _command(self, interpreter: str, inputs: tuple[DirectoryRef, ...] = ()) -> list[str]:
        # Only trusted launcher source goes on the command line. The user's script is always stdin.
        rules = {
            "read": [*confine.SYSTEM_READ, *self._settings.read_only],
            "write": [WORKDIR, "/dev/null", *self.writable], "memory_bytes": 4 * 1024**3, "supervise": True,
            "grants": [(*item, False) for item in inputs],
        }
        return [
            "python3", "-I", "-c", Path(confine.__file__).read_text(encoding="utf-8"),
            json.dumps(rules), "--", *COMMANDS[interpreter],
        ]

    def _spec(self, inputs: tuple[DirectoryRef, ...] = ()) -> Any:
        from openshell._proto import openshell_pb2, sandbox_pb2

        settings = self._settings
        read_only_paths = (*settings.read_only, *(path for path, _, _ in inputs))
        policy = sandbox_pb2.SandboxPolicy(
            version=1,
            filesystem=sandbox_pb2.FilesystemPolicy(
                include_workdir=True,
                read_only=[*SYSTEM_READ_ONLY, *read_only_paths],
                read_write=[*READ_WRITE, *settings.writable],
            ),
            landlock=sandbox_pb2.LandlockPolicy(compatibility="best_effort"),
        )  # no network policy: no egress
        template = openshell_pb2.SandboxTemplate(image=settings.image)
        spec = openshell_pb2.SandboxSpec(template=template, policy=policy)
        spec.template.resources.update({"limits": {"cpu": settings.cpu, "memory": settings.memory}})
        if read_only_paths or settings.writable:
            mounts = [
                {"type": "bind", "source": path, "target": path, "read_only": read_only}
                for paths, read_only in ((read_only_paths, True), (settings.writable, False))
                for path in paths
            ]
            spec.template.driver_config.update({"docker": {"mounts": mounts}})
        return spec

    def _stream(
        self, sandbox: _Sandbox, interpreter: str, source: bytes, timeout_seconds: int,
        output: Callable[[str, bytes], None] | None,
    ) -> tuple[int | None, str, str, bool, int, int]:
        """The script's exit code, or None when it printed more than ``MAX_OUTPUT_BYTES`` and
        reading stopped (the script still runs), then the start and end of stdout and stderr and
        whether bytes were left out between them."""
        streams = {"stdout": OutputCapture(), "stderr": OutputCapture()}
        code, received = None, 0
        self._check_identity(sandbox)
        self._check_sources(sandbox.inputs)
        items = self._connect().exec_stream(
            sandbox.name, self._command(interpreter, sandbox.inputs), workspace=WORKSPACE, stdin=source,
            timeout_seconds=timeout_seconds, no_login_shell=True, workdir=WORKDIR,
        )
        try:
            for item in items:
                if hasattr(item, "exit_code"):  # the ExecResult, last
                    code = item.exit_code
                    break
                data = bytes(item.data)  # an ExecChunk
                name = "stdout" if item.stream == "stdout" else "stderr"
                streams[name].add(data)
                received += len(data)
                if received > MAX_OUTPUT_BYTES:
                    break
                if output is not None and data:
                    output(name, data)
        finally:
            items.close()  # ends the call if reading stopped early
        if code is None and received <= MAX_OUTPUT_BYTES:
            raise ProviderError("sandbox_failed", "The script's exit code was not reported")
        stdout, stderr = streams["stdout"], streams["stderr"]
        truncated = code is None or bool(stdout.omitted or stderr.omitted)
        return code, stdout.text(), stderr.text(), truncated, stdout.size, stderr.size

    def _delete(self, sandbox: _Sandbox) -> bool:
        """A deletion acknowledgement alone does not prove that the container stopped."""
        name = sandbox.name
        try:
            client = self._connect()
            self._check_identity(sandbox)
            client.delete(name, workspace=WORKSPACE, allow_missing=True)
            client.wait_deleted(
                name, workspace=WORKSPACE, timeout_seconds=20, expected_sandbox_id=sandbox.sandbox_id,
            )
            return True
        except Exception as error:
            _LOGGER.warning("OpenShell cleanup unconfirmed for %s (%s)", name, type(error).__name__)
            return False


class OutputCapture:
    """The first ``HEAD_BYTES`` and last ``TAIL_BYTES`` of a stream, and how many bytes between."""

    def __init__(self) -> None:
        self.head, self.tail, self.omitted = bytearray(), bytearray(), 0

    @property
    def size(self) -> int:
        """Bytes observed, including the middle of a truncated stream."""
        return len(self.head) + self.omitted + len(self.tail)

    def add(self, data: bytes) -> None:
        room = HEAD_BYTES - len(self.head)
        if room > 0:
            self.head += data[:room]
            data = data[room:]
        self.tail += data
        if len(self.tail) > TAIL_BYTES:
            self.omitted += len(self.tail) - TAIL_BYTES
            del self.tail[:-TAIL_BYTES]

    def text(self) -> str:
        if not self.omitted:
            return (self.head + self.tail).decode("utf-8", "replace")
        middle = f"\n[... {self.omitted} bytes left out ...]\n"
        return self.head.decode("utf-8", "replace") + middle + self.tail.decode("utf-8", "replace")
