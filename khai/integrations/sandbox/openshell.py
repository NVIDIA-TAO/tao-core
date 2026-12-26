# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agents' scripts in NVIDIA OpenShell sandboxes, through the OpenShell Python SDK (``openshell``).

The SDK is optional: the extra ``khai[sandbox]``, for Python 3.11 or later. It is pinned to one version,
because each sandbox's spec is made of types that are private to it (``openshell._proto``).

For a gateway on the host, not itself in a sandbox. Each owner gets one sandbox, created from the
settings' image on its first script and kept for the next ones, so files in ``/sandbox`` (its
working folder) and ``/tmp`` persist. A sandbox has no network; it reads the system folders and the
``read_only`` folders (bind-mounted at their own paths) and writes only ``/sandbox``, ``/tmp``,
``/dev/shm`` and the ``writable`` folders. Each sandbox carries the label ``app=khai-exec``, its site and
its gateway's id: ``reap`` deletes those an earlier gateway of the site left, ``close`` those this one
created.

What is ``closed`` changes while a sandbox lives, and its mounts do not. So in the sandbox too, each script
is started by the launcher ``confine.py``, which closes what is closed at that moment and leaves the script
the folders above. The sandbox's image runs the launcher with its own Python.

A script runs with its source on stdin, tagged with a run id. OpenShell stops waiting at the
timeout but leaves the script running, so a script that times out, prints more than
``MAX_OUTPUT_BYTES`` (the SDK keeps all it reads in memory) or whose tool call is cancelled is
killed: every process of its process group, one by one (the sandbox refuses a group signal). Only
the start and end of each output stream (``HEAD_BYTES``, ``TAIL_BYTES``) are returned.

The SDK is synchronous: its calls run in threads, through one client, and scripts in threads of
their own (``MAX_RUNNING``), so a long script holds none of the threads the rest of the gateway
uses. The client finds the active OpenShell gateway, its endpoint and mTLS bundle, in
``~/.config/openshell`` on first use.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import importlib.util
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import INTERPRETERS
from khai.integrations.sandbox import confine

_LOGGER = logging.getLogger(__name__)

LABELS = {"app": "khai-exec"}
WORKSPACE = "default"
WORKDIR = "/sandbox"
TIMEOUT_EXIT_CODE = 124  # what OpenShell reports when a command passes its timeout
HEAD_BYTES = TAIL_BYTES = 4096  # of each output stream
MAX_SCRIPT_BYTES = 512 * 1024  # an exec request, stdin included, must stay under about 1 MiB
MAX_OUTPUT_BYTES = 16 * 1024 * 1024  # a script that prints more is stopped
MAX_RUNNING = 16  # scripts at a time; more wait for one to end
SYSTEM_READ_ONLY = ("/bin", "/usr", "/lib", "/proc", "/dev/urandom", "/etc", "/var/log")
READ_WRITE = ("/tmp", "/dev/null", "/dev/shm")
COMMANDS = {"bash": ("bash", "-s", "--"), "python": ("python3", "-")}
# Kill every process of the run's process group: its leader is the process whose command line is
# the run's (`$1`), or still the launcher's with the run's behind it, and its children keep that group.
# One by one, twice: a group signal is refused.
KILL_RUN = r"""want="$1 "; leader=
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' <"$p/cmdline" 2>/dev/null) || continue
  case $c in "$want"|*" -- $want") ;; *) continue ;; esac
  s=$(cat "$p/stat" 2>/dev/null) || continue; set -- ${s##*) }; [ "$3" = "${p#/proc/}" ] && leader=$3
done
[ -n "$leader" ] || exit 0
for pass in 1 2; do
  v=; for p in /proc/[0-9]*; do
    s=$(cat "$p/stat" 2>/dev/null) || continue; set -- ${s##*) }; [ "$3" = "$leader" ] && v="$v ${p#/proc/}"
  done
  [ -n "$v" ] && kill -KILL $v 2>/dev/null
done
exit 0"""


@dataclass(frozen=True)
class OpenShellSandboxSettings:
    """``image`` must have bash and python3 and a working directory the sandbox user can use (an
    unset or ``/`` WORKDIR, not a root-owned folder); ``read_only`` are absolute host folders; ``closed``
    gives the absolute host folders and files in those that scripts may only list, asked for each script;
    ``writable`` are absolute host folders bind-mounted read-write at their own paths; ``site`` names what
    the gateway serves (letters and digits), since several sites may share the machine's OpenShell."""

    image: str = "python:3.12-slim-bookworm"
    read_only: tuple[str, ...] = ()
    closed: Callable[[], Sequence[str]] = tuple
    writable: tuple[str, ...] = ()
    site: str = ""
    cpu: str = "2"
    memory: str = "4Gi"
    ready_timeout_seconds: float = 300.0


class OpenShellSandbox:
    """The ``CodeSandbox`` of a gateway on the host: one OpenShell sandbox per owner."""

    def __init__(
        self, settings: OpenShellSandboxSettings, client_factory: Callable[[], Any] | None = None
    ) -> None:
        self._settings = settings
        self.writable = settings.writable
        self._client_factory = client_factory
        self._client: Any = None
        self._client_lock = threading.Lock()
        self._names: dict[str, str] = {}  # owner -> sandbox name
        self._locks: dict[str, asyncio.Lock] = {}
        self._labels = {**LABELS, "site": settings.site}
        self._gateway = uuid.uuid4().hex[:12]  # labels this gateway's sandboxes, which reap keeps
        self._executor = ThreadPoolExecutor(MAX_RUNNING, thread_name_prefix="khai-exec")

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int
    ) -> Mapping[str, Any]:
        if interpreter not in INTERPRETERS:
            raise ValidationError("invalid_interpreter", f"No interpreter is named {interpreter!r}")
        source = script.encode()
        if len(source) > MAX_SCRIPT_BYTES:
            raise ValidationError(
                "script_too_large", f"A script is at most {MAX_SCRIPT_BYTES} bytes; write a long one in parts"
            )
        name = await self._sandbox(owner)
        command = [*COMMANDS[interpreter], uuid.uuid4().hex[:12]]
        argv = [*await asyncio.to_thread(self._narrowing), *command]
        started = time.monotonic()
        loop = asyncio.get_running_loop()
        try:
            code, stdout, stderr, truncated = await loop.run_in_executor(
                self._executor, self._stream, name, argv, source, timeout_seconds
            )
        except asyncio.CancelledError:
            threading.Thread(target=self._kill, args=(name, command), daemon=True).start()
            raise
        except Exception as error:
            self._names.pop(owner, None)  # the next script gets a new sandbox
            threading.Thread(target=self._delete, args=(name,), daemon=True).start()
            raise ProviderError(
                "sandbox_failed", f"The sandbox could not run the script, and was reset: {_describe(error)}"
            ) from None
        stopped = None
        if code is None:
            stopped = "output_limit"
        elif code == TIMEOUT_EXIT_CODE and time.monotonic() - started >= timeout_seconds:
            stopped = "timeout"
        if stopped:
            await asyncio.to_thread(self._kill, name, command)
        return {
            "exit_code": code,
            "stopped": stopped,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": truncated,
        }

    async def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        names, self._names = list(self._names.values()), {}
        await asyncio.gather(*(asyncio.to_thread(self._delete, name) for name in names))
        if self._client is not None:
            await asyncio.to_thread(self._client.close)
            self._client = None

    def reap(self) -> int:
        """Delete the sandboxes that an earlier gateway of this site left; how many."""
        selector = ",".join(f"{key}={value}" for key, value in self._labels.items())
        names = [
            ref.name
            for ref in self._connect().list_all(workspace=WORKSPACE, label_selector=selector)
            if ref.labels.get("gateway") != self._gateway
        ]
        for name in names:
            self._delete(name)
        return len(names)

    async def _sandbox(self, owner: str) -> str:
        async with self._locks.setdefault(owner, asyncio.Lock()):
            if owner not in self._names:
                self._names[owner] = await asyncio.to_thread(self._create, owner)
            return self._names[owner]

    def _narrowing(self) -> list[str]:
        """What starts a script's command in the sandbox: the launcher, with the folders of the sandbox and
        what is closed in them now."""
        settings = self._settings
        rules = {
            "read": [*SYSTEM_READ_ONLY, *settings.read_only],
            "closed": self._closed(),
            "write": [WORKDIR, *READ_WRITE, *settings.writable],
            "memory_bytes": None,  # the sandbox has a limit of its own
        }
        return ["python3", "-I", "-c", _launcher(), json.dumps(rules), "--"]

    def _closed(self) -> list[str]:
        """What is closed now, by its paths in the sandbox. Those are the paths of the mounted folders: a link
        of this machine that leads into one is not there, so what it leads to is named as well."""
        mounted = [Path(path) for path in (*self._settings.read_only, *self._settings.writable)]
        closed = set()
        for path in self._settings.closed():
            target = Path(path).resolve()
            closed.add(str(path))
            closed.update(
                str(folder / target.relative_to(folder.resolve()))
                for folder in mounted
                if target.is_relative_to(folder.resolve())
            )
        return sorted(closed)

    def _connect(self) -> Any:
        with self._client_lock:
            if self._client is None:
                try:
                    self._client = (self._client_factory or _active_gateway)()
                except Exception as error:
                    raise ProviderError(
                        "sandbox_unavailable", f"No OpenShell gateway was found: {_describe(error)}"
                    ) from None
            return self._client

    def _create(self, owner: str) -> str:
        client = self._connect()
        name = f"khai-exec-{uuid.uuid4().hex[:8]}"  # OpenShell refuses a name over 19 characters
        owner_hash = hashlib.sha256(owner.encode()).hexdigest()[:16]
        labels = {**self._labels, "gateway": self._gateway, "owner": owner_hash}
        try:
            client.create(workspace=WORKSPACE, name=name, labels=labels, spec=self._spec())
            client.wait_ready(name, workspace=WORKSPACE, timeout_seconds=self._settings.ready_timeout_seconds)
        except Exception as error:
            reason = self._conditions(name)
            self._delete(name)
            raise ProviderError(
                "sandbox_unavailable", f"No sandbox could be started: {_describe(error)}{reason}"
            ) from None
        _LOGGER.info("Sandbox %s started from %s", name, self._settings.image)
        return name

    def _spec(self) -> Any:
        from openshell._proto import openshell_pb2, sandbox_pb2

        settings = self._settings
        policy = sandbox_pb2.SandboxPolicy(
            version=1,
            filesystem=sandbox_pb2.FilesystemPolicy(
                include_workdir=True,
                read_only=[*SYSTEM_READ_ONLY, *settings.read_only],
                read_write=[*READ_WRITE, *settings.writable],
            ),
            landlock=sandbox_pb2.LandlockPolicy(compatibility="best_effort"),
        )  # no network policy: no egress
        template = openshell_pb2.SandboxTemplate(image=settings.image)
        spec = openshell_pb2.SandboxSpec(template=template, policy=policy)
        spec.template.resources.update({"limits": {"cpu": settings.cpu, "memory": settings.memory}})
        if settings.read_only or settings.writable:
            mounts = [
                {"type": "bind", "source": path, "target": path, "read_only": read_only}
                for paths, read_only in ((settings.read_only, True), (settings.writable, False))
                for path in paths
            ]
            spec.template.driver_config.update({"docker": {"mounts": mounts}})
        return spec

    def _stream(
        self, name: str, argv: list[str], source: bytes, timeout_seconds: int
    ) -> tuple[int | None, str, str, bool]:
        """The script's exit code, or None when it printed more than ``MAX_OUTPUT_BYTES`` and
        reading stopped (the script still runs), then the start and end of stdout and stderr and
        whether bytes were left out between them."""
        streams = {"stdout": OutputCapture(), "stderr": OutputCapture()}
        code, received = None, 0
        items = self._connect().exec_stream(
            name, argv, workspace=WORKSPACE, stdin=source, timeout_seconds=timeout_seconds,
            no_login_shell=True, workdir=WORKDIR, env={"PYTHONUNBUFFERED": "1"},
        )
        try:
            for item in items:
                if hasattr(item, "exit_code"):  # the ExecResult, last
                    code = item.exit_code
                    break
                data = bytes(item.data)  # an ExecChunk
                streams.get(item.stream, streams["stderr"]).add(data)
                received += len(data)
                if received > MAX_OUTPUT_BYTES:
                    break
        finally:
            items.close()  # ends the call if reading stopped early
        if code is None and received <= MAX_OUTPUT_BYTES:
            raise ProviderError("sandbox_failed", "The script's exit code was not reported")
        stdout, stderr = streams["stdout"], streams["stderr"]
        truncated = code is None or bool(stdout.omitted or stderr.omitted)
        return code, stdout.text(), stderr.text(), truncated

    def _kill(self, name: str, command: list[str]) -> None:
        try:
            self._connect().exec(
                name, ["bash", "-c", KILL_RUN, "kill_run", " ".join(command)],
                workspace=WORKSPACE, timeout_seconds=15, no_login_shell=True,
            )
        except Exception as error:  # the sandbox may be gone; close or reap deletes it
            _LOGGER.warning("Could not stop a script in sandbox %s: %s", name, _describe(error))

    def _delete(self, name: str) -> None:
        try:
            self._connect().delete(name, workspace=WORKSPACE, allow_missing=True)
        except Exception as error:
            _LOGGER.warning("Could not delete sandbox %s: %s", name, _describe(error))

    def _conditions(self, name: str) -> str:
        try:
            sandbox = self._connect().get(name, workspace=WORKSPACE)
        except Exception:
            return ""
        reasons = [f"{c.reason}: {c.message}" for c in sandbox.status.conditions if c.reason or c.message]
        return f" ({'; '.join(reasons)})" if reasons else ""


class OutputCapture:
    """The first ``HEAD_BYTES`` and last ``TAIL_BYTES`` of a stream, and how many bytes between."""

    def __init__(self) -> None:
        self.head, self.tail, self.omitted = bytearray(), bytearray(), 0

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
        middle = f"\n[... {self.omitted} bytes left out ...]\n" if self.omitted else ""
        return self.head.decode("utf-8", "replace") + middle + self.tail.decode("utf-8", "replace")


def missing() -> str | None:
    """What this machine lacks to make OpenShell sandboxes: the SDK, or an OpenShell gateway that is
    registered here. None when it has both; whether the gateway answers is not asked."""
    if importlib.util.find_spec("openshell") is None:
        return "the OpenShell SDK is not installed (khai[sandbox], with Python 3.11 or later)"
    try:
        _active_gateway().close()
    except Exception as error:
        return f"no OpenShell gateway was found: {_describe(error)}"
    return None


def _active_gateway() -> Any:
    """A client of the machine's active OpenShell gateway. It connects with its first call."""
    from openshell import SandboxClient

    return SandboxClient.from_active_cluster()


@functools.cache
def _launcher() -> str:
    """The source of ``confine.py``: a sandbox does not have the file."""
    return Path(confine.__file__).read_text()


def _describe(error: Exception) -> str:
    details = getattr(error, "details", None)
    text = details() if callable(details) else str(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__
