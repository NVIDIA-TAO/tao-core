# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agents' scripts in NVIDIA OpenShell sandboxes, through the OpenShell Python SDK (``openshell``).

The SDK is optional: the extra ``khai[sandbox]``, for Python 3.11 or later. It is pinned to one version,
because each sandbox's spec is made of types that are private to it (``openshell._proto``).

For a gateway on the host, not itself in a sandbox, and for a worker
(``khai.integrations.compute.workers.sandboxes``), whose sandboxes can have GPUs. Each owner gets one
sandbox, created from the settings' image on its first script and kept for the next ones, so files in
``/sandbox`` (its working folder) and ``/tmp`` persist. A sandbox has no network; it reads the system
folders, the ``read_only`` folders (bind-mounted at their own paths) and the ``mounts``, and writes only
``/sandbox``, ``/tmp``, ``/dev/shm`` and the ``writable`` folders. Each sandbox carries the label
``app=khai-exec``, its site and its gateway's id: ``reap`` deletes those an earlier gateway of the site left,
``close`` those this one created. ``private`` gives a sandbox for one piece of work, with folders of its own.

What is ``closed`` changes while a sandbox lives, and its mounts do not. So in the sandbox too, each script
is started by the launcher ``confine.py``, which closes what is closed at that moment and leaves the script
the folders above. The sandbox's image runs the launcher with its own Python.

A script runs with its source on stdin, tagged with a run id. OpenShell stops waiting at the
timeout but leaves the script running, so a script that times out, prints more than
``MAX_OUTPUT_BYTES`` (the SDK keeps all it reads in memory) or whose tool call is cancelled is
stopped by a second command in its sandbox. That asks the launcher to end the script with all that it has
started, and then kills what is left of its process group, one by one (the sandbox refuses a group signal).
Only the start and end of each output stream (``HEAD_BYTES``, ``TAIL_BYTES``) are returned. ``read`` gets a
file out of a sandbox with a script that prints it.

Scripts run as the gateway's own user, which OpenShell takes as a number: the gateway keeps many of its files
for itself alone. OpenShell runs nothing as root, so for a gateway of root the image says who the user is.

A sandbox has only the GPUs that the settings name. To let a script use them, the launcher also leaves it
``/dev``, where OpenShell puts nothing else that matters, and ``/proc``, where CUDA names its threads. What a
script may do there OpenShell's own policy still limits.

The SDK is synchronous: its calls run in threads, through one client, and scripts and new sandboxes in threads
of their own (``MAX_RUNNING``), so a long script holds none of the threads the rest of the gateway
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
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.jobs import BindMount
from khai.core.contracts.sandboxes import INTERPRETERS
from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import (
    MAX_READ_BYTES,
    MAX_SESSION_OUTPUT_BYTES,
    MAX_SESSION_SCRIPT_BYTES,
    closed_in,
)
from khai.integrations.sandbox import confine

if TYPE_CHECKING:
    from khai.integrations.sandbox.session import OpenShellSandboxSettings as SessionSettings
    from khai.integrations.storage.local_datasets import DirectoryRef

_LOGGER = logging.getLogger(__name__)

LABELS = {"app": "khai-exec"}
WORKSPACE = "default"
WORKDIR = "/sandbox"
TIMEOUT_EXIT_CODE = 124  # what OpenShell reports when a command passes its timeout
HEAD_BYTES = TAIL_BYTES = 4096  # of each output stream
MAX_SCRIPT_BYTES = MAX_SESSION_SCRIPT_BYTES  # an exec request, stdin included, must stay under about 1 MiB
MAX_OUTPUT_BYTES = MAX_SESSION_OUTPUT_BYTES  # a script that prints more is stopped
MAX_RUNNING = 16  # scripts at a time; more wait for one to end
READ_SECONDS = 60  # for one part of a file
CLOSE_SECONDS = 35.0  # how long ``close`` waits for a sandbox being made: one call of the SDK takes up to 30
SYSTEM_READ_ONLY = ("/bin", "/usr", "/lib", "/opt", "/proc", "/dev/urandom", "/etc", "/var/log")
SESSION_READ_ONLY = (
    "/bin", "/usr", "/lib", "/lib64", "/proc", "/dev/urandom", "/dev/random", "/dev/zero", "/etc",
    "/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/pids.max",
)
READ_WRITE = ("/tmp", "/dev/null", "/dev/shm")
CUDA_WRITE = ("/dev", "/proc")  # what CUDA cannot start without, for a script in a sandbox with GPUs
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


# Print one part of a file, behind a line that sets PATH, OFFSET and SIZE.
READ_FILE = """
import os, stat, sys
try:
    if not stat.S_ISREG(os.stat(PATH).st_mode):
        sys.exit("It is not a file")
    with open(PATH, "rb") as file:
        file.seek(OFFSET)
        while SIZE and (data := file.read(min(SIZE, 1 << 20))):
            sys.stdout.buffer.write(data)
            SIZE -= len(data)
except OSError as error:
    sys.exit(error.strerror or str(error))
"""
# End a run (`$1`: its command): ask its launcher, whose command line ends with it, and give it two seconds.
# Then kill what is left of its process group, which the launcher leads: one by one, twice, since a group
# signal is refused.
KILL_RUN = r"""want="$1 "; leader=
for p in /proc/[0-9]*; do
  c=$(tr '\0' ' ' <"$p/cmdline" 2>/dev/null) || continue
  case $c in *" -- $want") ;; *) continue ;; esac
  s=$(cat "$p/stat" 2>/dev/null) || continue; set -- ${s##*) }; [ "$3" = "${p#/proc/}" ] && leader=$3
done
[ -n "$leader" ] || exit 0
kill -TERM "$leader" 2>/dev/null
for wait in 1 2 3 4 5 6 7 8 9 10; do
  s=$(cat "/proc/$leader/stat" 2>/dev/null); s=${s##*) }; case $s in ""|Z*) break ;; esac; sleep 0.2
done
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
    ``writable`` are absolute host folders bind-mounted read-write at their own paths; ``mounts`` are host
    folders and files with paths of their own in the sandbox, all of them only to read; ``gpus`` are the
    numbers of the GPUs that it gets (``nvidia-smi``'s); ``user`` is who runs the scripts, a user and a group
    number, by default this process's; ``site`` names what the gateway serves (letters and digits), since
    several sites may share the machine's OpenShell."""

    image: str = "python:3.12-slim-bookworm"
    read_only: tuple[str, ...] = ()
    closed: Callable[[], Sequence[str]] = tuple
    writable: tuple[str, ...] = ()
    mounts: tuple[BindMount, ...] = ()
    gpus: tuple[str, ...] = ()
    user: tuple[int, int] | None = None
    site: str = ""
    cpu: str = "2"
    memory: str = "4Gi"
    ready_timeout_seconds: float = 300.0


def sandbox_spec(
    settings: OpenShellSandboxSettings | SessionSettings, inputs: tuple[DirectoryRef, ...] = (),
) -> Any:
    """Build a CPU, GPU or leased session request without importing the host session provider."""
    from openshell._proto import openshell_pb2, sandbox_pb2

    read_only_paths = (*settings.read_only, *(path for path, _, _ in inputs))
    policy = sandbox_pb2.SandboxPolicy(
        version=1,
        filesystem=sandbox_pb2.FilesystemPolicy(
            include_workdir=True,
            read_only=[*SESSION_READ_ONLY, *read_only_paths],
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


class OpenShellSandbox:
    """The ``CodeSandbox`` of a gateway on the host: one OpenShell sandbox per owner. ``gateway`` labels its
    sandboxes, which ``reap`` keeps; a new one by default."""

    def __init__(
        self,
        settings: OpenShellSandboxSettings,
        client_factory: Callable[[], Any] | None = None,
        gateway: str | None = None,
    ) -> None:
        self._settings = settings
        self.writable = settings.writable
        self._client_factory = client_factory
        self._client: Any = None
        self._client_lock = threading.Lock()
        # owner -> what makes its sandbox and then holds the name. It goes on when the script is cancelled.
        self._makers: dict[str, Future[str]] = {}
        self._names: set[str] = set()  # every sandbox that was asked for and is not deleted
        self._ending = False
        self._labels = {**LABELS, "site": settings.site}
        self._gateway = gateway or uuid.uuid4().hex[:12]
        self._executor = ThreadPoolExecutor(MAX_RUNNING, thread_name_prefix="khai-exec")

    async def run(
        self, owner: str, interpreter: str, script: str, timeout_seconds: int, closed: Sequence[str] = ()
    ) -> Mapping[str, Any]:
        """``closed``: what else this script may only list, by its path in the sandbox."""
        source = script_source(interpreter, script)
        streams = OutputCapture(), OutputCapture()
        code, stopped = await self._execute(owner, interpreter, source, timeout_seconds, closed, *streams)
        return script_result(code, stopped, *streams)

    async def read(
        self, owner: str, path: str, offset: int, size: int, closed: Sequence[str] = ()
    ) -> bytes:
        """``closed``: as for ``run``."""
        data, errors = WholeOutput(), OutputCapture()
        source = reading_source(path, offset, size)
        code, stopped = await self._execute(owner, "python", source, READ_SECONDS, closed, data, errors)
        return read_result(path, code, stopped, data, errors)

    def private(self, read_only: Sequence[str]) -> OpenShellSandbox:
        settings = replace(self._settings, read_only=tuple(read_only), writable=())
        return OpenShellSandbox(settings, self._client_factory, self._gateway)

    async def _execute(
        self,
        owner: str,
        interpreter: str,
        source: bytes,
        timeout_seconds: int,
        closed: Sequence[str],
        stdout: OutputCapture | WholeOutput,
        stderr: OutputCapture,
    ) -> tuple[int | None, str | None]:
        """Run one script in ``owner``'s sandbox. Its exit code, and why it was stopped."""
        maker, name = await self._sandbox(owner)
        command = [*COMMANDS[interpreter], uuid.uuid4().hex[:12]]
        argv = [*await asyncio.to_thread(self._narrowing, closed), *command]
        started = time.monotonic()
        loop = asyncio.get_running_loop()
        try:
            code = await loop.run_in_executor(
                self._executor, self._stream, name, argv, source, timeout_seconds, stdout, stderr
            )
        except asyncio.CancelledError:
            threading.Thread(target=self._kill, args=(name, command), daemon=True).start()
            raise
        except Exception as error:
            if self._makers.get(owner) is maker:
                del self._makers[owner]  # the next script gets a new sandbox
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
        return code, stopped

    async def close(self) -> None:
        self._ending = True  # who makes a sandbox now deletes it, if OpenShell did not have it yet
        self._executor.shutdown(wait=False, cancel_futures=True)
        await asyncio.gather(*(asyncio.to_thread(self._delete, name) for name in list(self._names)))
        await asyncio.to_thread(wait, list(self._makers.values()), CLOSE_SECONDS)
        if self._client is not None:
            await asyncio.to_thread(self._client.close)
            self._client = None

    def reap(self, owner: str | None = None) -> int:
        """Delete the sandboxes that an earlier gateway of this site left, or those that this one made for
        ``owner``; how many there were. OpenShell takes some time to delete one, and may fail: who must know
        that they are gone asks again until there are none."""
        labels = self._labels if owner is None else self._labels_of(owner)
        selector = ",".join(f"{key}={value}" for key, value in labels.items())
        try:
            listed = self._connect().list_all(workspace=WORKSPACE, label_selector=selector)
        except ProviderError:
            raise
        except Exception as error:
            raise ProviderError(
                "sandbox_unavailable", f"OpenShell does not list its sandboxes: {_describe(error)}"
            ) from None
        names = [ref.name for ref in listed if owner or ref.labels.get("gateway") != self._gateway]
        for name in names:
            self._delete(name)
        return len(names)

    async def _sandbox(self, owner: str) -> tuple[Future[str], str]:
        """What made ``owner``'s sandbox, and its name. Scripts that come together wait for the same one."""
        maker = self._makers.get(owner)
        if maker is None or maker.done() and (maker.cancelled() or maker.exception() is not None):
            maker = self._makers[owner] = self._executor.submit(self._create, owner)
        made = asyncio.wrap_future(maker)
        made.add_done_callback(lambda future: future.cancelled() or future.exception())  # maybe unheard
        return maker, await asyncio.shield(made)

    def _narrowing(self, closed: Sequence[str]) -> list[str]:
        """What starts a script's command in the sandbox: the launcher, with the folders of the sandbox and
        what is closed in them now, ``closed`` as well."""
        settings = self._settings
        rules = {
            "read": [*SYSTEM_READ_ONLY, *settings.read_only, *(mount.target for mount in settings.mounts)],
            "closed": sorted({*self._closed(), *closed}),
            "write": [WORKDIR, *READ_WRITE, *settings.writable, *(CUDA_WRITE if settings.gpus else ())],
            "memory_bytes": None,  # the sandbox has a limit of its own
        }
        return ["python3", "-I", "-c", _launcher(), json.dumps(rules), "--"]

    def _closed(self) -> list[str]:
        """What is closed now, by its paths in the sandbox."""
        folders = [Path(path) for path in (*self._settings.read_only, *self._settings.writable)]
        return closed_in([(folder, folder) for folder in folders], self._settings.closed())

    def _labels_of(self, owner: str) -> dict[str, str]:
        """The labels of ``owner``'s sandboxes; their own name is not to be read there."""
        named = hashlib.sha256(owner.encode()).hexdigest()[:16]
        return {**self._labels, "gateway": self._gateway, "owner": named}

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
        self._names.add(name)
        try:
            client.create(
                workspace=WORKSPACE, name=name, labels=self._labels_of(owner), spec=self._spec()
            )
            self._go_on()
            client.wait_ready(name, workspace=WORKSPACE, timeout_seconds=self._settings.ready_timeout_seconds)
            self._go_on()
        except Exception as error:
            reason = self._conditions(name)
            self._delete(name)
            raise ProviderError(
                "sandbox_unavailable", f"No sandbox could be started: {_describe(error)}{reason}"
            ) from None
        _LOGGER.info("Sandbox %s started from %s", name, self._settings.image)
        return name

    def _go_on(self) -> None:
        if self._ending:
            raise RuntimeError("nobody needs it any more")

    def _spec(self) -> Any:
        from openshell._proto import openshell_pb2, sandbox_pb2

        settings = self._settings
        user, group = settings.user or (os.getuid(), os.getgid())
        policy = sandbox_pb2.SandboxPolicy(
            version=1,
            filesystem=sandbox_pb2.FilesystemPolicy(
                include_workdir=True,
                read_only=[
                    *SYSTEM_READ_ONLY, *settings.read_only, *(mount.target for mount in settings.mounts)
                ],
                read_write=[*READ_WRITE, *settings.writable],
            ),
            process=sandbox_pb2.ProcessPolicy(  # a number of 0 is root: left out, the image decides
                run_as_user=str(user or ""), run_as_group=str(group or "")
            ),
            landlock=sandbox_pb2.LandlockPolicy(compatibility="best_effort"),
        )  # no network policy: no egress
        template = openshell_pb2.SandboxTemplate(image=settings.image)
        spec = openshell_pb2.SandboxSpec(template=template, policy=policy)
        # An image may ask for every GPU of the machine, and Docker may be set up to listen to it.
        spec.environment["NVIDIA_VISIBLE_DEVICES"] = "void"
        spec.template.resources.update({"limits": {"cpu": settings.cpu, "memory": settings.memory}})
        mounted = [
            *((path, path, True) for path in settings.read_only),
            *((path, path, False) for path in settings.writable),
            *((mount.source, mount.target, True) for mount in settings.mounts),
        ]
        docker: dict[str, Any] = {}
        if mounted:
            docker["mounts"] = [
                {"type": "bind", "source": source, "target": target, "read_only": read_only}
                for source, target, read_only in mounted
            ]
        if settings.gpus:
            spec.resource_requirements.gpu.count = len(settings.gpus)
            docker["cdi_devices"] = [f"nvidia.com/gpu={number}" for number in settings.gpus]
        if docker:
            spec.template.driver_config.update({"docker": docker})
        return spec

    def _stream(
        self,
        name: str,
        argv: list[str],
        source: bytes,
        timeout_seconds: int,
        stdout: OutputCapture | WholeOutput,
        stderr: OutputCapture,
    ) -> int | None:
        """The script's exit code, or None when it printed more than ``MAX_OUTPUT_BYTES`` and
        reading stopped (the script still runs). ``stdout`` and ``stderr`` take what it prints."""
        code, received = None, 0
        items = self._connect().exec_stream(
            name, argv, workspace=WORKSPACE, stdin=source, timeout_seconds=timeout_seconds,
            no_login_shell=True, workdir=WORKDIR, env={"PYTHONUNBUFFERED": "1", "HOME": WORKDIR},
        )
        try:
            for item in items:
                if hasattr(item, "exit_code"):  # the ExecResult, last
                    code = item.exit_code
                    break
                data = bytes(item.data)  # an ExecChunk
                (stdout if item.stream == "stdout" else stderr).add(data)
                received += len(data)
                if received > MAX_OUTPUT_BYTES:
                    break
        finally:
            items.close()  # ends the call if reading stopped early
        if code is None and received <= MAX_OUTPUT_BYTES:
            raise ProviderError("sandbox_failed", "The script's exit code was not reported")
        return code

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
        else:
            self._names.discard(name)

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


class WholeOutput:
    """All of a stream."""

    def __init__(self) -> None:
        self.data = bytearray()

    def add(self, data: bytes) -> None:
        self.data += data


def script_source(interpreter: str, script: str) -> bytes:
    """What the interpreter reads of ``script``; ``ValidationError`` when no sandbox can run it."""
    if interpreter not in INTERPRETERS:
        raise ValidationError("invalid_interpreter", f"No interpreter is named {interpreter!r}")
    source = script.encode()
    if len(source) > MAX_SCRIPT_BYTES:
        raise ValidationError(
            "script_too_large", f"A script is at most {MAX_SCRIPT_BYTES} bytes; write a long one in parts"
        )
    return source


def script_result(
    code: int | None, stopped: str | None, stdout: OutputCapture, stderr: OutputCapture
) -> dict[str, Any]:
    """What ``CodeSandbox.run`` returns."""
    return {
        "exit_code": code,
        "stopped": stopped,
        "stdout": stdout.text(),
        "stderr": stderr.text(),
        "truncated": stopped == "output_limit" or bool(stdout.omitted or stderr.omitted),
    }


def reading_source(path: str, offset: int, size: int) -> bytes:
    """The Python script that prints one part of a file."""
    if offset < 0 or not 0 < size <= MAX_READ_BYTES:
        raise ValidationError(
            "invalid_read", f"A part of a file starts at 0 or later and has 1 to {MAX_READ_BYTES} bytes"
        )
    return f"PATH, OFFSET, SIZE = {path!r}, {offset}, {size}{READ_FILE}".encode()


def read_result(
    path: str, code: int | None, stopped: str | None, data: WholeOutput, errors: OutputCapture
) -> bytes:
    """What ``CodeSandbox.read`` returns, or why it has nothing to return."""
    if code == 0 and stopped is None:
        return bytes(data.data)
    said = errors.text().strip()
    if code == 1 and stopped is None:
        raise ValidationError("file_unreadable", f"{path} cannot be read: {said}")
    raise ProviderError("sandbox_failed", f"The sandbox could not read {path}: {stopped or said}")


def missing() -> str | None:
    """What this machine lacks to make OpenShell sandboxes: the SDK, or an OpenShell gateway that is
    registered here. None when it has both; whether the gateway answers is not asked (``silent``)."""
    if importlib.util.find_spec("openshell") is None:
        return "the OpenShell SDK is not installed (khai[sandbox], with Python 3.11 or later)"
    try:
        _active_gateway().close()
    except Exception as error:
        return f"no OpenShell gateway was found: {_describe(error)}"
    return None


def silent(timeout_seconds: float = 5.0) -> str | None:
    """Why the active OpenShell gateway of this machine cannot be used now; None when it answers."""
    try:
        from openshell._proto import openshell_pb2

        client = _active_gateway(timeout=timeout_seconds)
        try:
            status = client.health().status
        finally:
            client.close()
    except Exception as error:
        return f"OpenShell does not answer: {_describe(error)}"
    if status == openshell_pb2.SERVICE_STATUS_UNHEALTHY:
        return "OpenShell does not answer: it says that it is unhealthy"
    return None


def _active_gateway(**options: Any) -> Any:
    """A client of the machine's active OpenShell gateway. It connects with its first call."""
    from openshell import SandboxClient

    return SandboxClient.from_active_cluster(**options)


@functools.cache
def _launcher() -> str:
    """The source of ``confine.py``: a sandbox does not have the file."""
    return Path(confine.__file__).read_text()


def _describe(error: Exception) -> str:
    details = getattr(error, "details", None)
    text = details() if callable(details) else str(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__
