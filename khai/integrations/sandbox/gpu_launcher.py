# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted supervisor for one script in a disposable, isolated GPU Project.

The worker merges both streams of a Job. Capture the child's pipes separately and frame them
as bounded JSON lines. A successful supervisor exit means a result was delivered, even for
a failing script. The host must still verify Project removal to account for all descendants.
Only standard library code runs in the supervisor. The optional GPU imports are in its probe.
"""

from __future__ import annotations

import ctypes
import json
import os
import resource
import selectors
import signal
import stat
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from khai.integrations.storage.local_datasets import DirectoryRef

_SCRATCH = "/sandbox"
_GPU_SCRATCH = "/sandbox/work"
_COMMAND = "/khai-command"
_OUTPUT_LIMIT = 16 * 1024 * 1024
_EDGE = 4096
_FAILED = 125

# Run this fixed program in the image, with the same environment and limits as a real script.
# Only inspect explicitly granted roots and report their indices, never filenames or file contents.
_PROBE = """
import json, os, platform, stat
from importlib import metadata
from pathlib import Path

packages = {}
for name in ("torch", "transformers", "Pillow", "numpy", "safetensors", "sentencepiece"):
    try:
        packages[name] = metadata.version(name)[:64]
    except metadata.PackageNotFoundError:
        packages[name] = None

def readable(path):
    try:
        info = path.lstat()
        return stat.S_ISREG(info.st_mode) and info.st_size > 0 and os.access(path, os.R_OK)
    except OSError:
        return False

weights = ("model.safetensors", "pytorch_model.bin",
           "model.safetensors.index.json", "pytorch_model.bin.index.json")
models = []
for index, path in enumerate(json.loads(os.environ["KHAI_INPUTS_JSON"])):
    root = Path(path)
    if readable(root / "config.json") and any(readable(root / name) for name in weights):
        models.append(index)

gpu_name, memory_bytes, torch_cuda = "", 0, None
try:
    import torch
    if torch.cuda.is_available() and torch.cuda.device_count() == 1:
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        torch_cuda = torch.version.cuda
        device = torch.cuda.get_device_properties(0)
        gpu_name, memory_bytes = device.name[:128], device.total_memory
except (ImportError, OSError, RuntimeError):
    pass
print(json.dumps({"schema": "khai.gpu-probe.v1", "cuda": bool(memory_bytes), "gpu_name": gpu_name,
                  "python_version": platform.python_version(), "torch_cuda_version": torch_cuda,
                  "memory_bytes": memory_bytes, "packages": packages, "model_inputs": models}))
"""


def launcher_argv(
    interpreter: str, inputs: tuple[DirectoryRef, ...], workspace: DirectoryRef,
    command: DirectoryRef, timeout_seconds: int, *, openshell: bool = False,
) -> tuple[str, ...]:
    """Build the Job argv. Source stays in the read-only command mount, outside Job records."""
    settings = {
        "interpreter": interpreter, "inputs": inputs, "timeout": timeout_seconds,
        "workspace": (workspace.device, workspace.inode), "command": (command.device, command.inode),
    }
    if openshell:
        settings["openshell"] = True
    return ("python3", "-I", "-B", "-c", Path(__file__).read_text(encoding="utf-8"), json.dumps(settings))


def _runtime(*, openshell: bool = False) -> None:
    """Check that the worker actually applied the isolated Docker profile before executing code."""
    cgroup = Path("/sys/fs/cgroup")
    cpu, period = map(int, (cgroup / "cpu.max").read_text().split())
    status = dict(s.split(":", 1) for s in Path("/proc/self/status").read_text().splitlines() if ":" in s)
    if not (
        os.geteuid() != 0 and int(status["CapEff"], 16) == 0 and int(status["NoNewPrivs"]) == 1
        and (
            int(status["Seccomp"]) == 2 and not os.access("/usr", os.W_OK)
            if openshell else os.statvfs("/").f_flag & os.ST_RDONLY
        )
        and os.listdir("/sys/class/net") == ["lo"]
        and (not openshell or os.getegid() != 0)
        and 0 < cpu <= 4 * period and 0 < int((cgroup / "memory.max").read_text()) <= 24 * 1024**3
        and 0 < int((cgroup / "pids.max").read_text()) <= 256
    ):
        raise OSError("Missing worker isolation")
    # Block same-UID access to the supervisor's pipes via /proc/<pid>/fd.
    if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0):  # PR_SET_DUMPABLE
        raise OSError("Cannot protect supervisor")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024**2,) * 2)


def _mount(name: str, device: int, inode: int, *, writable: bool = False) -> None:
    path = Path(name)
    if path.anchor != "/" or len(path.parts) < 2 or ".." in path.parts:
        raise ValueError("Invalid mount")
    flags = os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        access = os.R_OK | os.X_OK | (os.W_OK if writable else 0)
        if (
            (info.st_dev, info.st_ino) != (device, inode)
            or bool(os.fstatvfs(fd).f_flag & os.ST_RDONLY) == writable
            or not os.access(".", access, dir_fd=fd)
        ):
            raise OSError("Invalid mount")
    finally:
        os.close(fd)


def _environment(inputs: list[str]) -> dict[str, str]:
    env = {
        "PATH": "/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8", "HOME": "/tmp", "TMPDIR": "/tmp", "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
        "KHAI_INPUTS_JSON": json.dumps(inputs),
    }
    for key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


class _Capture:
    """Count all bytes, retaining only the first and last preview windows."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.size = 0

    def add(self, chunk: bytes) -> None:
        self.size += len(chunk)
        self.data.extend(chunk)
        if len(self.data) > 2 * _EDGE:
            del self.data[_EDGE:-_EDGE]

    def preview(self) -> str:
        data = self.data
        if self.size > len(data):
            marker = f"\n[... {self.size - len(data)} bytes left out ...]\n".encode()
            data = data[:_EDGE] + marker + data[-_EDGE:]
        return data.decode("utf-8", "replace")


def _run(
    argv: list[str], source: int, env: dict[str, str], timeout: int, *, openshell: bool = False,
) -> dict[str, Any]:
    started = time.monotonic()
    next_progress = started
    out, err = _Capture(), _Capture()
    stopped = None
    with subprocess.Popen(
        argv, stdin=source, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, start_new_session=True,
    ) as child, selectors.DefaultSelector() as pipes:
        try:
            pipes.register(child.stdout, selectors.EVENT_READ, out)
            pipes.register(child.stderr, selectors.EVENT_READ, err)
            while True:
                remaining = started + timeout - time.monotonic()
                if remaining <= 0:
                    stopped = "timeout"
                    break
                events = pipes.select(min(0.1, remaining))
                for key, _ in events:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        pipes.unregister(key.fd)
                        continue
                    key.data.add(chunk)
                    if time.monotonic() >= next_progress:
                        print(json.dumps({
                            "schema": "khai.gpu-progress.v1",
                            "output": chunk[-320:].decode("utf-8", "replace"),
                        }), flush=True)
                        next_progress = time.monotonic() + 1
                if out.size + err.size > _OUTPUT_LIMIT:
                    stopped = "output_limit"
                    break
                # Drain buffered output, but don't wait on a background process holding the pipes.
                if not events and os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG):
                    break
        finally:
            # Keep the leader unreaped until the group is stopped, avoiding PID reuse.
            with suppress(ProcessLookupError):
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except PermissionError:
                    if not openshell:
                        raise
                    # OpenShell can deny process-group signals. Stop the leader here.
                    # The controller requires verified sandbox removal for all descendants.
                    child.kill()
            code = child.wait()
    return {
        "schema": "khai.gpu-result.v1", "exit_code": None if stopped else code, "stopped": stopped,
        "stdout": out.preview(), "stderr": err.preview(), "stdout_bytes": out.size, "stderr_bytes": err.size,
        "duration_ms": int((time.monotonic() - started) * 1000),
        "truncated": max(out.size, err.size) > 2 * _EDGE,
    }


def _launch(settings: dict[str, Any]) -> dict[str, Any]:
    scratch = _SCRATCH
    openshell = settings.get("openshell") is True
    if openshell:
        _runtime(openshell=True)
        scratch = _GPU_SCRATCH
    else:
        _runtime()
    _mount(scratch, *settings["workspace"], writable=True)
    _mount(_COMMAND, *settings["command"])
    for directory in settings["inputs"]:
        _mount(*directory)
    os.chdir(scratch)
    os.umask(0o077)
    env = _environment([entry[0] for entry in settings["inputs"]])
    interpreter, timeout = settings["interpreter"], settings["timeout"]
    if type(timeout) is not int or not 1 <= timeout <= 600:
        raise ValueError("Invalid timeout")
    python = [sys.executable, "-I", "-B", "-u"]
    if interpreter == "probe":
        return _run([*python, "-c", _PROBE], subprocess.DEVNULL, env, timeout, openshell=openshell)
    fd = os.open(f"{_COMMAND}/script", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 512 * 1024:
            raise OSError("Invalid source")
        if interpreter == "argv" and openshell:
            with os.fdopen(fd, "rb", closefd=False) as stream:
                argv = json.loads(stream.read(512 * 1024 + 1))
            if (not isinstance(argv, list) or not 1 <= len(argv) <= 1024
                    or any(not isinstance(item, str) or "\0" in item for item in argv)
                    or not argv[0].strip() or sum(len(x.encode()) + 1 for x in argv) > 64 * 1024):
                raise ValueError("Invalid arguments")
            return _run(argv, subprocess.DEVNULL, env, timeout, openshell=openshell)
        argv = {
            "python": [*python, "-"], "bash": ["/bin/bash", "--noprofile", "--norc", "-s", "--"],
        }[interpreter]
        return _run(argv, fd, env, timeout, openshell=openshell)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        print(json.dumps(_launch(json.loads(sys.argv[1]))), flush=True)
    except (KeyError, TypeError, ValueError, OSError, IndexError):
        # Do not include provider diagnostics or input paths in the Job's logs.
        sys.exit(_FAILED)
