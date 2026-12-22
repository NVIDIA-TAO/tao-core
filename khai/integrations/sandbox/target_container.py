# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded Docker CLI supervisor for a single authenticated target-worker invocation."""

import json
import os
import re
import selectors
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from khai.core.contracts.targets import MAX_FILE_BYTES
from khai.integrations.sandbox.gpu_launcher import _OUTPUT_LIMIT, _Capture
from khai.integrations.sandbox.target_launch import _MISMATCH, _READY

_DOCKER = ("docker", "--host", "unix:///var/run/docker.sock")


def _control(*args: str) -> str:
    """Only fixed-size metadata queries. Never forward Docker diagnostics or host paths."""
    result = subprocess.run(
        [*_DOCKER, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        timeout=10, check=True,
    )
    return result.stdout.decode("ascii").strip()


class _UnknownCreate(Exception):
    """Docker may hold a reservation, but we could not verify the exact container ID."""


def _create_id(*args: str) -> str:
    try:
        identity = _control("create", *args)
    except (subprocess.TimeoutExpired, UnicodeError) as error:
        raise _UnknownCreate from error
    if not re.fullmatch("[a-f0-9]{64}", identity):
        raise _UnknownCreate
    return identity


def _create(request: dict[str, Any], root: Path) -> str:
    if os.getuid() == 0 or os.getgid() == 0:
        raise OSError("Worker account must be non-root")
    image, device = request["image"], request["device"]
    if _control("image", "inspect", "--format", "{{json .Config.Volumes}}", image) not in ("null", "{}"):
        raise OSError("Image declares volumes")
    command = root / "command"
    command.mkdir(mode=0o700)
    shutil.copyfile(Path(__file__).with_name("target_launch.py"), command / "launch.py")
    (command / "command.json").write_text(json.dumps({
        "gpu": device is not None, "interpreter": request["interpreter"], "argv": request["argv"],
        "expected_gpu": request.get("expected_gpu"),
    }))
    (command / "script").write_bytes(request["script"].encode())
    # Docker atomically reserves names on create. A stale GPU reservation blocks new jobs until
    # the operator reconciles it. Never remove by name or remove a container another job created.
    name = f"khai-target-gpu-{device}" if device is not None else f"khai-target-cpu-{request['job_id']}"
    gpu = (
        ["--gpus", f"device={device}", "--env", f"NVIDIA_VISIBLE_DEVICES={device}"]
        if device is not None else ["--env", "NVIDIA_VISIBLE_DEVICES=void"]
    )
    return _create_id(
        "--name", name, "--pull=never", "--restart=no", "--no-healthcheck", "--init",
        "--user", f"{os.getuid()}:{os.getgid()}", "--read-only", "--network=none", "--ipc=private",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=256", "--cpus=4",
        "--memory=24g", "--memory-swap=24g", "--shm-size=2g", "--ulimit", "core=0",
        "--ulimit", f"fsize={MAX_FILE_BYTES}", "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m",
        "--log-driver=none", "--workdir=/work",
        "--mount", f"type=bind,src={command},dst=/khai-command,readonly",
        "--mount", f"type=bind,src={root}/inputs,dst=/inputs,readonly",
        "--mount", f"type=bind,src={root}/work,dst=/work",
        *gpu, "--entrypoint=python3", image, "-I", "-B", "/khai-command/launch.py",
    )


def _capture(
    client: subprocess.Popen, channel: int, deadline: float, out: _Capture, err: _Capture,
) -> tuple[str | None, bytes]:
    """Drain both Docker pipes concurrently, retaining only the head and tail of each."""
    prefix = bytearray()
    with selectors.DefaultSelector() as poll:
        poll.register(channel, selectors.EVENT_READ)
        poll.register(client.stdout, selectors.EVENT_READ, out)
        poll.register(client.stderr, selectors.EVENT_READ, err)
        while len(poll.get_map()) > 1 or client.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout", bytes(prefix)
            for key, _ in poll.select(min(remaining, 0.2)):
                if key.fd == channel:
                    return "cancelled", bytes(prefix)  # EOF or extra input ends the lease.
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    poll.unregister(key.fd)
                    continue
                if key.data is out and len(prefix) < len(_READY):
                    need = len(_READY) - len(prefix)
                    prefix.extend(chunk[:need])
                    chunk = chunk[need:]
                key.data.add(chunk)
            if out.size + err.size > _OUTPUT_LIMIT:
                return "output_limit", bytes(prefix)
    return None, bytes(prefix)


def _start(identity: str, channel: int, timeout: int) -> dict[str, Any]:
    out, err = _Capture(), _Capture()
    deadline = time.monotonic() + timeout
    with subprocess.Popen(
        [*_DOCKER, "start", "--attach", identity], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as client:
        try:
            stopped, prefix = _capture(client, channel, deadline, out, err)
        finally:
            if client.poll() is None:
                client.kill()
    if prefix == _MISMATCH:
        return {"error": "gpu_identity_mismatch"}
    ready = prefix == _READY
    output = {
        "stdout": out.preview() if ready else "",
        "stderr": err.preview() if ready else "",
        "stdout_bytes": out.size if ready else 0, "stderr_bytes": err.size if ready else 0,
        "truncated": out.size > len(out.data) or err.size > len(err.data),
    }
    if stopped:
        return {**output, "stopped": stopped, "exit_code": None}
    if not ready:
        return {"error": "target_setup_failed"}
    state = _control("inspect", "--format", "{{.State.Status}} {{.State.ExitCode}}", identity)
    match = re.fullmatch(r"exited ([0-9]+)", state)
    if not match:
        raise OSError("Container did not exit cleanly")
    return {**output, "exit_code": int(match[1])}


def _cancelled(channel: int) -> bool:
    with selectors.DefaultSelector() as poll:
        poll.register(channel, selectors.EVENT_READ)
        return bool(poll.select(0))


def run_container(request: dict[str, Any], root: Path, channel: int) -> dict[str, Any]:
    """Create, supervise and remove exactly one container. A disconnect never implies a clean exit."""
    try:
        if _cancelled(channel):
            return {"stopped": "cancelled", "exit_code": None}
        identity = _create(request, root)
    except _UnknownCreate:
        return {"error": "target_create_unconfirmed", "cleanup": "uncertain"}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"error": "target_create_failed"}
    try:
        if _cancelled(channel):
            result = {"stopped": "cancelled", "exit_code": None}
        else:
            result = _start(identity, channel, request["timeout_seconds"])
    except (OSError, ValueError, subprocess.SubprocessError):
        result = {"error": "target_run_failed"}
    finally:
        try:
            removed = _control("rm", "--force", "--volumes", identity) == identity
        except (OSError, ValueError, subprocess.SubprocessError):
            removed = False
    if not removed:
        return {"error": "target_cleanup_failed", "cleanup": "uncertain"}
    return result
