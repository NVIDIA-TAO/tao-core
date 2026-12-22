# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SSH transport to a fixed KHAI worker. No submitted text enters an SSH argument."""

import asyncio
import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from khai.core.contracts.targets import (
    MAX_BATCH_BYTES,
    MAX_FILE_BYTES,
    MAX_FILES,
    gpu_resource_id,
    gpu_uuid_resource_id,
    valid_path,
)

_CHUNK = 256 * 1024


@dataclass(frozen=True)
class Worker:
    """A trusted destination with pinned Docker image and optional physical GPU index."""

    host: str
    image: str
    device: int | None
    architecture: str
    root: Path
    worker_id: str | None = None
    gpu_type: str | None = None
    environment: str | None = None
    profiles: tuple[tuple[str, str], ...] = ()
    trust_sha256: str | None = None
    _known_hosts: Path | None = field(default=None, repr=False, compare=False)
    target_id: str | None = None
    certificate_sha256: str | None = None
    gpu_devices: tuple[tuple[str, str], ...] = ()

    @property
    def gpu_uuid(self) -> str | None:
        """Full physical UUID for an enrolled GPU. Legacy routes have no enrollment."""
        if self.target_id is None or self.device is None:
            return None
        return dict(self.gpu_devices)[str(self.device)]

    @property
    def resource_id(self) -> str:
        """Use the same occupancy key for every alias of the selected device."""
        if self.gpu_uuid is not None:
            return gpu_uuid_resource_id(self.gpu_uuid)
        return gpu_resource_id(self.host, self.device)

    def command(self) -> tuple[str, ...]:
        """Use only the configured identity, verified host keys and the installed worker."""
        if self.target_id is not None:
            raise ValueError("Registered targets cannot use SSH")
        known_hosts = self._known_hosts or self.root / "known_hosts"
        return (
            "/usr/bin/ssh",
            "-F",
            "/dev/null",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "IdentityAgent=none",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "GlobalKnownHostsFile=/dev/null",
            "-o",
            f"UserKnownHostsFile={known_hosts}",
            "-o",
            "UpdateHostKeys=no",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=10",
            "-o",
            "ServerAliveCountMax=2",
            "-o",
            "PreferredAuthentications=publickey",
            # Unlike -i, IdentityFile keeps SSH from trying default keys if this key disappears.
            "-o",
            f"IdentityFile={self.root}/identity",
            "--",
            self.host,
            "python3 -I -m khai.integrations.sandbox.target_worker",
        )


def _check_response(response: dict, message: Mapping[str, Any]) -> None:
    if (
        not isinstance(response, dict)
        or response.get("schema") != message["schema"]
        or response.get("job_id") != message["job_id"]
        or response.get("cleanup") not in ("confirmed", "uncertain")
        or response.get("stopped") not in (None, "cancelled", "timeout", "output_limit")
        or (response.get("exit_code") is not None and type(response["exit_code"]) is not int)
        or (response.get("exit_code") is None and not (response.get("stopped") or response.get("error")))
        or any(type(response.get(k, 0)) is not int for k in ("stdout_bytes", "stderr_bytes"))
        or any(not isinstance(response.get(key, ""), str) for key in ("stdout", "stderr"))
        or type(response.get("truncated", False)) is not bool
    ):
        raise ValueError("Invalid worker result")
    files = response.get("artifacts")
    if not isinstance(files, list) or len(files) > MAX_FILES:
        raise ValueError("Invalid artifact batch")
    successful = (
        response.get("exit_code") == 0
        and response["cleanup"] == "confirmed"
        and not response.get("stopped")
        and not response.get("error")
    )
    names = []
    total = 0
    for entry in files:
        if (
            not isinstance(entry, dict)
            or not valid_path(entry.get("name"))
            or type(entry.get("size")) is not int
            or not 0 <= entry["size"] <= MAX_FILE_BYTES
            or not isinstance(entry.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError("Invalid artifact entry")
        names.append(entry["name"])
        total += entry["size"]
    if total > MAX_BATCH_BYTES or names != (sorted(message["artifacts"]) if successful else []):
        raise ValueError("Unexpected artifact batch")


async def _exchange(
    process: asyncio.subprocess.Process,
    message: Mapping[str, Any],
    inputs: dict[str, Path],
    staging: Path,
) -> dict[str, Any]:
    writer, reader = process.stdin, process.stdout
    assert writer is not None and reader is not None
    writer.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
    await writer.drain()
    for name in sorted(inputs):
        with inputs[name].open("rb") as source:
            while chunk := await asyncio.to_thread(source.read, _CHUNK):
                writer.write(chunk)
                await writer.drain()
    # EOF on stdin cancels a running job. Keep the pipe open until the terminal message.
    response = json.loads(await reader.readline())
    _check_response(response, message)
    for item in response["artifacts"]:
        digest = hashlib.sha256()
        remaining = item["size"]
        path = staging / item["name"]
        path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        with path.open("xb") as out:
            while remaining:
                data = await reader.readexactly(min(_CHUNK, remaining))
                digest.update(data)
                await asyncio.to_thread(out.write, data)
                remaining -= len(data)
        if digest.hexdigest() != item["sha256"]:
            raise ValueError("Output checksum mismatch")
    writer.close()
    if await reader.read(1) or await process.wait() != 0:
        raise ValueError("Unconfirmed worker exit")
    # Keep the result interface narrow even if a newer worker sends extra fields.
    result = {
        k: response[k]
        for k in (
            "exit_code",
            "cleanup",
            "stopped",
            "stdout",
            "stderr",
            "truncated",
            "artifacts",
            "stdout_bytes",
            "stderr_bytes",
        )
        if k in response
    }
    if response.get("error"):
        error = response["error"]
        result["error"] = (
            error if isinstance(error, str) and re.fullmatch("[a-z_]{1,64}", error) else "worker_error"
        )
    return result


def _approved_host_keys(worker: Worker) -> bytes:
    """Read and verify the exact bytes to hand to SSH, rejecting links and oversized files."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(worker.root / "known_hosts", flags), "rb") as source:
        info = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or info.st_mode & 0o077
            or not 0 < info.st_size <= 64 * 1024
        ):
            raise ValueError("Insecure target trust set")
        data = source.read(64 * 1024 + 1)
    if len(data) != info.st_size or hashlib.sha256(data).hexdigest() != worker.trust_sha256:
        raise ValueError("Worker trust set changed")
    return data


async def transfer(
    worker: Worker,
    message: dict[str, Any],
    inputs: dict[str, Path],
    staging: Path,
    stop: asyncio.Event,
) -> dict[str, Any]:
    """Give SSH an immutable choice of reviewed host keys for the lifetime of the connection."""
    if worker.trust_sha256 is None or stop.is_set():
        return await _run(worker, message, inputs, staging, stop)
    try:
        data = await asyncio.to_thread(_approved_host_keys, worker)
    except (OSError, ValueError):
        return {"cleanup": "confirmed", "error": "worker_trust_changed", "exit_code": None, "artifacts": []}
    # Keep the configured IdentityFile in place. Snapshot only public keys and ensure the
    # copy cannot collide with any input or staged output, including on failed launches.
    with tempfile.NamedTemporaryFile(dir=worker.root, prefix=".known_hosts-", buffering=0) as snapshot:
        if await asyncio.to_thread(snapshot.write, data) != len(data):
            raise OSError("Incomplete target trust snapshot")
        bound = replace(worker, _known_hosts=Path(snapshot.name))
        return await _run(bound, message, inputs, staging, stop)


async def _run(
    worker: Worker,
    message: dict[str, Any],
    inputs: dict[str, Path],
    staging: Path,
    stop: asyncio.Event,
) -> dict[str, Any]:
    """Send a bounded frame, request cancellation via EOF and wait for terminal confirmation."""
    if stop.is_set():
        return {"cleanup": "confirmed", "exit_code": None, "stopped": "cancelled", "artifacts": []}
    process = await asyncio.create_subprocess_exec(
        *worker.command(),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=_CHUNK,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert process.stdin is not None
    exchange = asyncio.create_task(_exchange(process, message, inputs, staging))
    cancelled = asyncio.create_task(stop.wait())
    try:
        done, _ = await asyncio.wait(
            (exchange, cancelled),
            timeout=message["timeout_seconds"] + 60,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if exchange in done:
            return exchange.result()
        process.stdin.close()
        return await asyncio.wait_for(exchange, timeout=12)
    finally:
        process.stdin.close()
        for task in (exchange, cancelled):
            task.cancel()
        await asyncio.gather(exchange, cancelled, return_exceptions=True)
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await asyncio.wait_for(process.communicate(), timeout=5)
