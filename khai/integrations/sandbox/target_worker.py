# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One approved target job on a trusted worker, transported over an authenticated SSH pipe.

The gateway controls approval, image and device selection. The worker accepts a versioned
header followed by binary input files. Nothing from that header is interpreted by a host shell.
An open, otherwise idle stdin is the job's lease. The worker sends a single result header
followed by verified regular files, and exits. Only the gateway publishes artifacts.
"""

import hashlib
import json
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO

from khai.core.contracts.targets import (
    GPU_WIRE_SCHEMA,
    MAX_ARGUMENT_BYTES,
    MAX_BATCH_BYTES,
    MAX_FILE_BYTES,
    MAX_FILES,
    MAX_TIMEOUT,
    WIRE_SCHEMA,
    valid_gpu_identity,
    valid_path,
)
from khai.integrations.sandbox.target_container import run_container

_HEADER = 2 * 1024**2
_CHUNK = 1024**2
_ID = re.compile("[0-9a-f]{32}")
_SHA256 = re.compile("[0-9a-f]{64}")
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}@sha256:[0-9a-f]{64}")
_FIELDS = {
    "schema", "job_id", "image", "device", "timeout_seconds", "interpreter", "script", "argv",
    "inputs", "artifacts",
}


def _command(request: dict[str, Any]) -> bool:
    mode, source, argv = request["interpreter"], request["script"], request["argv"]
    if not isinstance(source, str) or "\x00" in source or not isinstance(argv, list):
        return False
    if mode in ("python", "bash"):
        return not argv and 0 < len(source.encode()) <= MAX_ARGUMENT_BYTES
    if mode == "argv":
        return (
            not source and 0 < len(argv) <= 1024 and bool(argv[0])
            and all(isinstance(arg, str) and "\x00" not in arg for arg in argv)
            and sum(len(arg.encode()) for arg in argv) <= MAX_ARGUMENT_BYTES
        )
    return mode == "probe" and not (source or argv or request["inputs"] or request["artifacts"])


def _validate(request: dict[str, Any]) -> None:
    if request.get("schema") == GPU_WIRE_SCHEMA:
        if (
            set(request) != _FIELDS | {"expected_gpu"} or request["device"] is None
            or request["interpreter"] == "probe" or not valid_gpu_identity(request["expected_gpu"])
        ):
            raise ValueError("Invalid GPU identity request")
    elif set(request) != _FIELDS or request["schema"] != WIRE_SCHEMA:
        raise ValueError("Unknown target protocol")
    device, timeout = request["device"], request["timeout_seconds"]
    inputs, outputs = request["inputs"], request["artifacts"]
    if not (
        _ID.fullmatch(request["job_id"]) and _IMAGE.fullmatch(request["image"])
        and (device is None or (type(device) is int and 0 <= device <= 255))
        and type(timeout) is int and 1 <= timeout <= MAX_TIMEOUT and _command(request)
        and isinstance(inputs, list) and len(inputs) <= MAX_FILES
        and isinstance(outputs, list) and len(outputs) <= MAX_FILES
        and all(valid_path(name) for name in outputs) and len(set(outputs)) == len(outputs)
    ):
        raise ValueError("Invalid target request")
    names: set[str] = set()
    total = 0
    for item in inputs:
        if not (
            isinstance(item, dict) and set(item) == {"name", "size", "sha256"}
            and valid_path(item["name"]) and item["name"] not in names
            and type(item["size"]) is int and 0 <= item["size"] <= MAX_FILE_BYTES
            and _SHA256.fullmatch(item["sha256"])
        ):
            raise ValueError("Invalid input")
        total += item["size"]
        names.add(item["name"])
    if total > MAX_BATCH_BYTES:
        raise ValueError("Input batch too large")


def _receive(stream: BinaryIO, root: Path, inputs: list[dict[str, Any]]) -> None:
    for item in sorted(inputs, key=lambda row: row["name"]):
        path = root / item["name"]
        path.parent.mkdir(parents=True, exist_ok=True)
        remaining = item["size"]
        digest = hashlib.sha256()
        with path.open("xb") as dest:
            while remaining:
                chunk = stream.read(min(_CHUNK, remaining))
                if not chunk:
                    raise ValueError("Incomplete input")
                dest.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
        if digest.hexdigest() != item["sha256"]:
            raise ValueError("Input integrity failure")


def _outputs(
    stack: ExitStack, work: Path, names: list[str], *, check: Callable[[], None] | None = None,
) -> tuple[list[dict[str, Any]], list[BinaryIO]]:
    """Inspect the private workspace only after the container and all its processes are gone."""
    metadata, files = [], []
    total = 0
    for name in sorted(names):
        directory = work
        for part in Path(name).parts[:-1]:
            directory /= part
            if not stat.S_ISDIR(directory.lstat().st_mode):
                raise ValueError("Unsafe output directory")
        path = work / name
        info = path.lstat()
        total += info.st_size
        if (
            not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_size > MAX_FILE_BYTES or total > MAX_BATCH_BYTES
        ):
            raise ValueError("Unsafe output")
        stream = stack.enter_context(path.open("rb"))
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(_CHUNK), b""):
            if check:
                check()
            digest.update(chunk)
        stream.seek(0)
        files.append(stream)
        metadata.append({"name": name, "size": info.st_size, "sha256": digest.hexdigest()})
    return metadata, files


def _respond(stream: BinaryIO, reply: dict[str, Any], work: Path, names: list[str]) -> None:
    with ExitStack() as stack:
        files = []
        if reply["cleanup"] == "confirmed" and reply.get("exit_code") == 0 and not reply.get("error"):
            try:
                reply["artifacts"], files = _outputs(stack, work, names)
            except (ValueError, OSError):
                reply["error"] = "invalid_artifact"
        stream.write(json.dumps(reply, separators=(",", ":")).encode() + b"\n")
        for file in files:
            shutil.copyfileobj(file, stream, _CHUNK)
        stream.flush()


def serve(source: BinaryIO, destination: BinaryIO) -> None:
    """Validate and run one job. Never expose worker paths or Docker errors over the wire."""
    reply = {
        "schema": WIRE_SCHEMA, "job_id": "", "exit_code": None, "stdout": "", "stderr": "",
        "cleanup": "confirmed", "truncated": False, "artifacts": [],
    }
    with tempfile.TemporaryDirectory(prefix="khai-target-", dir="/tmp") as private:
        root = Path(private)
        work, inputs = root / "work", root / "inputs"
        try:
            header = source.readline(_HEADER + 1)
            if not header.endswith(b"\n") or len(header) > _HEADER:
                raise ValueError("Invalid header length")
            request = json.loads(header.decode())
            if not isinstance(request, dict):
                raise ValueError("Invalid header")
            if request.get("schema") == GPU_WIRE_SCHEMA:
                reply["schema"] = GPU_WIRE_SCHEMA
            job_id = request.get("job_id")
            if isinstance(job_id, str) and _ID.fullmatch(job_id):
                reply["job_id"] = job_id
            _validate(request)
            work.mkdir(mode=0o700)
            inputs.mkdir(mode=0o700)
            _receive(source, inputs, request["inputs"])
        except (ValueError, TypeError, RecursionError, OSError):
            reply["error"] = "invalid_request"
            _respond(destination, reply, work, [])
            return
        reply.update(run_container(request, root, source.fileno()))
        _respond(destination, reply, work, request["artifacts"])


def main() -> int:
    """Run directly under SSH. A lost transport closes stdin and triggers Docker cleanup."""
    os.umask(0o077)
    # sshd may send SIGHUP as well as closing stdin. Stay alive through forced removal.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        serve(sys.stdin.buffer, sys.stdout.buffer)
    except OSError:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
