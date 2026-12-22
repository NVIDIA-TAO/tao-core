# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private target mounts, launch material, and bounded OpenShell result capture."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any

from khai.core.contracts.jobs import BindMount, ContainerSpec
from khai.core.contracts.targets import MAX_FILE_BYTES
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.sandbox import target_launch
from khai.integrations.sandbox.gpu_launcher import _OUTPUT_LIMIT, _Capture
from khai.integrations.sandbox.openshell import WORKSPACE

_COMMAND = ("python3", "-I", "-B", "/khai-command/launch.py", "--openshell")


def mounted(profile: ContainerSpec, root: Path) -> ContainerSpec:
    """Derive all mounts locally. No host paths or command data are accepted in a Job."""
    return replace(
        profile, workdir="/work", mounts=(
            BindMount(source=str(root / "work"), target="/work", read_only=False),
            BindMount(source=str(root / "inputs"), target="/inputs"),
            BindMount(source=str(root / "command"), target="/khai-command"),
        ),
        docker_options={
            "isolated_script": True, "shm_size": "2g", "user": f"{os.geteuid()}:{os.getegid()}",
        },
    )


def stage_command(
    root: Path, job: ContainerSpec, uuids: tuple[str, ...], message: dict[str, Any],
) -> None:
    """Check the private command against the public reservation before writing the launcher."""
    device = message["device"]
    requested = () if device is None else (str(device),)
    if job.image != message["image"] or job.resources.gpu_devices != requested:
        raise ValidationError("invalid_target_profile", "Target reservation changed")
    expected = message.get("expected_gpu")
    if uuids and message["interpreter"] != "probe":
        if not expected or expected["gpu_uuid"] != uuid.UUID(uuids[0][4:]).hex:
            raise ValidationError("gpu_identity_mismatch", "Target GPU was not approved")
    settings = {
        "gpu": device is not None, "interpreter": message["interpreter"], "argv": message["argv"],
        "expected_gpu": expected, "max_file_bytes": MAX_FILE_BYTES,
    }
    for name, data in (
        ("launch.py", Path(target_launch.__file__).read_bytes()),
        ("script", message["script"].encode()),
        ("command.json", json.dumps(settings).encode()),
    ):
        path = root / "command" / name
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open(path, flags, 0o600), "wb") as file:
            file.write(data)


def run(
    client: Any, name: str, exec_id: str, timeout: int, cancelled: Event,
) -> dict[str, Any]:
    """Consume the trusted prefix and retain only bounded previews. Never journal the child's output."""
    import grpc
    from openshell._proto import openshell_pb2 as wire

    request = wire.ExecSandboxRequest(
        sandbox=name, command=_COMMAND, workdir="/work", no_login_shell=True, request_id=exec_id,
    )
    request.workspace_scope.workspace = WORKSPACE
    # The local RPC deadline bounds a completely silent child. Keep a second limit
    # on the service in case the worker itself disappears before deleting the Project.
    request.execution_timeout.seconds = timeout + 5
    deadline = time.monotonic() + timeout
    out, err, prefix = _Capture(), _Capture(), bytearray()
    code = stopped = None
    events = client._stub.ExecSandbox(request, timeout=timeout)
    try:
        for event in events:
            if cancelled.is_set():
                raise ProviderError("exec_evidence_lost", "Target execution cancelled")
            kind = event.WhichOneof("payload")
            if code is not None or kind not in ("exit", "stdout", "stderr"):
                raise ProviderError("exec_evidence_lost", "Unexpected OpenShell target event")
            if time.monotonic() >= deadline:
                stopped = "timeout"
                break
            if kind == "exit":
                code = event.exit.exit_code
                continue
            data = getattr(event, kind).data
            if kind == "stdout":
                need = len(target_launch._READY) - len(prefix)
                prefix.extend(data[:need])
                out.add(data[need:])
            else:
                err.add(data)
            if out.size + err.size > _OUTPUT_LIMIT:
                stopped = "output_limit"
                break
    except grpc.RpcError as error:
        if error.code() != grpc.StatusCode.DEADLINE_EXCEEDED or time.monotonic() < deadline:
            raise
        stopped = "timeout"
    finally:
        if hasattr(events, "cancel"):
            events.cancel()
    if code is None and not stopped:
        raise ProviderError("exec_evidence_lost", "Missing OpenShell target exit")
    ready = prefix == target_launch._READY
    result = {
        "stdout": out.preview() if ready else "", "stderr": err.preview() if ready else "",
        "stdout_bytes": out.size if ready else 0, "stderr_bytes": err.size if ready else 0,
        "truncated": ready and (out.size > len(out.data) or err.size > len(err.data)),
        "exit_code": code if ready and not stopped else None, "stopped": stopped,
    }
    if not ready and not stopped:
        mismatch = prefix == target_launch._MISMATCH
        result["error"] = "gpu_identity_mismatch" if mismatch else "target_setup_failed"
    return result
