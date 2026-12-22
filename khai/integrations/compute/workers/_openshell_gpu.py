# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate admitted profiles into GPU OpenShell requests without a Docker connection."""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from typing import Any

from khai.core.contracts.jobs import ContainerSpec
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.integrations.compute.workers import _gpu_probe
from khai.integrations.sandbox.openshell import (
    MAX_OUTPUT_BYTES,
    WORKSPACE,
    OpenShellSandboxSettings,
    sandbox_spec,
)


def shm_bytes(profile: ContainerSpec) -> int:
    """Convert an admitted integer quantity to an exactly representable driver option."""
    quantity = profile.docker_options.get("shm_size", "64m").lower()
    size = int(quantity[:-1]) * {"k": 1024, "m": 1024**2, "g": 1024**3}[quantity[-1]]
    if size > 2**53:
        raise ValidationError("invalid_gpu_profile", "Shared memory size is out of range")
    return size


def _limits(profile: ContainerSpec) -> tuple[int, int, int, int]:
    return (
        profile.resources.cpu_millis or 8000, profile.resources.memory_bytes or 32 * 1024**3,
        256 if profile.docker_options.get("isolated_script") else 2048, shm_bytes(profile),
    )


def _tmpfs(path: str, size: int) -> dict[str, Any]:
    return {
        "type": "tmpfs", "target": path, "size_bytes": size,
        # Docker supplies nosuid and nodev but rejects them as tmpfs options. Probe both flags.
        "mode": 0o1777,
    }


def gpu_spec(profile: ContainerSpec, uuids: tuple[str, ...]) -> Any:
    """Construct only worker-owned driver options. Never request a count without exact CDI IDs."""
    from openshell._proto import openshell_pb2 as wire

    cpu, memory, _, shm = _limits(profile)
    spec = sandbox_spec(OpenShellSandboxSettings(image=profile.image, cpu=f"{cpu}m", memory=str(memory)))
    spec.restart_policy = wire.SANDBOX_RESTART_POLICY_NEVER
    spec.command.extend(profile.argv)
    spec.environment.update(profile.environment)
    spec.policy.landlock.compatibility = "hard_requirement"
    spec.policy.process.run_as_user = "sandbox"
    spec.policy.process.run_as_group = "sandbox"
    fs = spec.policy.filesystem
    fs.include_workdir = False
    fs.read_only.extend(("/opt", "/app", "/workspace", "/sys", "/dev"))
    mounts = [_tmpfs("/dev/shm", shm)]
    if profile.docker_options.get("isolated_script"):
        mounts.append(_tmpfs("/tmp", 512 * 1024**2))
    for mount in profile.mounts:
        (fs.read_only if mount.read_only else fs.read_write).append(mount.target)
        mounts.append({"type": "bind", "source": mount.source, "target": mount.target,
                       "read_only": mount.read_only})
    driver: dict[str, Any] = {"mounts": mounts}
    if uuids:
        spec.resource_requirements.gpu.count = len(uuids)
        fs.read_write.extend(("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"))
        fs.read_write.extend(f"/dev/nvidia{device}" for device in profile.resources.gpu_devices)
        driver["cdi_devices"] = [f"nvidia.com/gpu={device}" for device in uuids]
    spec.template.driver_config.update({"docker": driver})
    return spec


def probe_rules(profile: ContainerSpec, uuids: tuple[str, ...]) -> str:
    """Bind the original host mount identities to the launch, including for later Jobs."""
    mounts = []
    try:
        for mount in profile.mounts:
            info = Path(mount.source).stat()
            mounts.append((mount.target, info.st_dev, info.st_ino, mount.read_only))
    except OSError:
        raise CapabilityError("mount_source_unavailable", "Cannot verify GPU mount sources") from None
    return json.dumps({
        "uuids": uuids, "mounts": mounts, "limits": _limits(profile),
        "tmpfs": ["/dev/shm", "/tmp"] if profile.docker_options.get("isolated_script") else ["/dev/shm"],
        "user": profile.docker_options.get("user"),
    })


def probe(client: Any, name: str, profile: ContainerSpec, rules: str) -> None:
    """Require an affirmative response from trusted code before any user workload runs."""
    command = ["python3", "-I", "-S", "-B", "-c", Path(_gpu_probe.__file__).read_text("utf-8"), rules]
    result = client.exec(
        name, command, workdir=profile.workdir, workspace=WORKSPACE, no_login_shell=True,
        env=profile.environment, timeout_seconds=10,
    )
    if result.exit_code != 0 or result.stdout != "khai.gpu-ready.v1\n" or result.stderr:
        raise CapabilityError("sandbox_policy_failed", "OpenShell GPU identity or isolation checks failed")


def stream(client: Any, name: str, job: ContainerSpec, exec_id: str) -> Generator[bytes, None, int]:
    """Submit once. Use the SDK's typed RPC to avoid its in-memory copy of entire training logs."""
    from openshell._proto import openshell_pb2 as wire

    request = wire.ExecSandboxRequest(
        sandbox=name, command=job.argv, workdir=job.workdir or "", environment=job.environment,
        no_login_shell=True, request_id=exec_id,
    )
    request.workspace_scope.workspace = WORKSPACE
    # The script supervisor enforces its shorter, per-request timeout. Managed Jobs have
    # a worker-owned Project budget and cancellation path, including long-running training.
    isolated = job.docker_options.get("isolated_script")
    if isolated:
        request.execution_timeout.seconds = 660
    events = client._stub.ExecSandbox(request, timeout=670 if isolated else None)
    code = None
    total = 0
    try:
        for event in events:
            kind = event.WhichOneof("payload")
            if code is not None or kind not in ("exit", "stdout", "stderr"):
                raise ProviderError("exec_evidence_lost", "Unexpected OpenShell GPU observation")
            if kind == "exit":
                code = event.exit.exit_code
                continue
            data = getattr(event, kind).data
            total += len(data)
            if isolated and total > MAX_OUTPUT_BYTES:
                raise ProviderError("exec_evidence_lost", "GPU supervisor output exceeded its limit")
            for offset in range(0, len(data), 65536):
                yield data[offset:offset + 65536]
    finally:
        if hasattr(events, "cancel"):
            events.cancel()
    if code is None:
        raise ProviderError("exec_evidence_lost", "Missing OpenShell GPU exit observation")
    return code
