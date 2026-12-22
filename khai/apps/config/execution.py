# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Script execution policy, independent of the deployment and CV site."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.worker_channels import validate_gpu_inventory
from khai.core.errors import ValidationError


_TLS_PREFIXES = ("KHAI_EXECUTION_TLS_", "KHAI_TARGET_TLS_", "KHAI_CPU_TLS_", "KHAI_GPU_TLS_", "KHAI_WORKER_TLS_")
_PIN_KEYS = ("KHAI_CPU_WORKER_SHA256", "KHAI_GPU_WORKER_SHA256")


def worker_transport(environment: Mapping[str, str]) -> str | None:
    """Return the explicit transport or existing TLS intent. Operators may use just the inventory."""
    tls = any(
        value.strip() for name, value in environment.items()
        if name.startswith(_TLS_PREFIXES) or name in _PIN_KEYS
    )
    if "KHAI_WORKER_TRANSPORT" not in environment:
        return "mtls" if tls else None
    transport = environment["KHAI_WORKER_TRANSPORT"].strip().lower()
    if transport not in ("ws", "mtls"):
        raise ValidationError("invalid_config", "Set KHAI_WORKER_TRANSPORT to ws or mtls")
    if transport == "ws" and tls:
        raise ValidationError("invalid_config", "Remove TLS paths and certificate pins before choosing ws")
    return transport


def _channel(environment: Mapping[str, str], values: Mapping[str, str]) -> dict:
    transport = worker_transport(environment)
    if transport is None:
        raise ValidationError(
            "invalid_config", "Set KHAI_WORKER_TRANSPORT=ws on a trusted network or configure mutual TLS"
        )
    return {
        "transport": transport,
        "ca": Path(values["TLS_CA"]) if values["TLS_CA"] else None,
        "cert": Path(values["TLS_CERT"]) if values["TLS_CERT"] else None,
        "key": Path(values["TLS_KEY"]) if values["TLS_KEY"] else None,
    }


@dataclass(frozen=True, kw_only=True)
class WorkerChannel:
    """A fixed transport shared by every enrolled worker on one OpenShell listener."""

    transport: str = "mtls"
    ca: Path | None = None
    cert: Path | None = None
    key: Path | None = None

    @property
    def trusted_ws(self) -> bool:
        """Only an explicit ws setting enables an unencrypted OpenShell channel."""
        return self.transport == "ws"

    @property
    def private_files(self) -> tuple[Path, ...]:
        """Exclude any TLS material from snapshots and shared mounts."""
        return tuple(path for path in (self.ca, self.cert, self.key) if path is not None)

    def check_pin(self, pin: str | None) -> None:
        """Reject a worker inventory prepared for a different transport."""
        if self.trusted_ws != (pin is None):
            raise ValidationError("invalid_config", "Worker certificate pins must match KHAI_WORKER_TRANSPORT")

    def _validate_transport(self, prefix: str) -> None:
        if self.trusted_ws:
            if self.private_files:
                raise ValidationError("invalid_config", "Worker TLS paths conflict with plaintext WebSockets")
            return
        if self.transport != "mtls":
            raise ValidationError("invalid_config", "Set KHAI_WORKER_TRANSPORT to ws or mtls")
        for path in (self.ca, self.cert, self.key):
            if (
                not isinstance(path, Path) or path.anchor != "/" or len(path.parts) < 2
                or ".." in path.parts or "\x00" in str(path)
            ):
                raise ValidationError(
                    "invalid_config", f"Set {prefix}_TLS_CA, {prefix}_TLS_CERT and {prefix}_TLS_KEY to absolute paths"
                )


@dataclass(frozen=True, kw_only=True)
class UnifiedSettings(WorkerChannel):
    """Private worker inventory and channel settings for one OpenShell listener."""

    root: Path

    def __post_init__(self) -> None:
        self._validate_transport("KHAI_EXECUTION")
        if (
            not isinstance(self.root, Path) or self.root.anchor != "/" or len(self.root.parts) < 3
            or ".." in self.root.parts or "\x00" in str(self.root)
        ):
            raise ValidationError("invalid_config", "Set KHAI_EXECUTION_ROOT to a private absolute directory")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "UnifiedSettings | None":
        """Reject incomplete enrollment even if another execution mode was selected."""
        values = {
            name: environment.get("KHAI_EXECUTION_" + name, "").strip()
            for name in ("ROOT", "TLS_CA", "TLS_CERT", "TLS_KEY")
        }
        if not any(values.values()):
            return None
        return cls(root=Path(values["ROOT"]), **_channel(environment, values))


@dataclass(frozen=True, kw_only=True)
class TargetWorkerSettings(WorkerChannel):
    """The target listener reads worker bindings from the private inventory."""

    def __post_init__(self) -> None:
        self._validate_transport("KHAI_TARGET")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "TargetWorkerSettings | None":
        paths = {
            name: environment.get("KHAI_TARGET_" + name, "").strip() for name in ("TLS_CA", "TLS_CERT", "TLS_KEY")
        }
        mode = environment.get("KHAI_EXECUTION_MODE", "").strip().lower()
        if mode != "openshell-targets" and not any(paths.values()):
            return None
        return cls(**_channel(environment, paths))


@dataclass(frozen=True, kw_only=True)
class _Enrollment(WorkerChannel):
    """One dedicated worker and its optional certificate binding."""

    worker_id: str
    target_id: str
    certificate_sha256: str | None = None

    def _validate(self, prefix: str) -> None:
        if any(
            type(name) is not str or not name or len(name) > 256 or not name.isprintable() or " " in name
            for name in (self.worker_id, self.target_id)
        ):
            raise ValidationError("invalid_config", f"Set {prefix}_WORKER_ID and {prefix}_TARGET_ID")
        self._validate_transport(prefix)
        self.check_pin(self.certificate_sha256)
        if self.certificate_sha256 is not None and (
            type(self.certificate_sha256) is not str or not re.fullmatch("[0-9a-f]{64}", self.certificate_sha256)
        ):
            raise ValidationError("invalid_config", f"{prefix}_WORKER_SHA256 must pin the client certificate")


@dataclass(frozen=True, kw_only=True)
class CpuWorkerSettings(_Enrollment):
    """Dedicated OpenShell CPU worker with a single pinned image."""

    image: str
    workspace: str = "disposable"

    def __post_init__(self) -> None:
        self._validate("KHAI_CPU")
        if self.workspace not in ("disposable", "session"):
            raise ValidationError("invalid_config", "Set KHAI_CPU_WORKSPACE to disposable or session")
        ContainerSpec(image=self.image, argv=("python3",))

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "CpuWorkerSettings | None":
        """Any supplied CPU worker field requires the full policy and explicit mode."""
        fields = ("WORKER_ID", "TARGET_ID", "IMAGE", "WORKER_SHA256", "TLS_CA", "TLS_CERT", "TLS_KEY")
        values = {field: environment.get("KHAI_CPU_" + field, "").strip() for field in fields}
        workspace = environment.get("KHAI_CPU_WORKSPACE", "").strip().lower()
        if not any(values.values()) and not workspace:
            return None
        return cls(
            worker_id=values["WORKER_ID"], target_id=values["TARGET_ID"], image=values["IMAGE"],
            certificate_sha256=values["WORKER_SHA256"] or None, workspace=workspace or "disposable",
            **_channel(environment, values),
        )


@dataclass(frozen=True, kw_only=True)
class GpuWorkerSettings(_Enrollment):
    """The exact inventory offered by the enrolled GPU worker."""

    devices: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        self._validate("KHAI_GPU")
        if not isinstance(self.devices, tuple) or len(dict(self.devices)) != len(self.devices):
            raise ValidationError("invalid_config", "Set distinct GPU indices in KHAI_GPU_MAP")
        validate_gpu_inventory(dict(self.devices))

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "GpuWorkerSettings | None":
        fields = ("WORKER_ID", "TARGET_ID", "MAP", "WORKER_SHA256", "TLS_CA", "TLS_CERT", "TLS_KEY")
        values = {field: environment.get("KHAI_GPU_" + field, "").strip() for field in fields}
        if not any(values.values()):
            return None
        try:
            devices = json.loads(values["MAP"], object_pairs_hook=tuple)
            if type(devices) is not tuple:
                raise ValueError
        except (RecursionError, ValueError):
            raise ValidationError("invalid_config", "KHAI_GPU_MAP must map GPU indices to UUIDs") from None
        return cls(
            worker_id=values["WORKER_ID"], target_id=values["TARGET_ID"], devices=devices,
            certificate_sha256=values["WORKER_SHA256"] or None, **_channel(environment, values),
        )


@dataclass(frozen=True, kw_only=True)
class ExecutionSettings:
    """Select the script policy and bound a standalone Intake turn, including skill loads."""

    mode: str = "auto"
    max_tool_calls: int = 8
    cgroup_parent: Path | None = None
    gpu_root: Path | None = None
    gpu_image: str | None = None
    target_root: Path | None = None
    cpu: CpuWorkerSettings | None = None
    gpu: GpuWorkerSettings | None = None
    targets: TargetWorkerSettings | None = None
    unified: UnifiedSettings | None = None

    def __post_init__(self) -> None:
        if self.mode == "openshell":
            if not isinstance(self.unified, UnifiedSettings) or self.cgroup_parent is not None:
                raise ValidationError(
                    "invalid_config", "openshell requires KHAI_EXECUTION_ROOT without local cgroups"
                )
        elif self.unified is not None:
            raise ValidationError("invalid_config", "KHAI_EXECUTION_ROOT and TLS settings require openshell mode")
        if self.mode == "openshell-targets":
            if not isinstance(self.targets, TargetWorkerSettings) or self.cgroup_parent is not None:
                raise ValidationError(
                    "invalid_config", "openshell-targets requires worker settings and no local cgroup"
                )
        elif self.targets is not None:
            raise ValidationError("invalid_config", "KHAI_TARGET_TLS_* settings require openshell-targets mode")
        if self.mode == "openshell-cpu":
            if not isinstance(self.cpu, CpuWorkerSettings) or self.cgroup_parent is not None:
                raise ValidationError(
                    "invalid_config", "openshell-cpu requires KHAI_CPU_* worker settings and no local cgroup"
                )
        elif self.cpu is not None:
            raise ValidationError("invalid_config", "KHAI_CPU_* settings require openshell-cpu mode")
        if self.mode == "openshell-gpu":
            if not isinstance(self.gpu, GpuWorkerSettings) or self.cgroup_parent is not None:
                raise ValidationError(
                    "invalid_config", "openshell-gpu requires KHAI_GPU_* worker settings and no local cgroup"
                )
        elif self.gpu is not None:
            raise ValidationError("invalid_config", "GPU worker enrollment requires openshell-gpu mode")
        if self.gpu_root is not None or self.gpu_image is not None:
            if (self.mode not in ("scratch", "openshell-gpu", "openshell") or not isinstance(self.gpu_root, Path)
                    or self.gpu_root.anchor != "/" or len(self.gpu_root.parts) < 3
                    or ".." in self.gpu_root.parts or not self.gpu_image):
                raise ValidationError(
                    "invalid_config", "GPU execution requires scratch, openshell or openshell-gpu mode, KHAI_EXECUTION_GPU_ROOT "
                    "as a private absolute directory and KHAI_EXECUTION_GPU_IMAGE pinned by digest",
                )
            ContainerSpec(image=self.gpu_image, argv=("python3",))
            if self.unified and (
                self.gpu_root.is_relative_to(self.unified.root) or self.unified.root.is_relative_to(self.gpu_root)
            ):
                raise ValidationError("invalid_config", "Keep GPU scripts separate from KHAI_EXECUTION_ROOT")
        modes = (
            "auto", "scratch", "targets", "openshell", "openshell-cpu", "openshell-gpu", "openshell-targets", "off",
        )
        if self.mode not in modes:
            raise ValidationError(
                "invalid_config", "KHAI_EXECUTION_MODE must be auto, scratch, targets, openshell, openshell-cpu, "
                "openshell-gpu, openshell-targets or off"
            )
        if self.mode in ("targets", "openshell-targets") and not self.target_root:
            raise ValidationError("invalid_config", "Targets mode requires KHAI_EXECUTION_TARGET_ROOT")
        if self.target_root is not None:
            root = self.target_root
            if (self.mode not in ("targets", "scratch", "openshell-targets") or not isinstance(root, Path)
                    or root.anchor != "/" or len(root.parts) < 3 or ".." in root.parts
                    or (self.gpu_root and (root.is_relative_to(self.gpu_root) or self.gpu_root.is_relative_to(root)))):
                raise ValidationError(
                    "invalid_config", "Set a private absolute target root in targets, openshell-targets or scratch mode",
                )
        if type(self.max_tool_calls) is not int or self.max_tool_calls < 1:
            raise ValidationError("invalid_config", "KHAI_EXECUTION_MAX_TOOL_CALLS must be a positive integer")
        if self.cgroup_parent is not None and (
            not isinstance(self.cgroup_parent, Path) or not self.cgroup_parent.is_absolute()
            or ".." in self.cgroup_parent.parts
        ):
            raise ValidationError("invalid_config", "KHAI_EXECUTION_CGROUP_PARENT must be an absolute path")

    def check_workspace(self, work: Path, *, training: bool) -> None:
        """Keep unified execution state in the gateway's private mount and away from CV inputs."""
        if self.unified is None:
            return
        roots = [self.unified.root] + ([self.gpu_root] if self.gpu_root else [])
        if any(work not in root.parents for root in roots):
            raise ValidationError(
                "invalid_config", "Keep KHAI_EXECUTION_ROOT and KHAI_EXECUTION_GPU_ROOT inside KHAI_WORK_DIR",
            )
        if training:
            protected = [*roots, *self.unified.private_files]
            shared = (work / "data", work / "models", work / "gears")
            if any(path.is_relative_to(mount) for mount in shared for path in protected):
                raise ValidationError("invalid_config", "Keep worker credentials and state outside CV mounts")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "ExecutionSettings":
        """Read the script policy. Only an explicitly configured subtree enables cgroups."""
        parent = environment.get("KHAI_EXECUTION_CGROUP_PARENT", "").strip()
        targets = environment.get("KHAI_EXECUTION_TARGET_ROOT", "").strip()
        gpu = environment.get("KHAI_EXECUTION_GPU_ROOT", "").strip()
        mode = environment.get("KHAI_EXECUTION_MODE", "auto").strip().lower()
        if not mode.startswith("openshell") and worker_transport(environment) == "mtls":
            raise ValidationError("invalid_config", "The legacy Docker worker listener supports only ws")
        # Leave room for both master guides, operation reads and discovery before the first review.
        default_calls = 12 if mode in ("openshell", "openshell-targets") else cls.max_tool_calls
        try:
            calls = int(environment.get("KHAI_EXECUTION_MAX_TOOL_CALLS", default_calls))
        except ValueError:
            raise ValidationError("invalid_config", "KHAI_EXECUTION_MAX_TOOL_CALLS must be an integer") from None
        return cls(
            mode=mode,
            max_tool_calls=calls,
            cgroup_parent=Path(parent) if parent else None,
            gpu_root=Path(gpu) if gpu else None,
            target_root=Path(targets) if targets else None,
            gpu_image=environment.get("KHAI_EXECUTION_GPU_IMAGE", "").strip() or None,
            cpu=CpuWorkerSettings.from_environment(environment),
            gpu=GpuWorkerSettings.from_environment(environment),
            targets=TargetWorkerSettings.from_environment(environment),
            unified=UnifiedSettings.from_environment(environment),
        )
