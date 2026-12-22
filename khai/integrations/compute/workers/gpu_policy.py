# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission for exact-device OpenShell experiments and offline managed operations."""

import csv
import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.worker_channels import GpuInfo, validate_gpu_inventory, validate_target_images
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.compute.workers.gpu_reservations import select_gpu_uuids
from khai.integrations.compute.workers.policy import LaunchPolicy, _valid_path
from khai.integrations.compute.workers.target_policy import admit_target
from khai.integrations.sandbox.gpu_launcher import launcher_argv
from khai.integrations.storage.local_datasets import DirectoryRef


def _deny() -> ValidationError:
    return ValidationError("invalid_gpu_profile", "GPU request is outside the worker's approved profile")


def _directory(path: Path) -> DirectoryRef:
    try:
        if not path.is_dir() or path.resolve(strict=True) != path:
            raise _deny()
        info = path.stat()
        return DirectoryRef(str(path), info.st_dev, info.st_ino)
    except (OSError, RuntimeError):
        raise _deny() from None


def check_gpu_inventory(gpu_devices: Mapping[str, str]) -> tuple[GpuInfo, ...]:
    """Verify the entire configured inventory against physical NVIDIA devices."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, check=True, text=True, timeout=10,
        ).stdout
        seen = {}
        for index, uuid, name, memory in csv.reader(output.splitlines(), skipinitialspace=True):
            if index in seen or str(int(index)) != index:
                raise ValueError
            seen[index] = GpuInfo(
                index=int(index), uuid=uuid, name=name,
                memory_mib=int(memory) if memory.isdecimal() else None,
            )
        if (len({gpu.uuid.lower() for gpu in seen.values()}) != len(seen)
                or any(seen[key].uuid != value for key, value in gpu_devices.items())):
            raise ValueError
        return tuple(seen[key] for key in sorted(gpu_devices, key=int))
    except (csv.Error, KeyError, ValueError, ValidationError, OSError, subprocess.SubprocessError):
        raise ProviderError(
            "gpu_inventory_mismatch", "Cannot verify the configured NVIDIA GPU indices and UUIDs"
        ) from None


@dataclass(frozen=True, kw_only=True)
class OpenShellGpuLaunchPolicy(LaunchPolicy):
    """Only explicit GPU identities, private script staging and approved operation stores."""

    gpu_devices: Mapping[str, str]
    script_root: Path | None = None
    script_image: str | None = None
    images: tuple[str, ...] = ()
    target_images: tuple[str, ...] = ()
    mount_roots: tuple[Path, ...] = ()
    allowed_mount_roots: tuple[Path, ...] = ()
    docker_socket: Path = Path("/var/run/docker.sock")

    def __post_init__(self) -> None:
        super().__post_init__()
        validate_gpu_inventory(self.gpu_devices)
        if self.target_images != ():
            validate_target_images(self.target_images)
        object.__setattr__(self, "gpu_devices", MappingProxyType(dict(self.gpu_devices)))
        if (
            self.data_dir is not None or self.allowed_mount_roots
            or (self.script_root is None) != (self.script_image is None)
            or type(self.images) is not tuple or type(self.mount_roots) is not tuple
            or bool(self.images) != bool(self.mount_roots)
            or not (self.script_image or self.images or self.target_images)
        ):
            raise _deny()
        for image in self.images + ((self.script_image,) if self.script_image else ()):
            ContainerSpec(image=image, argv=("python3",))
        roots = self.mount_roots + ((self.script_root,) if self.script_root is not None else ())
        for index, root in enumerate(roots):
            if (
                not _valid_path(root) or len(root.parts) < 3
                or any(p.is_relative_to(root) or root.is_relative_to(p) for p in roots[:index])
                or any(root.is_relative_to(p) for p in map(Path, ("/dev", "/proc", "/sys", "/run", "/etc")))
                or self.docker_socket.is_relative_to(root)
            ):
                raise _deny()

    def gpu_uuids(self, gpu_devices: tuple[str, ...]) -> tuple[str, ...]:
        return select_gpu_uuids(self.gpu_devices, gpu_devices)

    def check_inventory(self) -> tuple[GpuInfo, ...]:
        """Re-read physical IDs before creation. Never substitute a GPU by name or count."""
        return check_gpu_inventory(self.gpu_devices)

    def check_source(self, source: Path) -> Path:
        if source not in self.mount_roots:
            raise _deny()
        _directory(source)
        return source

    def validate(self, container: ContainerSpec) -> None:
        self._admit(container, job=False)

    def validate_job(self, container: ContainerSpec) -> None:
        self._admit(container, job=True)

    def _admit(self, spec: ContainerSpec, *, job: bool) -> None:
        if not isinstance(spec, ContainerSpec) or spec.credentials or spec.data_dir_mount is not None:
            raise _deny()
        if "openshell_target" in spec.docker_options:
            admit_target(spec, self.target_images, self.gpu_devices, job=job)
            return
        self.gpu_uuids(spec.resources.gpu_devices)
        if spec.docker_options.get("isolated_script") is True:
            self._script(spec, job)
        else:
            self._managed(spec, job)

    def _script(self, spec: ContainerSpec, job: bool) -> None:
        opts = spec.docker_options
        if (
            spec.image != self.script_image or self.script_root is None
            or len(spec.resources.gpu_devices) != 1 or spec.workdir != "/sandbox/work"
            or spec.resources.cpu_millis != 4000 or spec.resources.memory_bytes != 24 * 1024**3
            or spec.environment != {
                "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
                "CUDA_VISIBLE_DEVICES": "0",
            }
            or opts != {
                "isolated_script": True, "user": f"{os.geteuid()}:{os.getegid()}", "read_only": True,
                "init": True, "network_mode": "none", "ipc_mode": "private", "shm_size": "2g",
            }
            or opts["init"] is not True or opts["read_only"] is not True or len(spec.mounts) != 2
        ):
            raise _deny()
        work, command = spec.mounts
        path, source = Path(work.source), Path(command.source)
        if (
            (work.target, work.read_only) != ("/sandbox/work", False)
            or (command.target, command.read_only) != ("/khai-command", True)
            or path.parent != self.script_root / "scratch" or source.parent != self.script_root / "commands"
            or not re.fullmatch("[a-f0-9]{64}", path.name)
            or not re.fullmatch(path.name + "-[a-f0-9]{32}", source.name)
        ):
            raise _deny()
        workspace, staging = _directory(path), _directory(source)
        if job:
            try:
                settings = json.loads(spec.argv[-1])
                language, timeout = settings["interpreter"], settings["timeout"]
                if (
                    language in ("probe", "python", "bash", "argv")
                    and type(timeout) is int and 1 <= timeout <= 600
                    and spec.argv == launcher_argv(language, (), workspace, staging, timeout, openshell=True)
                ):
                    return
            except (KeyError, ValueError, TypeError, RecursionError):
                pass
        elif len(spec.argv) == 5 and spec.argv[:4] == ("python3", "-I", "-B", "-c"):
            match = re.fullmatch(r"import time; time\.sleep\(([0-9]{2,3})\)", spec.argv[-1])
            if match and 61 <= int(match[1]) <= 660:
                return
        raise _deny()

    def _managed(self, spec: ContainerSpec, job: bool) -> None:
        opts = spec.docker_options
        if (
            spec.image not in self.images or spec.workdir is not None
            or spec.resources.cpu_millis is not None or spec.resources.memory_bytes is not None
            or spec.environment != {
                "KHAI_IMAGE_DIGEST": spec.image.rsplit("@", 1)[1],
                "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(len(spec.resources.gpu_devices))),
            }
            or set(opts) - {"init", "user", "shm_size"} or opts.get("init") is not True
            or ("user" in opts and opts["user"] != f"{os.geteuid()}:{os.getegid()}")
            or not re.fullmatch(r"[1-9][0-9]{0,5}[kKmMgG]", str(opts.get("shm_size", "64m")))
            or [m.target for m in spec.mounts if not m.read_only] != ["/khai/jobs"]
        ):
            raise _deny()
        for mount in spec.mounts:
            source = self.check_source(Path(mount.source))
            if mount.read_only:
                if not re.fullmatch(r"/khai/(?:models|data|packs/[a-zA-Z0-9._-]+)", mount.target):
                    raise _deny()
            elif source.name != "jobs":
                raise _deny()
        if not job and spec.argv == ("khai-op", "idle"):
            return
        if job and len(spec.argv) == 8:
            root = Path(spec.argv[3]).parent
            if (
                root.parent == Path("/khai/jobs") and re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9._-]*", root.name)
                and spec.argv == (
                    "khai-op", "run", "--job", str(root / "job.json"),
                    "--inputs", str(root / "inputs"), "--outputs", str(root / "outputs"),
                )
            ):
                return
        raise _deny()
