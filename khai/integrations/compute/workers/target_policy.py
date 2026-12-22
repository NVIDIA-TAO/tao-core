# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission for disposable OpenShell targets with private worker-managed mounts."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.worker_channels import GpuInfo, validate_gpu_inventory
from khai.core.errors import ValidationError
from khai.integrations.compute.target_jobs import validate_target_job, validate_target_project
from khai.integrations.compute.workers.gpu_reservations import select_gpu_uuids
from khai.integrations.compute.workers.policy import LaunchPolicy


def _deny() -> ValidationError:
    return ValidationError("invalid_target_profile", "Target request outside the worker's approved profile")


def admit_target(
    container: ContainerSpec, images: tuple[str, ...], gpu_devices: Mapping[str, str], *, job: bool,
) -> None:
    """Check the entire worker-owned target profile against its separate image and device grants."""
    if job:
        validate_target_job(container)
    else:
        validate_target_project(container)
    if container.image not in images:
        raise _deny()
    if container.resources.gpu_devices:
        select_gpu_uuids(gpu_devices, container.resources.gpu_devices)


@dataclass(frozen=True, kw_only=True)
class OpenShellTargetLaunchPolicy(LaunchPolicy):
    """Accept only approved images and the worker-owned target launcher."""

    gpu_devices: Mapping[str, str]
    images: tuple[str, ...]
    allowed_mount_roots: tuple[Path, ...] = ()
    docker_socket: Path = Path("/var/run/docker.sock")

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.allowed_mount_roots or self.data_dir is not None
            or not isinstance(self.gpu_devices, Mapping)
            or type(self.images) is not tuple or not self.images
        ):
            raise _deny()
        for image in self.images:
            ContainerSpec(image=image, argv=("python3",))
        if len(set(self.images)) != len(self.images):
            raise _deny()
        if self.gpu_devices:
            validate_gpu_inventory(self.gpu_devices)
        object.__setattr__(self, "gpu_devices", MappingProxyType(dict(self.gpu_devices)))

    def check_inventory(self) -> tuple[GpuInfo, ...]:
        from khai.integrations.compute.workers.gpu_policy import check_gpu_inventory

        return check_gpu_inventory(self.gpu_devices) if self.gpu_devices else ()

    def gpu_uuids(self, gpu_devices: tuple[str, ...]) -> tuple[str, ...]:
        return () if gpu_devices == () else select_gpu_uuids(self.gpu_devices, gpu_devices)

    def validate(self, container: ContainerSpec) -> None:
        admit_target(container, self.images, self.gpu_devices, job=False)

    def validate_job(self, container: ContainerSpec) -> None:
        admit_target(container, self.images, self.gpu_devices, job=True)

    def check_source(self, source: Path) -> Path:
        raise _deny()
