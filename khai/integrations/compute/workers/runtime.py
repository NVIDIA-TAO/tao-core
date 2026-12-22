# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blocking container-engine boundary used by the target-side execution worker.

The worker owns scheduling, persistence and cancellation decisions. Adapters
only translate engine operations and return observations; callers schedule them
off the event loop. An observation alone does not prove an exec was started.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Protocol

from khai.core.contracts.jobs import ContainerSpec


@dataclass(frozen=True, kw_only=True)
class ContainerObservation:
    """Engine container identity, lifecycle and optional exit facts."""

    container_id: str
    image_id: str
    running: bool
    labels: Mapping[str, str]
    image_reference: str | None = None
    exit_code: int | None = None
    oom_killed: bool | None = None
    error: str | None = None


@dataclass(frozen=True, kw_only=True)
class ExecObservation:
    """Engine operation state without an inferred admission acknowledgement."""

    running: bool
    exit_code: int | None
    pid: int
    container_id: str


class ContainerRuntime(Protocol):
    """Explicit container operations with no mutation retries or CV imports.

    A disposable runtime whose resources remain allocated until deletion sets
    ``requires_confirmed_removal = True``. The worker then waits for confirmed
    absence before publishing terminal Project state and closes idle sandboxes
    at recovery or after two minutes without an active Job.
    Such a runtime may provide ``interrupt_streams()`` to unblock all active
    stream readers on shutdown before they close their own iterators.
    """

    def check_ready(self, profile: ContainerSpec) -> None:
        """Validate engine prerequisites and image availability without mutation."""
        ...

    def check_prerequisites(self, gpu_devices: tuple[str, ...] = ()) -> None:
        """Validate engine and GPU prerequisites for ``gpu_devices`` without mutation."""
        ...

    def check_gpus_free(self, gpu_devices: tuple[str, ...]) -> None:
        """Confirm that no program the worker did not start uses ``gpu_devices`` now; ``gpu_in_use``
        otherwise. The caller knows its own containers and asks only while none of them has these GPUs."""
        ...

    def check_pull_access(self, profile: ContainerSpec) -> None:
        """Confirm the engine holds the profile's pinned image, or could pull it with its registry
        login, without pulling it."""
        ...

    def fetch_image(self, image: str) -> str:
        """Get the image with this tag or digest into the engine; its name by digest."""
        ...

    def pull_image(self, profile: ContainerSpec) -> None:
        """Fetch the explicitly pinned image into the target engine cache."""
        ...

    def inspect_container(self, name_or_id: str) -> ContainerObservation | None:
        """Return container observations, or None only for confirmed absence."""
        ...

    def create_container(self, profile: ContainerSpec, name: str, labels: Mapping[str, str]) -> str:
        """Create a container from the validated profile and ownership labels."""
        ...

    def start_container(self, container_id: str) -> None:
        """Start the already-created container once."""
        ...

    def stop_container(self, container_id: str, timeout_seconds: int = 10) -> None:
        """Request bounded graceful container termination."""
        ...

    def remove_container(self, container_id: str) -> None:
        """Remove the stopped owned container without image pruning."""
        ...

    def container_logs(self, container_id: str, *, tail: int = 100, max_bytes: int = 65536) -> bytes:
        """Read a bounded container diagnostic tail before deletion."""
        ...

    def create_exec(
        self, container_id: str, spec: ContainerSpec, secrets: Mapping[str, str] | None = None
    ) -> str:
        """Create the operation entry point inside its Project container."""
        ...

    def start_exec(self, exec_id: str) -> Iterator[bytes]:
        """Start the created operation and return its output stream."""
        ...

    def inspect_exec(self, exec_id: str) -> ExecObservation:
        """Read execution status without inferring an unobserved outcome.

        Raise ProviderError with code ``exec_evidence_lost`` when the engine
        cannot recover the operation after losing its only execution stream.
        This requests Project cancellation. Temporary observation failures
        must use a different code so the worker can inspect again.
        """
        ...

    def close(self) -> None:
        """Release adapter resources without cancelling operations."""
        ...
