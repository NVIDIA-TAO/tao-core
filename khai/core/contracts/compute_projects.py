# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project-owned persistent container lifecycle, separate from individual operation Jobs."""

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from math import isfinite

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.jobs import ContainerSpec, JobKey, canonical_container
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ErrorInfo, ValidationError
from khai.core.validation import require_non_empty, validate_timestamps


@dataclass(frozen=True, kw_only=True)
class ProjectKey(WireRecord):
    """Container ownership spans the Runs and Jobs of this Project only."""

    scope: AccessScope
    target_id: str
    plan_id: str
    project_id: str

    def _validate(self) -> None:
        for name in ("target_id", "plan_id", "project_id"):
            value = getattr(self, name)
            require_non_empty(name, value)
            if "\x00" in value:
                raise ValidationError("invalid_project_identity", "Project identity cannot contain NUL")


@dataclass(frozen=True, kw_only=True)
class ProjectSpec(WireRecord):
    """Explicit startup command and immutable image/mount/resource profile.

    The container command must keep the container alive between Jobs. The
    framework never invents a shell or keepalive command for an unknown image.
    Jobs execute their own argv/env/workdir against this prepared container.
    execution_budget_seconds bounds cumulative GPU Job duration across Runs
    and the duration of a standalone OpenShell target Job (CPU or GPU),
    excluding between-Job idle time and without multiplying by GPU count.
    execution_budget_group optionally shares that allowance across every Project
    and generation with the same scope, target, Plan and group. Group members
    must declare the same allowance; closed Projects retain their usage.
    exclusive_gpus: the container is alone on its GPUs. The provider refuses to
    prepare it while another active Project, or a program it does not know, uses
    one of them, and refuses other Projects on them while this one is active.
    The startup container declares no credentials: only a Job's operation gets
    secrets (``ContainerSpec.credentials``).
    """

    key: ProjectKey
    container: ContainerSpec
    execution_budget_seconds: float | None = None
    execution_budget_group: str | None = None
    exclusive_gpus: bool = False

    def _validate(self) -> None:
        if self.execution_budget_seconds is not None and (
            not isfinite(self.execution_budget_seconds) or self.execution_budget_seconds <= 0
        ):
            raise ValidationError("invalid_project_budget", "Execution budget must be positive and finite")
        if self.execution_budget_group is not None:
            require_non_empty("execution_budget_group", self.execution_budget_group)
            if "\x00" in self.execution_budget_group or self.execution_budget_seconds is None:
                raise ValidationError("invalid_project_budget", "A budget group needs a finite budget")
        if self.container.credentials:
            raise ValidationError(
                "invalid_project_credentials", "A Project's startup container declares no credentials"
            )


@dataclass(frozen=True, kw_only=True)
class ProjectHandle(WireRecord):
    """Exact accepted startup request identity, not proof of container readiness."""

    key: ProjectKey
    request_digest: str

    def _validate(self) -> None:
        if re.fullmatch(r"[0-9a-f]{64}", self.request_digest) is None:
            raise ValidationError("invalid_project_digest", "Project digest must be lowercase SHA-256")


class ProjectState(str, Enum):
    """STOP_REQUESTED and UNKNOWN require reconciliation; neither proves termination."""

    STARTING = "starting"
    PULLING = "pulling"
    READY = "ready"
    RUNNING = "running"
    STOP_REQUESTED = "stop_requested"
    CLOSED = "closed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    UNKNOWN = "unknown"

    @property
    def terminal(self) -> bool:
        """Return whether the Project has reached an execution-ending state."""
        return self in (ProjectState.CLOSED, ProjectState.CANCELLED, ProjectState.FAILED)


@dataclass(frozen=True, kw_only=True)
class ProjectSnapshot(WireRecord):
    """Persisted lifecycle evidence; providers enforce transitions and stop confirmation."""

    handle: ProjectHandle
    state: ProjectState
    version: int
    created_at: str
    updated_at: str
    container_id: str | None = None
    error: ErrorInfo | None = None
    execution_seconds: float = 0.0
    accounting_uncertain: bool = False
    stop_reason: str | None = None

    def _validate(self) -> None:
        if self.version < 0:
            raise ValidationError("invalid_project_version", "Project version must be nonnegative")
        validate_timestamps(self.created_at, self.updated_at)
        if self.container_id is not None:
            require_non_empty("container_id", self.container_id)
            if "\x00" in self.container_id:
                raise ValidationError("invalid_project_identity", "Container identity cannot contain NUL")
        if self.state in (ProjectState.READY, ProjectState.RUNNING) and self.container_id is None:
            raise ValidationError("missing_container_identity", "Ready/running Project needs a container ID")
        if self.state is ProjectState.PULLING and self.container_id is not None:
            raise ValidationError(
                "invalid_container_identity", "Image preparation precedes container creation"
            )
        if not isfinite(self.execution_seconds) or self.execution_seconds < 0:
            raise ValidationError("invalid_project_usage", "Execution usage must be nonnegative and finite")
        if self.stop_reason is not None:
            require_non_empty("stop_reason", self.stop_reason)
            if "\x00" in self.stop_reason:
                raise ValidationError("invalid_stop_reason", "Stop reason cannot contain NUL")
            has_stop_evidence = self.state.terminal or self.state in (
                ProjectState.STOP_REQUESTED,
                ProjectState.UNKNOWN,
            )
            if not has_stop_evidence:
                raise ValidationError("invalid_stop_reason", "Stop reason requires stop or terminal evidence")
        if self.state is ProjectState.FAILED and self.error is None:
            raise ValidationError("missing_project_error", "Failed Project requires failure evidence")
        if self.error is not None and self.state not in (
            ProjectState.PULLING,
            ProjectState.STOP_REQUESTED,
            ProjectState.UNKNOWN,
            ProjectState.FAILED,
        ):
            raise ValidationError(
                "invalid_project_error",
                "Project diagnostics require image preparation, requested stop, failed or unknown state",
            )


def project_key(job: JobKey) -> ProjectKey:
    """Resolve Project ownership without including a particular Run or Job identity."""
    if not isinstance(job, JobKey):
        raise ValidationError("invalid_job_key", "Expected a validated JobKey")
    return ProjectKey(
        scope=job.scope,
        target_id=job.target_id,
        plan_id=job.execution.plan_id,
        project_id=job.execution.project_id,
    )


def project_handle(spec: ProjectSpec) -> ProjectHandle:
    """Hash the complete schema-one startup request without preparing a container.

    Canonical JSON uses sorted keys and escaped non-ASCII text encoded as UTF-8.
    Sequence order remains significant; mapping insertion order does not. Container
    fields added later are left out while unset, so stored Project identities stay valid.
    """
    if not isinstance(spec, ProjectSpec):
        raise ValidationError("invalid_project_spec", "Expected a validated ProjectSpec")
    canonical = spec.to_dict()
    if canonical.get("execution_budget_group") is None:
        canonical.pop("execution_budget_group", None)  # preserve pre-group Project identities
    if not canonical.get("exclusive_gpus"):
        canonical.pop("exclusive_gpus", None)  # and those from before GPUs could be exclusive
    canonical["container"] = canonical_container(canonical["container"])
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return ProjectHandle(key=spec.key, request_digest=hashlib.sha256(encoded.encode("utf-8")).hexdigest())
