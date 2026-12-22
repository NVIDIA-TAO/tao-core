# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell GPU reservations backed by the worker's durable Project journal."""

from collections.abc import Iterable, Mapping

from khai.core.contracts.compute_projects import ProjectSpec
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import validate_gpu_inventory as validate_gpu_inventory
from khai.core.errors import ConflictError, ValidationError
from khai.integrations.compute.projects import ProjectEntry


def select_gpu_uuids(gpu_devices: Mapping[str, str], requested: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve only exact, ordered device indices from the worker's bound inventory."""
    validate_gpu_inventory(gpu_devices)
    if (
        not isinstance(requested, tuple)
        or not requested
        or any(not isinstance(device, str) or device not in gpu_devices for device in requested)
        or len(set(requested)) != len(requested)
    ):
        raise ValidationError("invalid_gpu_devices", "Select distinct GPU indices from this worker")
    return tuple(gpu_devices[device] for device in requested)


def check_gpu_reservations(
    gpu_devices: Mapping[str, str] | None,
    active: Iterable[ProjectEntry],
    candidate: ProjectSpec | None = None,
    *,
    target_worker: bool = False,
    target_images: tuple[str, ...] = (),
) -> None:
    """Check recovered owners and optional new work under the worker lifecycle lock.

    The worker exclusively owns its journal. Project admission durably claims the devices
    before creation. All nonterminal states, including uncertain creation and pending
    removal, retain the claim. A shared GPU stays reserved until the last sibling ends.
    """
    reserved: set[str] = set()
    groups: dict[tuple[AccessScope, str, str, str], tuple[tuple[str, ...], float]] = {}

    def claim(spec: ProjectSpec) -> None:
        requested = spec.container.resources.gpu_devices
        script = spec.container.docker_options.get("isolated_script") is True
        target = "openshell_target" in spec.container.docker_options
        if target_worker or target:
            if (
                not script or not spec.container.docker_options.get("openshell_target")
                or len(requested) > 1
                or (not target_worker and spec.container.image not in target_images)
            ):
                raise ValidationError(
                    "invalid_container_request", "Select an approved CPU or single-GPU target"
                )
        elif gpu_devices is None and not requested:
            # Ordinary CPU sessions have their own launch policy and deadline.
            return
        # Only a target invocation includes bounded input staging in its allowance.
        script_limit = 2700 if target else 605
        if (
            spec.execution_budget_seconds is None
            or (script and (
                spec.execution_budget_group is not None or spec.execution_budget_seconds > script_limit
            ))
            or (not script and spec.execution_budget_group is None)
        ):
            raise ValidationError(
                "invalid_project_budget", "Specify a bounded invocation or shared training budget"
            )
        if target and not requested:
            return
        if gpu_devices is None:
            raise ValidationError("invalid_gpu_devices", "This CPU worker cannot reserve a GPU")
        devices = select_gpu_uuids(gpu_devices, requested)
        if not script:
            key = spec.key
            group = key.scope, key.target_id, key.plan_id, spec.execution_budget_group
            allocation = devices, spec.execution_budget_seconds
            if group in groups:
                if groups[group] != allocation:
                    raise ConflictError("gpu_busy", "Plan images must use the same GPU allocation")
                return
            groups[group] = allocation
        if not reserved.isdisjoint(devices):
            raise ConflictError("gpu_busy", "GPU in use or awaiting cleanup reconciliation")
        reserved.update(devices)

    for entry in active:
        if entry.spec is not None:
            claim(entry.spec)
    if candidate is not None:
        claim(candidate)
