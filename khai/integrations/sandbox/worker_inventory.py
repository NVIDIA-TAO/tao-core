# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One private enrollment file shared by gateway placement and the target approval ledger."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

from khai.core.contracts.targets import valid_target_name
from khai.core.contracts.worker_channels import validate_target_images
from khai.core.errors import ValidationError
from khai.integrations.sandbox.target_config import _Enrollments, _image, _inventory_bytes, _named, _unique
from khai.integrations.sandbox.target_transport import Worker


@dataclass(frozen=True)
class EnrolledWorker:
    """The authorized roles of one worker. Runtime membership is exclusive."""

    worker_id: str
    target_id: str
    certificate_sha256: str | None
    runtime: str
    capabilities: tuple[str, ...]
    devices: tuple[tuple[str, str], ...]
    image: str | None = None
    target_images: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorkerInventory:
    """A startup snapshot. All target approvals are bound to its exact bytes."""

    root: Path
    members: tuple[EnrolledWorker, ...]
    targets: Mapping[str, Worker]
    digest: str

    def select(self, capability: str) -> tuple[str, ...]:
        """Only return authorized worker IDs, independent of registration order."""
        return tuple(w.worker_id for w in self.members if capability in w.capabilities)

    @property
    def cpu(self) -> EnrolledWorker | None:
        """One CPU workspace image per gateway."""
        return next((w for w in self.members if "scratch" in w.capabilities), None)

    def check_routes(self, *, pytorch: bool, training: bool) -> None:
        """A configured workload needs a route and each granted capability must be intentional."""
        if bool(self.select("pytorch")) != pytorch:
            raise ValidationError(
                "invalid_config", "Match pytorch workers with the configured GPU script root and image",
            )
        if any("training" in w.capabilities and w.runtime != "docker" for w in self.members):
            raise ValidationError(
                "invalid_config",
                "Move training to a docker workflow worker with a distinct target ID and state directory",
            )
        if bool(self.select("training")) != training:
            raise ValidationError("invalid_config", "Match training workers to KHAI_CV_ENABLED")


_COMMON = {"runtime", "target_id"}


def _capabilities(worker: dict, *, shared: bool) -> tuple[str, ...]:
    """Validate the exact fields for the declared runtime and its granted roles."""
    runtime = worker["runtime"]
    if runtime == "docker":
        if worker.keys() != _COMMON | {"capabilities"} or worker["capabilities"] != ["training"]:
            raise ValueError("Enrolled workflow workers are for training only")
        return ("training",)
    if runtime == "openshell-target" and not shared:
        # The dedicated worker uses the exact v3 fields checked by _named.
        return ("targets",)
    if runtime not in ("openshell", "openshell-gpu"):
        raise ValueError("Unsupported worker runtime")
    gpu = runtime == "openshell-gpu"
    fields = _COMMON.copy()
    if "certificate_sha256" in worker:
        fields.add("certificate_sha256")
    allowed = {"pytorch", "training"} if gpu else {"scratch"}
    if shared:
        allowed.add("targets")
    if gpu or shared:
        fields.add("capabilities")
        roles = worker.get("capabilities")
        if (
            not isinstance(roles, list) or not roles
            or any(not isinstance(role, str) or role not in allowed for role in roles)
            or len(set(roles)) != len(roles)
        ):
            raise ValueError("Invalid worker capabilities")
    else:
        roles = ["scratch"]
    if gpu:
        fields.add("gpu_devices")
        if not worker.get("gpu_devices"):
            raise ValueError("GPU workers require pinned devices")
    if "scratch" in roles:
        fields.add("image")
        _image(worker.get("image"))
    if "targets" in roles:
        fields.update(("architecture", "environments"))
    if worker.keys() != fields:
        raise ValueError("Worker settings must match enabled capabilities")
    return tuple(roles)


def _decode(root: Path, data: bytes) -> WorkerInventory:
    document = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    if (
        not isinstance(document, dict) or document.keys() != {"schema", "workers", "targets"}
        or document["schema"] not in ("khai.workers.v1", "khai.workers.v2")
        or not isinstance(document["workers"], dict) or not document["workers"]
        or not isinstance(document["targets"], dict)
    ):
        raise ValueError("Expected a versioned worker inventory")

    shared = document["schema"] == "khai.workers.v2"
    digest = hashlib.sha256(data).hexdigest()
    enrolled = _Enrollments()
    members: list[EnrolledWorker] = []
    target_hosts = {}
    for name, worker in document["workers"].items():
        if not valid_target_name(name) or not isinstance(worker, dict) or not _COMMON <= worker.keys():
            raise ValueError("Invalid worker")
        runtime = worker["runtime"]
        devices = worker.get("gpu_devices", {})
        enrolled.add(worker)
        capabilities = _capabilities(worker, shared=shared)
        if "scratch" in capabilities and any("scratch" in w.capabilities for w in members):
            raise ValueError("Choose one CPU session worker")
        if runtime == "openshell-target":
            target_hosts[name] = {k: v for k, v in worker.items() if k != "runtime"}
        elif "targets" in capabilities:
            target_hosts[name] = {
                "target_id": worker["target_id"],
                "architecture": worker["architecture"], "environments": worker["environments"],
                "gpu_devices": devices,
            }
            if "certificate_sha256" in worker:
                target_hosts[name]["certificate_sha256"] = worker["certificate_sha256"]
        members.append(EnrolledWorker(
            name, worker["target_id"], worker.get("certificate_sha256"), runtime, capabilities,
            tuple(sorted(devices.items())), worker.get("image"),
        ))
    targets = {}
    if target_hosts or document["targets"]:
        targets = _named(root, target_hosts, document["targets"], enrollment=digest)
        if {target.worker_id for target in targets.values()} != target_hosts.keys():
            raise ValueError("Every enrolled target worker needs a route")
        if shared:
            # Only images reachable through an explicit route may be granted at registration.
            routed = {name: {} for name in target_hosts}
            for target in targets.values():
                routed[target.worker_id].update(target.profiles)
            for index, member in enumerate(members):
                if member.worker_id not in routed:
                    continue
                profiles = routed[member.worker_id]
                if profiles != target_hosts[member.worker_id]["environments"]:
                    raise ValueError("Every target profile needs a route")
                images = tuple(sorted(set(profiles.values())))
                validate_target_images(images)
                members[index] = replace(member, target_images=images)
    return WorkerInventory(root, tuple(members), MappingProxyType(targets), digest)


def load_inventory(root: Path) -> WorkerInventory:
    """Validate the inventory off the event loop, without reading SSH keys or contacting workers."""
    try:
        return _decode(root, _inventory_bytes(root, "workers.json"))
    except (OSError, ValueError, RecursionError, ValidationError):
        raise ValidationError(
            "invalid_config", "Check private workers.json, worker capabilities, pins and target routes",
        ) from None
