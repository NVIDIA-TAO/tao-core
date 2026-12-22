# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private operator configuration for trusted SSH or registered OpenShell worker endpoints."""

import hashlib
import json
import os
import re
import stat
from pathlib import Path

from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.targets import TARGETS
from khai.core.contracts.targets import valid_target_name as _name
from khai.core.contracts.worker_channels import validate_gpu_inventory
from khai.core.errors import ValidationError
from khai.integrations.sandbox.target_transport import Worker


def _private(path: Path, *, directory: bool = False) -> None:
    metadata = path.lstat()
    if (
        metadata.st_uid != os.getuid()
        or metadata.st_mode & 0o077
        or (directory and not stat.S_ISDIR(metadata.st_mode))
        or (
            not directory
            and (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or not 0 < metadata.st_size <= 64 * 1024
            )
        )
    ):
        raise ValueError("Insecure target configuration")


def trust_digest(root: Path) -> str:
    """Bind requests to the operator's SSH trust set. Private key material stays private."""
    _private(root, directory=True)
    _private(root / "known_hosts")
    _private(root / "identity")
    return hashlib.sha256((root / "known_hosts").read_bytes()).hexdigest()


def _unique(pairs: list[tuple[str, object]]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate configuration key")
    return data


def _endpoint(host: object, architecture: object) -> None:
    if (
        not isinstance(host, str)
        or not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}@[A-Za-z0-9][A-Za-z0-9.-]{0,252}", host)
        or not isinstance(architecture, str)
        or not re.fullmatch("[a-zA-Z0-9_]{1,32}", architecture)
    ):
        raise ValueError("Invalid worker destination")


def _image(image: object) -> None:
    if not isinstance(image, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,255}@sha256:[a-f0-9]{64}", image
    ):
        raise ValueError("Invalid image")
    ContainerSpec(image=image, argv=("python3",))


def _device(device: object, gpu: bool) -> None:
    if gpu:
        if type(device) is not int or not 0 <= device <= 255:
            raise ValueError("GPU target needs an explicit device index")
    elif device is not None:
        raise ValueError("CPU target cannot request a GPU")


def _legacy(root: Path, entries: dict) -> dict[str, Worker]:
    if not set(entries).issubset(TARGETS):
        raise ValueError("Unknown legacy route")
    inventory = {}
    for key, item in entries.items():
        if not isinstance(item, dict) or item.keys() != {"host", "image", "architecture", "device"}:
            raise ValueError("Invalid legacy worker")
        _endpoint(item["host"], item["architecture"])
        _image(item["image"])
        _device(item["device"], key != "host_cpu")
        inventory[key] = Worker(root=root, **item)
    return inventory


def _inventory_bytes(root: Path, filename: str) -> bytes:
    if (
        not root.is_absolute()
        or len(root.parts) < 3
        or root.resolve(strict=True) != root
        or not re.fullmatch(r"/[a-zA-Z0-9_./+-]+", str(root))
    ):
        raise ValueError("Invalid inventory root")
    _private(root, directory=True)
    path = root / filename
    _private(path)
    return path.read_bytes()


def inventory_digest(root: Path, *, unified: bool = False) -> str:
    """Bind a registered approval to the exact operator-owned inventory at startup."""
    data = _inventory_bytes(root, "workers.json" if unified else "targets.json")
    return hashlib.sha256(data).hexdigest()


class _Enrollments:
    """Reject aliases of a certificate, target ID or physical GPU across enrolled workers."""

    def __init__(self) -> None:
        self._ids: set[str] = set()
        self._pins: set[str] = set()
        self._physical: set[str] = set()

    def add(self, worker: dict) -> None:
        """Accept a uniformly pinned or unpinned inventory. The listener checks the chosen mode."""
        target = worker["target_id"]
        devices = worker.get("gpu_devices", {})
        if not _name(target) or target in self._ids or not isinstance(devices, dict):
            raise ValueError("Invalid target identity")
        pinned = "certificate_sha256" in worker
        if self._ids and pinned != bool(self._pins):
            raise ValueError("All workers must use the same transport")
        if pinned:
            pin = worker["certificate_sha256"]
            if not isinstance(pin, str) or not re.fullmatch("[a-f0-9]{64}", pin) or pin in self._pins:
                raise ValueError("Invalid or duplicate worker certificate pin")
            self._pins.add(pin)
        if devices:
            validate_gpu_inventory(devices)
        uuids = {uuid.lower() for uuid in devices.values()}
        if self._physical & uuids or any(int(index) > 255 for index in devices):
            raise ValueError("Overlapping physical GPU assignments")
        self._ids.add(target)
        self._physical.update(uuids)


def _named(
    root: Path, hosts: dict, entries: dict, *, enrollment: str | None = None,
) -> dict[str, Worker]:
    if not isinstance(hosts, dict) or not hosts:
        raise ValueError("Empty worker inventory")
    enrolled = _Enrollments()
    for name, spec in hosts.items():
        if not _name(name) or not isinstance(spec, dict):
            raise ValueError("Invalid worker")
        if enrollment is None:
            if spec.keys() != {"host", "architecture", "environments"}:
                raise ValueError("Invalid SSH worker")
            _endpoint(spec["host"], spec["architecture"])
        else:
            fields = {"target_id", "architecture", "environments", "gpu_devices"}
            if not fields <= spec.keys() <= fields | {"certificate_sha256"}:
                raise ValueError("Invalid OpenShell worker")
            if spec["architecture"] not in ("x86_64", "aarch64"):
                raise ValueError("Invalid target architecture")
            enrolled.add(spec)
        profiles = spec["environments"]
        if not isinstance(profiles, dict) or not profiles or not all(_name(k) for k in profiles):
            raise ValueError("Invalid worker profiles")
        for image in profiles.values():
            _image(image)

    inventory = {}
    for key, selection in entries.items():
        if not _name(key) or key in ("scratch", "pytorch") or not isinstance(selection, dict):
            raise ValueError("Invalid target ID")
        required = {"worker", "resource", "environments"}
        if not required <= selection.keys() <= required | {"device", "gpu_type"}:
            raise ValueError("Invalid target configuration")
        name, role = selection["worker"], selection["resource"]
        if not _name(name) or name not in hosts or role not in ("cpu", "gpu"):
            raise ValueError("Unknown worker or resource")
        if key in TARGETS and (key == "host_cpu") != (role == "cpu"):
            raise ValueError("Legacy target name does not match its resource")
        device = selection.get("device")
        _device(device, role == "gpu")
        gpu_type = selection.get("gpu_type")
        if "gpu_type" in selection and (
            role != "gpu"
            or not isinstance(gpu_type, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 ._-]{0,127}", gpu_type)
        ):
            raise ValueError("Invalid GPU selector")
        spec = hosts[name]
        allowed = selection["environments"]
        if (
            not isinstance(allowed, list)
            or not 1 <= len(allowed) <= 16
            or not all(_name(k) and k in spec["environments"] for k in allowed)
            or len(set(allowed)) != len(allowed)
        ):
            raise ValueError("Unknown or duplicate target environment")
        profiles = tuple((k, spec["environments"][k]) for k in allowed)
        if enrollment and device is not None and str(device) not in spec["gpu_devices"]:
            raise ValueError("Selected GPU is not enrolled on this worker")
        inventory[key] = Worker(
            host=spec.get("host", name),
            target_id=spec.get("target_id"),
            certificate_sha256=spec.get("certificate_sha256"),
            gpu_devices=tuple(sorted(spec.get("gpu_devices", {}).items())),
            trust_sha256=enrollment,
            architecture=spec["architecture"],
            root=root,
            device=device,
            image=profiles[0][1],
            worker_id=name,
            gpu_type=gpu_type,
            environment=allowed[0],
            profiles=profiles,
        )
    return inventory


def workers(root: Path) -> dict[str, Worker]:
    """Load the operator's fixed endpoints. Tool calls select only IDs and allowed profiles."""
    try:
        data = _inventory_bytes(root, "targets.json")
        config = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
        if (
            not isinstance(config, dict)
            or not isinstance(config.get("targets"), dict)
            or not config["targets"]
        ):
            raise ValueError("Missing targets")
        if config.keys() == {"schema", "workers", "targets"} and config["schema"] == "khai.targets.v3":
            enrollment = hashlib.sha256(data).hexdigest()
            return _named(root, config["workers"], config["targets"], enrollment=enrollment)
        trust_digest(root)
        if config.keys() == {"schema", "targets"} and config["schema"] == "khai.targets.v1":
            return _legacy(root, config["targets"])
        if config.keys() == {"schema", "workers", "targets"} and config["schema"] == "khai.targets.v2":
            return _named(root, config["workers"], config["targets"])
        raise ValueError("Unknown inventory format")
    except (OSError, ValueError, RecursionError, ValidationError):
        raise ValidationError(
            "invalid_config",
            "Check private targets.json and the registered worker pins or SSH trust files",
        ) from None
