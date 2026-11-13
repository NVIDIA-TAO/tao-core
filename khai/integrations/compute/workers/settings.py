# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker settings composed from the environment, using the standard library only.

The target installer runs this before any virtual environment exists, under whatever
interpreter the machine provides, so nothing here may import ``khai.core`` or any
third-party package. Full contract validation happens later, in the installed
environment, through :func:`khai.integrations.compute.workers.bootstrap.load_configuration`
and the setup readiness probe, both of which run before any service is installed.

This module is the single source of worker defaults. The installer composes
their ``worker.json`` here so they cannot drift apart.
"""

import re
from collections.abc import Mapping
from pathlib import PurePosixPath

SCHEMA_VERSION = 2
SCOPE_SCHEMA_VERSION = 1
DEFAULT_DOCKER_ENDPOINT = "unix:///var/run/docker.sock"
DEFAULT_USER_ID = "dummy-user"
DEFAULT_WORKSPACE_ID = "default"
MOUNT_ROOT_NAME = "data"
STATE_DIR_NAME = "state"
MAX_ACTIVE_PROJECTS = 1000  # WorkerConfiguration's bound
REQUIRED_VARIABLES = ("KHAI_TARGET_ROOT", "KHAI_HOST", "KHAI_HOST_PORT")

_IPV4 = re.compile(r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")


class SettingsError(ValueError):
    """An environment setting is missing or unusable. Raised before anything is installed."""


def _absolute(value: str, name: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
        raise SettingsError(f"{name} must be an absolute path below the filesystem root")
    if "\x00" in value or "\n" in value:
        raise SettingsError(f"{name} must not contain control characters")
    return path


def _identity(value: str, name: str) -> str:
    """Validate an identity the way the host listener will.

    The worker registration contract permits spaces, but ``HostWorkerListener`` refuses any
    character below ``!``. An identity it would reject must fail here rather than produce a
    worker that installs cleanly, starts, and is then turned away at registration.
    """
    text = str(value).strip()
    if not text or len(text) > 256 or any(ord(character) < 33 for character in text):
        raise SettingsError(
            f"{name} must be 1 to 256 characters with no spaces or control characters"
        )
    return text


def _reachable_address(value: str) -> str:
    """Require an explicit, reachable IP address: not a name, a wildcard or a multicast group.

    ``ipaddress`` is standard library, but keeping the rule here as an explicit check lets the
    error name the variable the operator set.
    """
    import ipaddress

    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        raise SettingsError(
            "KHAI_HOST must be an explicit IP address the worker can reach, not a hostname"
        ) from None
    if address.is_unspecified or address.is_multicast:
        raise SettingsError("KHAI_HOST must be a reachable address, not a wildcard or multicast")
    return str(address)


def _port(value: str) -> int:
    try:
        port = int(str(value).strip())
    except ValueError:
        raise SettingsError("KHAI_HOST_PORT must be an integer") from None
    if not 1 <= port <= 65535:
        raise SettingsError("KHAI_HOST_PORT must be between 1 and 65535") from None
    return port


def _project_capacity(value: str) -> int:
    """How many Projects (containers) may be open at once; a gear session opens one per image."""
    try:
        capacity = int(value)
    except ValueError:
        raise SettingsError("KHAI_MAX_ACTIVE_PROJECTS must be an integer") from None
    if not 1 <= capacity <= MAX_ACTIVE_PROJECTS:
        raise SettingsError(f"KHAI_MAX_ACTIVE_PROJECTS must be between 1 and {MAX_ACTIVE_PROJECTS}")
    return capacity


def _mount_roots(configured: str | None, default_root: str, target_root: PurePosixPath) -> list[str]:
    """Return approved mount roots, keeping the worker's own install tree out of reach.

    The default is a dedicated directory beneath the target root. A root that contains the
    target root would expose the worker's environment, configuration and journals to any
    container the host asks for, so it is refused rather than silently narrowed.
    """
    values = [item for item in (configured or "").split(":") if item.strip()] or [default_root]
    roots = []
    for item in values:
        candidate = _absolute(item.strip(), "KHAI_ALLOWED_MOUNT_ROOTS")
        if target_root == candidate or target_root.is_relative_to(candidate):
            raise SettingsError(
                "KHAI_ALLOWED_MOUNT_ROOTS must not contain the worker's own KHAI_TARGET_ROOT"
            )
        roots.append(str(candidate))
    return roots


def _data_dir(configured: str | None, mount_roots: list[str]) -> str:
    """Return the worker's data directory: ``KHAI_DATA_DIR``, else the first approved mount root.

    Transfers save and read files there and containers mount it on request, so it must lie
    inside an approved mount root.
    """
    if not (configured or "").strip():
        return mount_roots[0]
    candidate = _absolute(configured.strip(), "KHAI_DATA_DIR")
    if not any(candidate.is_relative_to(PurePosixPath(root)) for root in mount_roots):
        raise SettingsError("KHAI_DATA_DIR must lie inside one of KHAI_ALLOWED_MOUNT_ROOTS")
    return str(candidate)


def worker_document(environment: Mapping[str, str], *, hostname: str) -> dict:
    """Build a complete version-2 worker.json from environment settings and defaults.

    ``KHAI_TARGET_ROOT``, ``KHAI_HOST`` and ``KHAI_HOST_PORT`` are required. Identities fall
    back to ``hostname``; the state directory and mount root derive from the target root, and
    the data directory defaults to the first mount root.
    Raises :class:`SettingsError` with a message naming the variable at fault.
    """
    missing = [name for name in REQUIRED_VARIABLES if not str(environment.get(name, "")).strip()]
    if missing:
        raise SettingsError(f"Set {', '.join(missing)} before running setup")
    target_root = _absolute(environment["KHAI_TARGET_ROOT"].strip(), "KHAI_TARGET_ROOT")
    mount_roots = _mount_roots(
        environment.get("KHAI_ALLOWED_MOUNT_ROOTS"), str(target_root / MOUNT_ROOT_NAME), target_root
    )
    document = {
        "schema_version": SCHEMA_VERSION,
        "scope": {
            "schema_version": SCOPE_SCHEMA_VERSION,
            "user_id": _identity(
                environment.get("KHAI_USER_ID") or DEFAULT_USER_ID, "KHAI_USER_ID"
            ),
            "workspace_id": _identity(
                environment.get("KHAI_WORKSPACE_ID") or DEFAULT_WORKSPACE_ID, "KHAI_WORKSPACE_ID"
            ),
        },
        "worker_id": _identity(environment.get("KHAI_WORKER_ID") or hostname, "KHAI_WORKER_ID"),
        "target_id": _identity(environment.get("KHAI_TARGET_ID") or hostname, "KHAI_TARGET_ID"),
        "state_dir": str(target_root / STATE_DIR_NAME),
        "docker_endpoint": (
            environment.get("KHAI_DOCKER_ENDPOINT") or DEFAULT_DOCKER_ENDPOINT
        ).strip(),
        "allowed_mount_roots": mount_roots,
        "data_dir": _data_dir(environment.get("KHAI_DATA_DIR"), mount_roots),
        "host": _reachable_address(environment["KHAI_HOST"].strip()),
        "host_port": _port(environment["KHAI_HOST_PORT"]),
    }
    gpus = (environment.get("KHAI_REQUIRED_GPU_DEVICES") or "").strip()
    if gpus:
        document["required_gpu_devices"] = [item.strip() for item in gpus.split(",") if item.strip()]
    capacity = (environment.get("KHAI_MAX_ACTIVE_PROJECTS") or "").strip()
    if capacity:
        document["max_active_projects"] = _project_capacity(capacity)
    return document
