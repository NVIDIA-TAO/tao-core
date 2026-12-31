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

SCHEMA_VERSION = 4
SCOPE_SCHEMA_VERSION = 1
DEFAULT_DOCKER_ENDPOINT = "unix:///var/run/docker.sock"
DEFAULT_USER_ID = "dummy-user"
DEFAULT_WORKSPACE_ID = "default"
MOUNT_ROOT_NAME = "data"
STATE_DIR_NAME = "state"
HOST_CA_FILE_NAME = "host-ca.pem"  # the worker's own copy of KHAI_HOST_CA_FILE
MAX_ACTIVE_PROJECTS = 1000  # WorkerConfiguration's bound
# How long the worker journals keep a plan whose Projects have all ended, and its bounds.
DEFAULT_FINISHED_PLAN_RETENTION_SECONDS = 3 * 24 * 3600.0
MIN_FINISHED_PLAN_RETENTION_SECONDS = 3600.0
MAX_FINISHED_PLAN_RETENTION_SECONDS = 3650 * 24 * 3600.0
REQUIRED_VARIABLES = ("KHAI_TARGET_ROOT", "KHAI_HOST", "KHAI_HOST_PORT")
# Only for the encrypted channel: the certificate that signed the gateway's, and a name in the gateway's.
# Each of them chooses that channel, and so does KHAI_HOST_TLS=true.
HOST_TLS_VARIABLES = ("KHAI_HOST_CA_FILE", "KHAI_HOST_CERTIFICATE_NAME")

_IPV4 = re.compile(r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")
_CERTIFICATE_NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?")


class SettingsError(ValueError):
    """An environment setting is missing or unusable. Raised before anything is installed."""


def certificate_name(text: str) -> str:
    """A name in the certificate of the gateway, for a certificate that does not hold its IP address."""
    if _CERTIFICATE_NAME.fullmatch(text) is None:
        raise SettingsError("KHAI_HOST_CERTIFICATE_NAME must be a name such as gateway.example.com")
    return text


def _absolute(value: str, name: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
        raise SettingsError(f"{name} must be an absolute path below the filesystem root")
    if "\x00" in value or "\n" in value:
        raise SettingsError(f"{name} must not contain control characters")
    return path


def identity(value: str, name: str) -> str:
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
    """How many Projects (containers) may be open at once; each step that runs opens one."""
    try:
        capacity = int(value)
    except ValueError:
        raise SettingsError("KHAI_MAX_ACTIVE_PROJECTS must be an integer") from None
    if not 1 <= capacity <= MAX_ACTIVE_PROJECTS:
        raise SettingsError(f"KHAI_MAX_ACTIVE_PROJECTS must be between 1 and {MAX_ACTIVE_PROJECTS}")
    return capacity


# Settings no longer read, refused so that a setup run with them never silently means something else.
RETIRED_VARIABLES = {
    "KHAI_ALLOWED_MOUNT_ROOTS": "containers mount only inside KHAI_TARGET_ROOT/data",
    "KHAI_DATA_DIR": "the worker's data directory is KHAI_TARGET_ROOT/data",
}

# Settings that a setup may still give, and that change nothing any more: what the setup says about each.
IGNORED_VARIABLES = {
    "KHAI_WORKER_TOKEN": "workers need no login any more",
    "KHAI_ALLOWED_IMAGES": "a worker starts every image that its gateway names",
    "KHAI_AGENT_SANDBOXES": "a worker sees by itself whether it can run the scripts of agents",
}


def ignored_settings(environment: Mapping[str, str]) -> list[str]:
    """One sentence for each setting that is given and no longer read."""
    return [
        f"{name} is ignored: {why}"
        for name, why in IGNORED_VARIABLES.items()
        if str(environment.get(name) or "").strip()
    ]


def _refuse_retired(environment: Mapping[str, str]) -> None:
    for name, replacement in RETIRED_VARIABLES.items():
        if str(environment.get(name, "")).strip():
            raise SettingsError(f"{name} is no longer read: {replacement}")


def _switch(value: str, name: str) -> bool:
    text = value.strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise SettingsError(f"{name} must be true or false")


def _host_tls(environment: Mapping[str, str], target_root: PurePosixPath) -> dict | None:
    """How the worker checks the certificate of its gateway; None for the plain channel."""
    ca_file, name = (str(environment.get(key) or "").strip() for key in HOST_TLS_VARIABLES)
    wanted = str(environment.get("KHAI_HOST_TLS") or "").strip()
    encrypted = _switch(wanted, "KHAI_HOST_TLS") if wanted else bool(ca_file or name)
    if not encrypted:
        if ca_file or name:
            raise SettingsError(
                f"{' and '.join(HOST_TLS_VARIABLES)} are only for the encrypted channel, but KHAI_HOST_TLS"
                " is false"
            )
        return None
    return {
        "ca_file": str(target_root / HOST_CA_FILE_NAME) if ca_file else None,
        "name": certificate_name(name) if name else None,
    }


def worker_document(environment: Mapping[str, str], *, hostname: str) -> dict:
    """Build a complete version-4 worker.json from environment settings and defaults.

    ``KHAI_TARGET_ROOT``, ``KHAI_HOST`` and ``KHAI_HOST_PORT`` are required. Identities fall
    back to ``hostname``; the state directory and the data directory (the one mount root, where
    containers may mount and transfers keep their files) derive from the target root.
    With ``KHAI_HOST_TLS``, or one of ``HOST_TLS_VARIABLES``, the worker uses the encrypted channel. It
    checks the gateway's certificate with its copy of ``KHAI_HOST_CA_FILE`` and against
    ``KHAI_HOST_CERTIFICATE_NAME``.
    Raises :class:`SettingsError` with a message naming the variable at fault.
    """
    missing = [name for name in REQUIRED_VARIABLES if not str(environment.get(name, "")).strip()]
    if missing:
        raise SettingsError(f"Set {', '.join(missing)} before running setup")
    _refuse_retired(environment)
    target_root = _absolute(environment["KHAI_TARGET_ROOT"].strip(), "KHAI_TARGET_ROOT")
    # The worker's working directory is the target root. Only its data folder may be mounted into a
    # container (and is the data directory): the root also holds the worker's environment, state and
    # configuration, which no container may reach.
    data_dir = str(target_root / MOUNT_ROOT_NAME)
    document = {
        "schema_version": SCHEMA_VERSION,
        "scope": {
            "schema_version": SCOPE_SCHEMA_VERSION,
            "user_id": identity(
                environment.get("KHAI_USER_ID") or DEFAULT_USER_ID, "KHAI_USER_ID"
            ),
            "workspace_id": identity(
                environment.get("KHAI_WORKSPACE_ID") or DEFAULT_WORKSPACE_ID, "KHAI_WORKSPACE_ID"
            ),
        },
        "worker_id": identity(environment.get("KHAI_WORKER_ID") or hostname, "KHAI_WORKER_ID"),
        "target_id": identity(environment.get("KHAI_TARGET_ID") or hostname, "KHAI_TARGET_ID"),
        "state_dir": str(target_root / STATE_DIR_NAME),
        "docker_endpoint": (
            environment.get("KHAI_DOCKER_ENDPOINT") or DEFAULT_DOCKER_ENDPOINT
        ).strip(),
        "allowed_mount_roots": [data_dir],
        "data_dir": data_dir,
        "host": _reachable_address(environment["KHAI_HOST"].strip()),
        "host_port": _port(environment["KHAI_HOST_PORT"]),
    }
    tls = _host_tls(environment, target_root)
    if tls is not None:
        document["host_tls"] = tls
    gpus = (environment.get("KHAI_REQUIRED_GPU_DEVICES") or "").strip()
    if gpus:
        document["required_gpu_devices"] = [item.strip() for item in gpus.split(",") if item.strip()]
    capacity = (environment.get("KHAI_MAX_ACTIVE_PROJECTS") or "").strip()
    if capacity:
        document["max_active_projects"] = _project_capacity(capacity)
    forward = (environment.get("KHAI_FORWARD_JOB_OUTPUT") or "").strip()
    if forward:  # unset: the worker forwards its Jobs' output to its own log
        document["forward_job_output"] = _switch(forward, "KHAI_FORWARD_JOB_OUTPUT")
    return document
