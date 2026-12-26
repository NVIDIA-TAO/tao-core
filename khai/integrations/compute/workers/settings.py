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

SCHEMA_VERSION = 3
SCOPE_SCHEMA_VERSION = 1
DEFAULT_DOCKER_ENDPOINT = "unix:///var/run/docker.sock"
DEFAULT_USER_ID = "dummy-user"
DEFAULT_WORKSPACE_ID = "default"
MOUNT_ROOT_NAME = "data"
STATE_DIR_NAME = "state"
TOKEN_FILE_NAME = "worker-token"  # what the worker logs in with; the gateway's file has the same name
HOST_CA_FILE_NAME = "host-ca.pem"  # the worker's own copy of KHAI_HOST_CA_FILE
# How the key of a single worker begins. Such a key goes only over the encrypted channel, and the one token
# of a site (without this beginning) only over the plain one, so the login says which channel a worker uses.
WORKER_KEY_PREFIX = "khai-worker-key-"
MAX_ACTIVE_PROJECTS = 1000  # WorkerConfiguration's bound
# How long the worker journals keep a plan whose Projects have all ended, and its bounds.
DEFAULT_FINISHED_PLAN_RETENTION_SECONDS = 3 * 24 * 3600.0
MIN_FINISHED_PLAN_RETENTION_SECONDS = 3600.0
MAX_FINISHED_PLAN_RETENTION_SECONDS = 3650 * 24 * 3600.0
REQUIRED_VARIABLES = ("KHAI_TARGET_ROOT", "KHAI_HOST", "KHAI_HOST_PORT")
# Only for the encrypted channel: the certificate that signed the gateway's, and a name in the gateway's.
HOST_TLS_VARIABLES = ("KHAI_HOST_CA_FILE", "KHAI_HOST_CERTIFICATE_NAME")
# KHAI's own images. Every worker may start them; a site's administrator adds others (KHAI_ALLOWED_IMAGES).
KHAI_IMAGES = (
    "ghcr.io/nvidia-tao/khai-data-services",
    "ghcr.io/nvidia-tao/khai-deploy",
    "ghcr.io/nvidia-tao/khai-pytorch",
)

_IPV4 = re.compile(r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{32,256}")
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*(@sha256:[0-9a-f]{64})?")
_CERTIFICATE_NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?")


class SettingsError(ValueError):
    """An environment setting is missing or unusable. Raised before anything is installed."""


def login_token(text: str) -> str:
    """The token that a worker logs in with, from ``text``: a file's content or a setting. The error never
    quotes it."""
    token = text.strip()
    if _TOKEN.fullmatch(token) is None:
        raise SettingsError(
            "The login token of workers has 32 to 256 letters, digits, '-' and '_';"
            " 'khai worker token' or 'khai worker add' prints it on the gateway's machine"
        )
    return token


def is_worker_key(token: str) -> bool:
    """Whether ``token`` is the key of a single worker, for the encrypted channel, and not the one token of a
    site."""
    return token.startswith(WORKER_KEY_PREFIX)


def certificate_name(text: str) -> str:
    """A name in the certificate of the gateway, for a certificate that does not hold its IP address."""
    if _CERTIFICATE_NAME.fullmatch(text) is None:
        raise SettingsError("KHAI_HOST_CERTIFICATE_NAME must be a name such as gateway.example.com")
    return text


def untagged(image: str) -> str:
    """``image`` without its tag: in front of a digest a tag says nothing about what is in the image."""
    name, at, digest = image.partition("@")
    repository, colon, tag = name.rpartition(":")  # a colon before the last "/" belongs to a port
    return (repository if colon and "/" not in tag else name) + at + digest


def allowed_image(text: str) -> str:
    """An entry of the list of images that a worker may start: a repository, which stands for every image in
    it, or one image with its digest."""
    image = text.strip()
    if _IMAGE.fullmatch(image) is None or ("@" not in image and untagged(image) != image):
        raise SettingsError(
            f"KHAI_ALLOWED_IMAGES cannot have {image!r}: give a repository without a tag"
            " (nvcr.io/nvidia/tao/tao-toolkit), or one image with its digest (<repository>@sha256:<digest>)"
        )
    return untagged(image)


def _allowed_images(value: str) -> list[str]:
    """KHAI's own images and those of ``value``, a comma-separated list."""
    return sorted({*KHAI_IMAGES, *(allowed_image(item) for item in value.split(",") if item.strip())})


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
    """How many Projects (containers) may be open at once; a gear session opens one per image."""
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


def _host_tls(environment: Mapping[str, str], target_root: PurePosixPath) -> dict:
    """How the worker checks the certificate of its gateway."""
    ca_file, name = (str(environment.get(key) or "").strip() for key in HOST_TLS_VARIABLES)
    return {
        "ca_file": str(target_root / HOST_CA_FILE_NAME) if ca_file else None,
        "name": certificate_name(name) if name else None,
    }


def worker_document(environment: Mapping[str, str], *, hostname: str, own_key: bool = False) -> dict:
    """Build a complete version-3 worker.json from environment settings and defaults.

    ``KHAI_TARGET_ROOT``, ``KHAI_HOST`` and ``KHAI_HOST_PORT`` are required. Identities fall
    back to ``hostname``; the state directory, the file with the login token and the data
    directory (the one mount root, where containers may mount and transfers keep their files)
    derive from the target root. The token itself is never part of the document. The images that
    the worker may start are KHAI's own and those of ``KHAI_ALLOWED_IMAGES``.
    ``own_key``: the worker logs in with a key of its own (``is_worker_key``), so it uses the encrypted
    channel. It checks the gateway's certificate with its copy of ``KHAI_HOST_CA_FILE`` and against
    ``KHAI_HOST_CERTIFICATE_NAME``. With ``KHAI_AGENT_SANDBOXES`` it also runs the scripts of agents.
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
        "allowed_images": _allowed_images(environment.get("KHAI_ALLOWED_IMAGES") or ""),
        "allowed_mount_roots": [data_dir],
        "data_dir": data_dir,
        "host": _reachable_address(environment["KHAI_HOST"].strip()),
        "host_port": _port(environment["KHAI_HOST_PORT"]),
        "token_file": str(target_root / TOKEN_FILE_NAME),
    }
    if own_key:
        document["host_tls"] = _host_tls(environment, target_root)
    elif given := [name for name in HOST_TLS_VARIABLES if str(environment.get(name) or "").strip()]:
        raise SettingsError(
            f"{' and '.join(given)}: only for the encrypted channel, which a worker uses when its"
            " KHAI_WORKER_TOKEN is a key of its own ('khai worker add' on the gateway's machine)"
        )
    gpus = (environment.get("KHAI_REQUIRED_GPU_DEVICES") or "").strip()
    if gpus:
        document["required_gpu_devices"] = [item.strip() for item in gpus.split(",") if item.strip()]
    capacity = (environment.get("KHAI_MAX_ACTIVE_PROJECTS") or "").strip()
    if capacity:
        document["max_active_projects"] = _project_capacity(capacity)
    sandboxes = (environment.get("KHAI_AGENT_SANDBOXES") or "").strip()
    if sandboxes and _switch(sandboxes, "KHAI_AGENT_SANDBOXES"):
        document["agent_sandboxes"] = True
    forward = (environment.get("KHAI_FORWARD_JOB_OUTPUT") or "").strip()
    if forward:  # unset: the worker forwards its Jobs' output to its own log
        document["forward_job_output"] = _switch(forward, "KHAI_FORWARD_JOB_OUTPUT")
    return document
