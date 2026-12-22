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

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import PurePosixPath

SCHEMA_VERSION = 4
OPENSHELL_SCHEMA_VERSION = 3
OPENSHELL_GPU_SCHEMA_VERSION = 4
OPENSHELL_TARGET_SCHEMA_VERSION = 5
OPENSHELL_MIXED_SCHEMA_VERSION = 6
DEFAULT_OPENSHELL_PROJECTS = 1
SCOPE_SCHEMA_VERSION = 1
DEFAULT_DOCKER_ENDPOINT = "unix:///var/run/docker.sock"
DEFAULT_USER_ID = "dummy-user"
DEFAULT_WORKSPACE_ID = "default"
MOUNT_ROOT_NAME = "data"
STATE_DIR_NAME = "state"
HOST_CA_FILE_NAME = "host-ca.pem"  # the worker's own copy of KHAI_HOST_CA_FILE
RUNTIME_MARKER_NAME = ".khai-runtime-v1"
RUNTIME_STATE_ENTRIES = frozenset({"jobs.sqlite", "projects.sqlite", "accounting.sqlite", "openshell"})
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
_PINNED_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}")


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


def pinned_image(value: object) -> bool:
    """Match the digest-only image requirement before KHAI is installed."""
    return type(value) is str and _PINNED_IMAGE.fullmatch(value) is not None


def gpu_runtime_marker(settings: Mapping) -> bytes:
    """Bind OpenShell device mappings, profiles and target grants to the worker's surviving state."""
    runtime = settings.get("runtime", "openshell-gpu")
    targets = settings.get("target_images", ())
    trusted_ws = settings.get("transport") == "ws"
    if runtime == "openshell" and not targets and not trusted_ws:
        return b"openshell\n"  # Preserve the original mTLS CPU marker.
    binding = {
        "gpu_devices": dict(settings.get("gpu_devices") or {}),
        "script_root": str(settings["script_root"]) if settings.get("script_root") else None,
        "script_image": settings.get("script_image"),
        "images": sorted(settings.get("images", ())),
        "mount_roots": sorted(str(path) for path in settings.get("mount_roots", ())),
    }
    if targets:
        binding.update(target_images=sorted(targets), image=settings.get("image"))
    if trusted_ws:
        # Never adopt journals created under a different transport or enrollment.
        binding.update(transport="ws", image=settings.get("image"))
    if runtime == "openshell-target" or targets or trusted_ws:
        scope = settings["scope"]
        binding.update(
            worker_id=settings["worker_id"], target_id=settings["target_id"],
            scope=scope if isinstance(scope, Mapping) else scope.to_dict(),
        )
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    return f"{runtime}\n{digest}\n".encode("ascii")


def _target_images(environment: Mapping[str, str]) -> list[str]:
    """Opt CPU or GPU workers into target execution with a distinct image allowlist."""
    name = "KHAI_WORKER_TARGET_IMAGES"
    if name not in environment:
        return []
    if environment.get("KHAI_WORKER_RUNTIME") not in ("openshell", "openshell-gpu"):
        raise SettingsError(f"{name} requires an OpenShell CPU or GPU worker")
    try:
        images = json.loads(environment[name])
    except (TypeError, ValueError, RecursionError):
        raise SettingsError(f"Invalid JSON for {name}") from None
    if (
        not isinstance(images, list) or not 1 <= len(images) <= 64
        or not all(pinned_image(image) and len(image.partition("@")[0]) <= 256 for image in images)
        or len(set(images)) != len(images)
    ):
        raise SettingsError(f"Set {name} to a JSON array of 1 to 64 distinct digest-pinned images")
    return sorted(images)


def _gpu_settings(environment: Mapping[str, str], *, targets: bool) -> dict:
    """Read the inventory and profiles for GPU or standalone target workers."""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError
        return result

    def field(name, expected, default):
        try:
            value = json.loads(environment.get(name) or default, object_pairs_hook=unique)
            if not isinstance(value, expected) or any(type(item) is not str for item in value):
                raise ValueError
            return value
        except (ValueError, RecursionError):
            raise SettingsError(f"Invalid JSON for {name}") from None

    devices = field("KHAI_WORKER_GPU_MAP", dict, "{}")
    target = environment["KHAI_WORKER_RUNTIME"] == "openshell-target"
    if (not devices and not target) or any(type(uuid) is not str for uuid in devices.values()):
        raise SettingsError("KHAI_WORKER_GPU_MAP must map GPU indices to full UUIDs")
    image = environment.get("KHAI_WORKER_IMAGE", "").strip()
    root = environment.get("KHAI_WORKER_GPU_ROOT", "").strip()
    images = field("KHAI_WORKER_IMAGES", list, "[]")
    if target:
        if image or root or environment.get("KHAI_WORKER_MOUNT_ROOTS", "").strip():
            raise SettingsError("OpenShell targets do not accept script profiles or mount roots")
        if not images or len(set(images)) != len(images) or any(not pinned_image(item) for item in images):
            raise SettingsError("Set KHAI_WORKER_IMAGES to distinct digest-pinned target images")
        return {
            "schema_version": OPENSHELL_TARGET_SCHEMA_VERSION,
            "runtime": "openshell-target",
            "gpu_devices": devices,
            "images": images,
        }
    if bool(image) != bool(root) or (image and not pinned_image(image)):
        raise SettingsError("Set KHAI_WORKER_GPU_ROOT with a digest-pinned KHAI_WORKER_IMAGE")
    roots = field("KHAI_WORKER_MOUNT_ROOTS", list, "[]")
    if (
        not (image or images or targets) or any(not pinned_image(item) for item in images)
        or bool(roots) != bool(images)
    ):
        raise SettingsError("Configure a script, training or target profile with digest-pinned images")
    document = {
        "schema_version": OPENSHELL_GPU_SCHEMA_VERSION,
        "runtime": "openshell-gpu",
        "gpu_devices": devices,
        "images": images,
        "mount_roots": [str(_absolute(path, "KHAI_WORKER_MOUNT_ROOTS")) for path in roots],
    }
    if image:
        document.update(script_image=image, script_root=str(_absolute(root, "KHAI_WORKER_GPU_ROOT")))
    return document


def _openshell_transport(environment: Mapping[str, str]) -> dict:
    """Plain WebSockets require an explicit trusted-network choice on this worker."""
    mode = environment.get("KHAI_WORKER_TRANSPORT", "mtls").strip().lower()
    fields = ("tls_ca", "tls_cert", "tls_key")
    has_tls = any(environment.get(f"KHAI_WORKER_{field.upper()}", "").strip() for field in fields)
    if "KHAI_WORKER_TRANSPORT" not in environment and not has_tls:
        raise SettingsError("Set KHAI_WORKER_TRANSPORT=ws on a trusted network or configure mutual TLS")
    if mode == "ws":
        if has_tls:
            raise SettingsError("KHAI_WORKER_TRANSPORT=ws cannot be combined with worker TLS settings")
        return {"transport": "ws"}
    if mode != "mtls":
        raise SettingsError("KHAI_WORKER_TRANSPORT must be ws or mtls")
    tls = {}
    for field in fields:
        name = f"KHAI_WORKER_{field.upper()}"
        tls[field] = str(_absolute(environment.get(name, "").strip(), name))
    if len(set(tls.values())) != len(tls):
        raise SettingsError("Worker TLS files must have distinct paths")
    return tls  # Existing OpenShell documents without a transport field always require mTLS.


def _openshell_settings(environment: Mapping[str, str], *, targets: bool) -> dict:
    """Keep OpenShell workers separate from Docker workers, including at setup."""
    for name in ("KHAI_DOCKER_ENDPOINT", "KHAI_REQUIRED_GPU_DEVICES"):
        if environment.get(name, "").strip():
            raise SettingsError(f"{name} is unsupported for OpenShell workers")
    transport = _openshell_transport(environment)
    if environment["KHAI_WORKER_RUNTIME"] in ("openshell-gpu", "openshell-target"):
        return {**_gpu_settings(environment, targets=targets), **transport}
    image = environment.get("KHAI_WORKER_IMAGE", "").strip()
    if not pinned_image(image):
        raise SettingsError("KHAI_WORKER_IMAGE must name an image pinned by SHA-256 digest")
    return {
        "schema_version": OPENSHELL_SCHEMA_VERSION,
        "runtime": "openshell",
        "image": image,
        **transport,
    }


def worker_document(environment: Mapping[str, str], *, hostname: str) -> dict:
    """Build a Docker or OpenShell worker.json from environment settings and defaults.

    ``KHAI_TARGET_ROOT``, ``KHAI_HOST`` and ``KHAI_HOST_PORT`` are required. Identities fall
    back to ``hostname``; the state directory and the data directory (the one mount root, where
    containers may mount and transfers keep their files) derive from the target root.
    For Docker, ``KHAI_HOST_TLS`` or one of ``HOST_TLS_VARIABLES`` enables the encrypted channel. It
    checks the gateway's certificate with its copy of ``KHAI_HOST_CA_FILE`` and against
    ``KHAI_HOST_CERTIFICATE_NAME``.
    OpenShell uses its own explicit ws or mutual TLS settings.
    Raises :class:`SettingsError` with a message naming the variable at fault.
    """
    missing = [name for name in REQUIRED_VARIABLES if not str(environment.get(name, "")).strip()]
    if missing:
        raise SettingsError(f"Set {', '.join(missing)} before running setup")
    _refuse_retired(environment)
    target_images = _target_images(environment)
    runtime = environment.get("KHAI_WORKER_RUNTIME", "docker")
    if runtime not in ("docker", "openshell", "openshell-gpu", "openshell-target"):
        raise SettingsError(
            "KHAI_WORKER_RUNTIME must be docker, openshell, openshell-gpu or openshell-target"
        )
    if runtime not in ("openshell-gpu", "openshell-target"):
        for name in ("GPU_MAP", "GPU_ROOT", "IMAGES", "MOUNT_ROOTS"):
            if environment.get(f"KHAI_WORKER_{name}", "").strip():
                raise SettingsError(f"KHAI_WORKER_{name} requires KHAI_WORKER_RUNTIME=openshell-gpu")
    target_root = _absolute(environment["KHAI_TARGET_ROOT"].strip(), "KHAI_TARGET_ROOT")
    # The worker's working directory is the target root. Only its data folder may be mounted into a
    # container (and is the data directory): the root also holds the worker's environment, state and
    # configuration, which no container may reach.
    data_dir = str(target_root / MOUNT_ROOT_NAME)
    document = {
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
        "host": _reachable_address(environment["KHAI_HOST"].strip()),
        "host_port": _port(environment["KHAI_HOST_PORT"]),
    }
    capacity = (environment.get("KHAI_MAX_ACTIVE_PROJECTS") or "").strip()
    if capacity:
        document["max_active_projects"] = _project_capacity(capacity)
    forward = (environment.get("KHAI_FORWARD_JOB_OUTPUT") or "").strip()
    tls = _host_tls(environment, target_root)
    if runtime in ("openshell", "openshell-gpu", "openshell-target"):
        if tls is not None:
            raise SettingsError("KHAI_HOST_TLS and gateway certificate settings are for Docker workers only")
        if forward and _switch(forward, "KHAI_FORWARD_JOB_OUTPUT"):
            raise SettingsError("KHAI_FORWARD_JOB_OUTPUT must be off for OpenShell workers")
        profile = _openshell_settings(environment, targets=bool(target_images))
        if target_images:
            profile.update(schema_version=OPENSHELL_MIXED_SCHEMA_VERSION, target_images=target_images)
        if runtime == "openshell":
            document.setdefault("max_active_projects", DEFAULT_OPENSHELL_PROJECTS)
        elif runtime == "openshell-target":
            capacity = DEFAULT_OPENSHELL_PROJECTS + len(profile["gpu_devices"])
            document.setdefault("max_active_projects", capacity)
        return {**document, **profile}
    if environment.get("KHAI_WORKER_TRANSPORT", "ws").strip().lower() != "ws":
        raise SettingsError("Docker workers require KHAI_WORKER_TRANSPORT=ws")
    for name in ("KHAI_WORKER_IMAGE", "KHAI_WORKER_TLS_CA", "KHAI_WORKER_TLS_CERT", "KHAI_WORKER_TLS_KEY"):
        if environment.get(name, "").strip():
            raise SettingsError(f"{name} requires KHAI_WORKER_RUNTIME=openshell")
    if tls is not None:
        document["host_tls"] = tls
    document.update(
        schema_version=SCHEMA_VERSION,
        docker_endpoint=(environment.get("KHAI_DOCKER_ENDPOINT") or DEFAULT_DOCKER_ENDPOINT).strip(),
        allowed_mount_roots=[data_dir],
        data_dir=data_dir,
    )
    gpus = (environment.get("KHAI_REQUIRED_GPU_DEVICES") or "").strip()
    if gpus:
        document["required_gpu_devices"] = [item.strip() for item in gpus.split(",") if item.strip()]
    if forward:  # unset: a Docker worker forwards its Jobs' output to its own log
        document["forward_job_output"] = _switch(forward, "KHAI_FORWARD_JOB_OUTPUT")
    return document
