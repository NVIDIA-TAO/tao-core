# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""WorkerListenerConfig: where the host accepts worker connections, and how workers log in (child of
AppConfig)."""

import ipaddress
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from khai.core.errors import ValidationError
from khai.integrations.compute.tls import HostCertificate
from khai.integrations.compute.workers.settings import TOKEN_FILE_NAME

from khai.apps.config.workspace import workspace_directory

DEFAULT_WORKER_LISTENER_HOST = "0.0.0.0"
DEFAULT_WORKER_LISTENER_PORT = 2333
DEFAULT_OBJECT_URL_EXPIRY_SECONDS = 900
MIN_OBJECT_URL_EXPIRY_SECONDS = 60
MAX_OBJECT_URL_EXPIRY_SECONDS = 7 * 24 * 60 * 60
KEYS_FILE_NAME = "worker-keys.json"
CERTIFICATE = "KHAI_WORKER_LISTENER_CERTIFICATE"
CERTIFICATE_KEY = "KHAI_WORKER_LISTENER_KEY"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True, kw_only=True)
class WorkerListenerConfig:
    """Address of the worker channel, whether it is encrypted, and what workers log in with.

    Without ``certificate`` the channel is plain text, so expose it only on a trusted network. Every
    worker then logs in with the one token in ``token_file``, which the gateway makes at its first
    start. With a certificate the channel is encrypted, and each worker logs in with a key of its own,
    which ``keys_file`` knows. Both files are in the gateway's working folder.

    Port 0 selects a free port. ``object_url_expiry_seconds`` is how long the presigned URLs signed for
    workers' transfer Jobs stay valid.
    """

    token_file: Path
    certificate: HostCertificate | None = None
    host: str = DEFAULT_WORKER_LISTENER_HOST
    port: int = DEFAULT_WORKER_LISTENER_PORT
    object_url_expiry_seconds: int = DEFAULT_OBJECT_URL_EXPIRY_SECONDS

    def __post_init__(self) -> None:
        if not isinstance(self.token_file, Path):
            raise ValidationError("invalid_config", "The worker listener needs the file with the login token")
        if not isinstance(self.certificate, (HostCertificate, type(None))):
            raise ValidationError("invalid_config", "The certificate of the worker listener is not one")
        try:
            address = ipaddress.ip_address(self.host) if type(self.host) is str else None
        except ValueError:
            address = None
        if address is None or address.is_multicast:
            raise ValidationError(
                "invalid_config",
                "worker listener host must be an IP address; use 0.0.0.0 for every interface",
            )
        if type(self.port) is not int or not 0 <= self.port < 65536:
            raise ValidationError("invalid_config", "worker listener port must be between 0 and 65535")
        expiry = self.object_url_expiry_seconds
        if type(expiry) is not int or not (
            MIN_OBJECT_URL_EXPIRY_SECONDS <= expiry <= MAX_OBJECT_URL_EXPIRY_SECONDS
        ):
            raise ValidationError(
                "invalid_config",
                f"KHAI_OBJECT_URL_EXPIRY_SECONDS must be {MIN_OBJECT_URL_EXPIRY_SECONDS}.."
                f"{MAX_OBJECT_URL_EXPIRY_SECONDS}",
            )

    @property
    def keys_file(self) -> Path:
        """The file that knows the keys of the workers on an encrypted channel."""
        return self.token_file.with_name(KEYS_FILE_NAME)

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "WorkerListenerConfig | None":
        """Read KHAI_WORKER_LISTENER_ENABLED, _ADDRESS, _PORT, _CERTIFICATE, _KEY and
        KHAI_OBJECT_URL_EXPIRY_SECONDS.

        Returns None when the listener is disabled.
        """
        if not _enabled(environment):
            return None
        return cls(
            token_file=worker_token_file(environment),
            certificate=host_certificate(environment),
            host=environment.get("KHAI_WORKER_LISTENER_ADDRESS", DEFAULT_WORKER_LISTENER_HOST),
            port=_integer(environment, "KHAI_WORKER_LISTENER_PORT", DEFAULT_WORKER_LISTENER_PORT),
            object_url_expiry_seconds=_integer(
                environment, "KHAI_OBJECT_URL_EXPIRY_SECONDS", DEFAULT_OBJECT_URL_EXPIRY_SECONDS
            ),
        )


def worker_token_file(environment: Mapping[str, str]) -> Path:
    """The file with the login token of the site's workers: ``worker-token`` in the working folder."""
    return workspace_directory(environment) / TOKEN_FILE_NAME


def worker_keys_file(environment: Mapping[str, str]) -> Path:
    """The file that knows the keys of the site's workers: ``worker-keys.json`` in the working folder."""
    return worker_token_file(environment).with_name(KEYS_FILE_NAME)


def host_certificate(environment: Mapping[str, str]) -> HostCertificate | None:
    """The certificate that makes the worker channel encrypted, with its private key; None: the channel is
    plain text. A relative path is below the working folder, the only one that a gateway in a container
    or a sandbox sees. It reads neither file."""
    files = [environment.get(name, "").strip() for name in (CERTIFICATE, CERTIFICATE_KEY)]
    if not any(files):
        return None
    if not all(files):
        raise ValidationError(
            "invalid_config", f"{CERTIFICATE} and {CERTIFICATE_KEY} go together: give both files or neither"
        )
    certificate, key = (workspace_directory(environment) / file for file in files)
    return HostCertificate(certificate=certificate, key=key)


def _integer(environment: Mapping[str, str], name: str, default: int) -> int:
    try:
        return int(environment.get(name, default))
    except ValueError:
        raise ValidationError("invalid_config", f"{name} must be an integer") from None


def _enabled(environment: Mapping[str, str]) -> bool:
    value = environment.get("KHAI_WORKER_LISTENER_ENABLED", "true").strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValidationError("invalid_config", "KHAI_WORKER_LISTENER_ENABLED must be true or false")
