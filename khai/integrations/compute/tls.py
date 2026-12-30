# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The encrypted worker channel: TLS 1.3 with a certificate of the host.

The host shows its certificate and each worker checks it, so nobody on the network can read the traffic or act
as the host. The host does not check who the worker is: the channel hides the traffic, it is no login.
"""

import ssl
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from khai.core.errors import ProviderError, ValidationError
from khai.integrations.compute.workers.settings import SettingsError, certificate_name


@dataclass(frozen=True, kw_only=True)
class HostCertificate:
    """The certificate that a host shows to its workers, and its private key, as PEM files.

    Certificates between the host's and the one that the workers know belong into ``certificate`` too, after
    the host's own.
    """

    certificate: Path
    key: Path

    def context(self) -> ssl.SSLContext:
        """The host's side of the channel. It reads both files: call it off the event loop."""
        for path in (self.certificate, self.key):
            try:
                path.open("rb").close()
            except OSError:
                raise ProviderError(
                    "worker_certificate_unavailable",
                    f"Cannot read {path}, a file of the encrypted worker channel",
                ) from None
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        try:
            context.load_cert_chain(self.certificate, self.key, password=self._no_passphrase)
        except OSError:  # also what the TLS library raises
            raise ValidationError(
                "invalid_worker_certificate",
                f"{self.certificate} and {self.key} are not a certificate and its private key (PEM)",
            ) from None
        return context

    def _no_passphrase(self) -> NoReturn:
        # Without this, the TLS library asks for the passphrase at the terminal and waits.
        raise ValidationError(
            "invalid_worker_certificate",
            f"{self.key} has a passphrase: the encrypted worker channel needs a key without one",
        )


@dataclass(frozen=True, kw_only=True)
class HostTls:
    """How a worker makes sure that it talks to its own host.

    ``ca_file``: the certificate that signed the host's, or the host's own when it signed itself (PEM);
    without one, those that the worker's machine trusts. ``name``: a name in the host's certificate; without
    one, the certificate must hold the IP address that the worker connects to.
    """

    ca_file: Path | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.name is not None:
            try:
                certificate_name(self.name)
            except (SettingsError, TypeError):
                raise ValidationError(
                    "invalid_worker_configuration", "The name in the host's certificate is invalid"
                ) from None

    def context(self) -> ssl.SSLContext:
        """The worker's side of the channel. It reads the certificates: call it off the event loop."""
        try:
            context = ssl.create_default_context(cafile=None if self.ca_file is None else str(self.ca_file))
        except OSError:
            raise ProviderError(
                "host_ca_unavailable", f"Cannot read a certificate (PEM) from {self.ca_file}"
            ) from None
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        return context


__all__ = ["HostCertificate", "HostTls"]
