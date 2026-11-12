# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ServerConfig: where the gateway listens and where the CLI connects; loopback only."""

import ipaddress
from dataclasses import dataclass
from typing import Mapping

from khai.core.errors import ValidationError

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8650


def _require_loopback(host: str) -> None:
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise ValidationError(
            "gateway_host_not_loopback",
            "The gateway binds loopback addresses only until TLS and remote authentication exist",
        )


@dataclass(frozen=True, kw_only=True)
class ServerConfig:
    """Gateway address shared by ``gateway serve`` (listen) and the client commands (connect).

    Needs no database, agent or model settings, so client commands can build it alone.
    """

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    def __post_init__(self) -> None:
        _require_loopback(self.host)
        if type(self.port) is not int or not 0 < self.port < 65536:
            raise ValidationError("invalid_config", "port must be between 1 and 65535")

    @property
    def base_url(self) -> str:
        """Gateway URL the CLI connects to."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "ServerConfig":
        """Read KHAI_GATEWAY_HOST and KHAI_GATEWAY_PORT."""
        try:
            port = int(environment.get("KHAI_GATEWAY_PORT", DEFAULT_PORT))
        except ValueError:
            raise ValidationError("invalid_config", "KHAI_GATEWAY_PORT must be an integer") from None
        return cls(host=environment.get("KHAI_GATEWAY_HOST", DEFAULT_HOST), port=port)
