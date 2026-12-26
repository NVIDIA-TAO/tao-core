# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Servers outside KHAI that steps call, such as a vision model or an image generator.

A step card names them (``network: [vision_model]``, ``secrets: [vision_model]``), and the site says where
they are and which key they take. The program of a ``command:`` step reads them from its environment:

    VISION_MODEL_URL       the server's address, as the program's container reaches it
    VISION_MODEL_MODEL     the model to ask for, when the site names one
    VISION_MODEL_KEY_ENV   the environment variable that holds the key, when the card asks for it

The key itself is never part of a request: the worker asks the gateway for it when the program starts.
"""

import ipaddress
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from khai.core.contracts.jobs import HOST_GATEWAY_ALIAS
from khai.core.contracts.worker_channels import WorkerRegistration, same_machine
from khai.core.workflow.cards import NO_NETWORK
from khai.core.workflow.names import Cause
from khai.harness.workflow.steps import StepFailed


@dataclass(frozen=True)
class Service:
    """One server: its base URL, the model it serves, and the name of the environment variable that holds its
    key (None: it is called without one)."""

    url: str
    model: str | None = None
    key: str | None = None


class Services:
    """The servers that a plan calls, by the name that cards use. ``machine_id``: the gateway's machine
    (``machine_identity``), whose own servers only containers on the same machine reach."""

    def __init__(self, services: Mapping[str, Service] | None = None, machine_id: str | None = None) -> None:
        self.services, self.machine_id = dict(services or {}), machine_id

    def environment(
        self, requirements: Mapping[str, Any], worker: WorkerRegistration
    ) -> tuple[dict[str, str], tuple[str, ...]]:
        """What a program is told about the servers that its card lists, and the names of the keys it gets."""
        listed = requirements.get("network", NO_NETWORK)
        told: dict[str, str] = {}
        keys: list[str] = []
        for name in () if listed == NO_NETWORK else listed:
            service = self.services.get(name)
            if service is None:
                raise StepFailed(
                    Cause.BAD_REQUEST, f"This site has no server named {name}", {"service": name}
                )
            prefix = name.upper().replace("-", "_")
            told[f"{prefix}_URL"] = self.reached(service.url, worker)
            if service.model is not None:
                told[f"{prefix}_MODEL"] = service.model
            if service.key is not None and name in requirements.get("secrets", ()):
                told[f"{prefix}_KEY_ENV"] = service.key
                keys.append(service.key)
        return told, tuple(dict.fromkeys(keys))

    def reached(self, url: str, worker: WorkerRegistration) -> str:
        """``url`` as a container on ``worker`` reaches it. ``StepFailed`` (``worker_not_ready``) for a server
        on the gateway's own machine when the worker is not known to be on that machine too."""
        if not loopback_url(url):
            return url
        if same_machine(worker, self.machine_id):
            return container_url(url)
        raise StepFailed(
            Cause.WORKER_NOT_READY,
            f"{url} is a server on the gateway's own machine, which the worker {worker.worker_id} does not"
            " reach. Set an address that every worker reaches, such as the machine's IP address",
            {"worker_id": worker.worker_id, "url": url},
        )


def loopback_url(url: str) -> bool:
    """Whether ``url``'s host is this machine's own (``localhost``, a loopback address): from inside a
    container that is the container itself, not the machine."""
    try:
        host = urlsplit(str(url)).hostname or ""
    except ValueError:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def container_url(url: str) -> str:
    """``url`` as a container on the same machine reaches it: a loopback host (``loopback_url``) replaced by
    ``HOST_GATEWAY_ALIAS``, the scheme, port, path and query kept; any other URL unchanged."""
    if not loopback_url(url):
        return url
    parts = urlsplit(str(url))
    port = f":{parts.port}" if parts.port is not None else ""
    return parts._replace(netloc=f"{HOST_GATEWAY_ALIAS}{port}").geturl()


__all__ = ["Service", "Services", "container_url", "loopback_url"]
