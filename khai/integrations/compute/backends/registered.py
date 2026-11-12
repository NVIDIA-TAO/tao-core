# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute plugin for a worker that enrolled itself with the host listener.

Workers are installed on their own machine by an operator running the setup
script from a checkout; see ``compute/scripts/setup_worker.sh``. Nothing here
provisions a target, reaches a target or starts a process: by the time a plugin
exists the worker has already registered over its own WebSocket connection.
"""

import ipaddress

from khai.core.contracts.scope import AccessScope
from khai.core.errors import ValidationError
from khai.integrations.compute.backends._base import TransportComputePlugin
from khai.integrations.compute.connections import HostWorkerListener
from khai.integrations.compute.transport import WorkerTransport


class RegisteredComputePlugin(TransportComputePlugin):
    """Bind one registered worker to a configured scope and target.

    Supply either a ``listener`` the worker registered with or an injected
    ``transport``, never both. ``require_loopback`` refuses a listener bound to
    a routable interface, for compositions that intend a same-host worker. A
    listener that signs object URLs also lets this worker run transfer Jobs.
    """

    def __init__(
        self,
        scope: AccessScope,
        target_id: str,
        *,
        listener: HostWorkerListener | None = None,
        worker_id: str | None = None,
        transport: WorkerTransport | None = None,
        require_loopback: bool = False,
    ) -> None:
        if (listener is None) == (transport is None):
            raise ValidationError(
                "invalid_compute_transport", "Configure a listener or injected transport"
            )
        self.listener = listener
        self.worker_id = worker_id
        if listener is None:
            if worker_id is not None:
                raise ValidationError(
                    "invalid_compute_transport", "Worker identity requires a host listener"
                )
        else:
            if require_loopback and not ipaddress.ip_address(listener.bind_host).is_loopback:
                raise ValidationError(
                    "invalid_local_worker_transport", "Local workers require a loopback listener"
                )
            if not listener.open_enrollment:
                binding = listener.binding(worker_id)
                if binding.scope != scope or binding.target_id != target_id:
                    raise ValidationError(
                        "compute_binding_mismatch", "Worker binding does not match plugin"
                    )
            transport = listener.transport(worker_id)
        super().__init__(scope, target_id, transport)
