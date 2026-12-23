# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted-network worker registration and JSON-RPC over plaintext WebSockets.

The host listens; local and remote workers connect back over INET. Binding
labels partition traffic; they provide no
authentication. A listener without configured bindings accepts any well-formed
worker registration and applies no scope or target partitioning to its requests.
Accepted operations survive connection loss and are never replayed.

Besides registration and heartbeats, a worker sends two other requests: it asks the
host to sign an object URL for a transfer of the Job it runs (``worker.resolve_object_url``),
and for the value of a credential of a Job whose operation it starts
(``worker.resolve_credential``).

The host and worker halves live in ``connection_host`` and ``connection_worker``; their
shared limits and helpers live in ``connection_common``. Every name stays importable here.
"""

from khai.integrations.compute.connection_common import (  # noqa: F401  (kept importable here)
    _CONNECT_FAILURE_LOG_INTERVAL_SECONDS,
    _CREDENTIAL_NAME,
    _HOST_REQUESTS,
    _MAX_PENDING_CONTACTS,
    _MAX_PENDING_CREDENTIALS,
    _MAX_PENDING_OBJECT_URLS,
    _MAX_PENDING_REQUESTS,
    _SEND_QUEUE_HEADROOM,
    _WORKER_METHODS,
    CREDENTIAL_METHOD,
    DEFAULT_CREDENTIAL_WAIT_SECONDS,
    DEFAULT_OBJECT_URL_WAIT_SECONDS,
    OBJECT_URL_METHOD,
    WorkerBinding,
    _address,
    _credential_unavailable,
    _failure_reason,
    _is_heartbeat_ack,
    _library,
    _limit,
    _object_url_unavailable,
    _port,
    _require_request_binding,
    _settle_resource_task,
    _text,
    _unavailable,
)
from khai.integrations.compute.connection_host import (  # noqa: F401  (kept importable here)
    HostWorkerListener,
    _HostConnection,
    _RegisteredTransport,
)
from khai.integrations.compute.connection_worker import (  # noqa: F401  (kept importable here)
    WorkerConnection,
    _Uplink,
)
