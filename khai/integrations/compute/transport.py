# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transport interface and common bounded timing; transport loss isn't cancellation."""

import math
from typing import Protocol

from khai.core.contracts.workers import WorkerReply, WorkerRequest
from khai.core.errors import ValidationError
from khai.integrations.compute.delivery import RequestNotSentCancelled as RequestNotSentCancelled
from khai.integrations.compute.delivery import RequestNotSentError as RequestNotSentError

MAX_FRAME_BYTES = 1_048_576


class WorkerTransport(Protocol):
    """One correlated command/reply exchange; no implicit execution retries."""

    async def call(self, request: WorkerRequest) -> WorkerReply: ...


def validate_timeout(value: float) -> None:
    """Reject disabled or non-finite operation deadlines."""
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValidationError("invalid_transport_timeout", "Timeout must be finite and positive")


def reconnect_delay(attempt: int, base_seconds: float) -> float:
    """Return a capped delay; reconnect continues until the owning service stops."""
    return min(base_seconds * 2 ** min(attempt - 1, 30), max(30, base_seconds))
