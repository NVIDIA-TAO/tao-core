# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registration identity for worker-initiated host connections.

Presence identifies a connected worker, not Project/container readiness or authentication.
Transport security and connection ownership are implemented by providers.
"""

from dataclasses import dataclass

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty


@dataclass(frozen=True, kw_only=True)
class WorkerRegistration(WireRecord):
    """Configured worker identity and a new identifier for each process lifetime.

    Hosts match these claims against configured enrollment. This is identity
    routing within a trusted environment, not proof of authentication.
    instance_id changes on process restart; Project/Job identities do not.
    """

    worker_id: str
    instance_id: str
    scope: AccessScope
    target_id: str

    def _validate(self) -> None:
        for name in ("worker_id", "instance_id", "target_id"):
            value = getattr(self, name)
            require_non_empty(name, value)
            if len(value) > 256 or any(ord(char) < 32 or ord(char) == 127 for char in value):
                raise ValidationError("invalid_worker_identity", "Worker identity is invalid")
