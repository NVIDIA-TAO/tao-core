# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned failure evidence, separate from basic exception construction."""

from dataclasses import dataclass, field
from typing import Any, Mapping

from khai.core._exceptions import ErrorCategory, ValidationError
from khai.core.contracts._wire import WireRecord


@dataclass(frozen=True, kw_only=True)
class ErrorInfo(WireRecord):
    """Serializable failure evidence. Callers must exclude secrets and raw SDK errors."""

    code: str
    message: str
    category: ErrorCategory
    retryable: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)

    def _validate(self) -> None:
        for value in (self.code, self.message):
            if type(value) is not str or not value.strip():
                raise ValidationError("invalid_error", "Error code and message must be non-empty strings")
