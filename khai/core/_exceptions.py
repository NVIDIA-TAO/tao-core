# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Basic coded failures independent of contract serialization at import/construction time."""

from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping

from khai.core._json import freeze_json

if TYPE_CHECKING:
    from khai.core.contracts.error_info import ErrorInfo


class ErrorCategory(str, Enum):
    VALIDATION = "validation"
    CAPABILITY = "capability"
    BUDGET_EXCEEDED = "budget_exceeded"
    SCHEMA_VERSION = "schema_version"
    CONFLICT = "conflict"
    NOT_FOUND = "not_found"
    CANCELLED = "cancelled"
    PROVIDER = "provider"
    INTERNAL = "internal"


class KhaiError(Exception):
    """Expected domain failure with details already safe to expose to callers."""

    category = ErrorCategory.INTERNAL

    def __init__(
        self, code: str, message: str, details: Mapping[str, Any] | None = None, *, retryable: bool = False
    ) -> None:
        for name, value in (("code", code), ("message", message)):
            if type(value) is not str or not value.strip():
                raise ValidationError("invalid_error", "Expected a non-empty error field", {"field": name})
        if type(retryable) is not bool:
            raise ValidationError("invalid_error", "Retryability must be a boolean")
        if details is not None and not isinstance(details, Mapping):
            raise ValidationError("invalid_error", "Error details must be an object")
        try:
            self._details = freeze_json(details if details is not None else {})
        except ValueError as error:
            raise ValidationError("invalid_error", "Error details must be finite JSON") from error
        super().__init__(message)
        self._code = code
        self._message = message
        self._retryable = retryable

    @property
    def info(self) -> "ErrorInfo":
        """Build a wire diagnostic only at the serialization boundary."""
        from khai.core.contracts.error_info import ErrorInfo  # cycle: error_info imports the errors

        return ErrorInfo(
            code=self._code,
            message=self._message,
            category=self.category,
            retryable=self._retryable,
            details=self._details,
        )

    @property
    def code(self) -> str:
        return self._code

    @property
    def message(self) -> str:
        return self._message

    @property
    def detail(self) -> Mapping[str, Any]:
        return self._details


class ValidationError(KhaiError, ValueError):
    category = ErrorCategory.VALIDATION


class CapabilityError(KhaiError):
    category = ErrorCategory.CAPABILITY


class BudgetExceeded(KhaiError):
    category = ErrorCategory.BUDGET_EXCEEDED


class SchemaVersionError(ValidationError):
    category = ErrorCategory.SCHEMA_VERSION


class ConflictError(KhaiError):
    category = ErrorCategory.CONFLICT


class NotFoundError(KhaiError):
    category = ErrorCategory.NOT_FOUND


class ProviderError(KhaiError):
    category = ErrorCategory.PROVIDER
