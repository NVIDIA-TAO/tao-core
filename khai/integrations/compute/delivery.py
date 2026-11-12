# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local delivery evidence and lossless reconstruction of typed remote errors.

The not-sent types are local transport evidence, never inferred from a generic
remote error, timeout or missing journal entry.
"""

import asyncio

from khai.core.errors import (
    BudgetExceeded,
    CapabilityError,
    ConflictError,
    ErrorCategory,
    ErrorInfo,
    KhaiError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)


class RequestNotSentError(ProviderError):
    """The transport proves this request never entered its outbound channel."""


class RequestNotSentCancelled(asyncio.CancelledError):
    """Cancellation before the request entered the outbound channel."""


class RequestNotAdmittedError(ProviderError):
    """A correlated worker reply proves this attempt was refused before dispatch.

    This is not a durable rejection of the Job identity or proof that a different
    attempt did not execute. Controllers may reset only the matching attempt.
    """


def error_from_info(info: ErrorInfo) -> KhaiError:
    """Reconstruct a typed failure without dropping category or retry metadata."""
    errors = {
        ErrorCategory.VALIDATION: ValidationError,
        ErrorCategory.CAPABILITY: CapabilityError,
        ErrorCategory.BUDGET_EXCEEDED: BudgetExceeded,
        ErrorCategory.SCHEMA_VERSION: SchemaVersionError,
        ErrorCategory.CONFLICT: ConflictError,
        ErrorCategory.NOT_FOUND: NotFoundError,
        ErrorCategory.PROVIDER: ProviderError,
    }
    error = errors.get(info.category, KhaiError)(
        info.code, info.message, info.details, retryable=info.retryable
    )
    error.category = info.category
    return error
