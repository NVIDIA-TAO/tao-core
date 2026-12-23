# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sanitized KHAI storage errors: translate boto3/botocore failures and name lifecycle conflicts.

botocore messages can carry endpoints, request ids and account details, so they are
never copied: only a fixed message, the operation name and a validated S3 error code
reach the caller. Translated errors are raised after the ``except`` block, so neither
``__cause__`` nor ``__context__`` keeps the SDK exception or a local path reachable.
botocore is imported lazily so fake clients work without the SDK.
"""

import re
import threading
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any, TypeVar

from khai.core.errors import ConflictError, KhaiError, NotFoundError, ProviderError, ValidationError
from khai.integrations.storage.s3_worker import TransferCancelled

_Result = TypeVar("_Result")

_S3_CODE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_OBJECT_OPERATIONS = frozenset({"download"})
_BUCKET_PROBE_OPERATIONS = frozenset({"create_storage", "list"})
_MISSING_OBJECT_CODES = frozenset({"NoSuchKey", "NotFound", "404"})
_MISSING_BUCKET_CODES = frozenset({"NoSuchBucket"})
_AMBIGUOUS_MISSING_CODES = frozenset({"NotFound", "404"})
_ACCESS_DENIED_CODES = frozenset(
    {
        "AccessDenied",
        "403",
        "InvalidAccessKeyId",
        "SignatureDoesNotMatch",
        "ExpiredToken",
        "InvalidToken",
        "BucketAlreadyExists",
    }
)
_UNAVAILABLE_CODES = frozenset(
    {
        "SlowDown",
        "RequestTimeout",
        "Throttling",
        "ThrottlingException",
        "RequestLimitExceeded",
        "ServiceUnavailable",
        "InternalError",
    }
)
_THROTTLED_STATUS = 429
_FIRST_SERVER_ERROR_STATUS = 500


@lru_cache(maxsize=1)
def _connectivity_error_types() -> tuple[type[BaseException], ...]:
    try:
        from botocore import exceptions  # optional: s3
    except ImportError:
        return ()
    return (
        exceptions.EndpointConnectionError,
        exceptions.ConnectTimeoutError,
        exceptions.ReadTimeoutError,
        exceptions.ConnectionClosedError,
    )


def _causal_chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and all(current is not seen for seen in chain):
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _response_of(error: BaseException) -> Mapping[str, Any] | None:
    response = getattr(error, "response", None)
    return response if isinstance(response, Mapping) else None


def _code_and_status(error: BaseException) -> tuple[str | None, int | None]:
    for candidate in _causal_chain(error):
        response = _response_of(candidate)
        if response is None:
            continue
        detail = response.get("Error")
        code = detail.get("Code") if isinstance(detail, Mapping) else None
        metadata = response.get("ResponseMetadata")
        status = metadata.get("HTTPStatusCode") if isinstance(metadata, Mapping) else None
        return (str(code) if code is not None else None), (status if type(status) is int else None)
    return None, None


def s3_error_code(error: BaseException) -> str | None:
    """Return the S3 error code found on ``error`` or its causes, if any."""
    return _code_and_status(error)[0]


def _is_connectivity_error(error: BaseException) -> bool:
    types = _connectivity_error_types()
    return bool(types) and any(isinstance(item, types) for item in _causal_chain(error))


def _details(operation: str, code: str | None) -> dict[str, str]:
    details = {"operation": operation}
    if code is not None and _S3_CODE.fullmatch(code):
        details["s3_code"] = code
    return details


def _is_transient(code: str | None, status: int | None) -> bool:
    if code in _UNAVAILABLE_CODES:
        return True
    return status is not None and (status == _THROTTLED_STATUS or status >= _FIRST_SERVER_ERROR_STATUS)


def _missing_resource(code: str | None, operation: str) -> NotFoundError | None:
    details = _details(operation, code)
    if code in _MISSING_BUCKET_CODES:
        return NotFoundError("storage_bucket_missing", "The storage bucket does not exist", details)
    if code in _AMBIGUOUS_MISSING_CODES and operation in _BUCKET_PROBE_OPERATIONS:
        return NotFoundError("storage_bucket_missing", "The storage bucket does not exist", details)
    if code in _MISSING_OBJECT_CODES and operation in _OBJECT_OPERATIONS:
        return NotFoundError("storage_object_not_found", "The storage object does not exist", details)
    return None


def map_s3_error(error: BaseException, operation: str) -> KhaiError:
    """Return the sanitized KHAI error for a failure of ``operation``.

    Errors that are already KHAI errors pass through unchanged. The result never
    contains botocore's message, request ids, endpoints or credentials.
    """
    if isinstance(error, KhaiError):
        return error
    code, status = _code_and_status(error)
    details = _details(operation, code)
    missing = _missing_resource(code, operation)
    if missing is not None:
        return missing
    if code in _ACCESS_DENIED_CODES:
        return ProviderError(
            "storage_access_denied", "The storage provider denied access", details, retryable=False
        )
    if _is_transient(code, status) or (code is None and _is_connectivity_error(error)):
        return ProviderError(
            "storage_unavailable",
            "The storage provider is temporarily unavailable",
            details,
            retryable=True,
        )
    return ProviderError(
        "storage_transfer_failed", "The storage operation failed", details, retryable=False
    )


def call_provider(operation: str, action: Callable[[], _Result], cancel: threading.Event) -> _Result:
    """Run one SDK step of ``operation`` and translate any failure into a sanitized error.

    A failure after cancellation was requested becomes :class:`TransferCancelled`.
    """
    try:
        return action()
    except Exception as error:
        failure = TransferCancelled() if cancel.is_set() else map_s3_error(error, operation)
    raise failure


def local_io(operation: str, action: Callable[[], _Result]) -> _Result:
    """Run a local filesystem step of a transfer; an ``OSError`` becomes a sanitized failure."""
    try:
        return action()
    except OSError:
        pass
    raise ProviderError(
        "storage_transfer_failed",
        "Local file access failed during the transfer",
        {"operation": operation},
        retryable=False,
    )


def invalid_path(operation: str) -> ValidationError:
    """Return the error for a local source or destination that cannot be used."""
    return ValidationError(
        "invalid_storage_path",
        "The local path is not a usable regular file or destination directory",
        {"operation": operation},
    )


def limit_exceeded(operation: str) -> ValidationError:
    """Return the error for an object larger than the configured size limit."""
    return ValidationError(
        "storage_limit_exceeded",
        "The object exceeds the configured size limit",
        {"operation": operation},
    )


def size_mismatch(operation: str) -> ProviderError:
    """Return the error for a transfer whose byte count differs from the stored object."""
    return ProviderError(
        "storage_transfer_failed",
        "The transferred size does not match the stored object",
        {"operation": operation},
        retryable=False,
    )


def invalid_response(operation: str) -> ProviderError:
    """Return the error for a provider answer that lacks required object metadata."""
    return ProviderError(
        "storage_transfer_failed",
        "The storage provider returned an invalid response",
        {"operation": operation},
        retryable=False,
    )


def not_ready(code: str, operation: str) -> ConflictError:
    """Return a lifecycle conflict with a fixed message for a stable ``code``."""
    messages = {
        "storage_already_initialized": "Storage is already initialized",
        "storage_closed": "Storage is closed",
    }
    return ConflictError(code, messages[code], {"operation": operation})
