# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Presigned S3 requests: GET, PUT or list a bucket's objects without holding its credentials.

Signing is local: botocore computes a SigV4 query-string signature from the configured
credentials, region and endpoint, and nothing contacts the endpoint, so a host can sign
URLs without network access to the storage. A presigned URL is a bearer credential until
it expires: it is hidden from ``repr`` and must never be logged.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any

from khai.core.contracts.storage_objects import normalize_storage_directory, validate_storage_key
from khai.core.errors import ProviderError, ValidationError
from khai.integrations.storage.s3_client import build_boto3_client, close_client
from khai.integrations.storage.s3_config import S3StorageConfig

# SigV4 presigned URLs are valid for at most seven days.
MAX_PRESIGN_SECONDS = 7 * 24 * 60 * 60
LIST_PAGE_KEYS = 1000


class PresignOperation(str, Enum):
    """The S3 request a presigned URL performs."""

    GET_OBJECT = "get_object"
    PUT_OBJECT = "put_object"
    LIST_OBJECTS = "list_objects_v2"


_HTTP_METHODS = {
    PresignOperation.GET_OBJECT: "GET",
    PresignOperation.PUT_OBJECT: "PUT",
    PresignOperation.LIST_OBJECTS: "GET",
}


def _invalid(field_name: str) -> ValidationError:
    return ValidationError("invalid_presign_request", "Invalid presign request", {"field": field_name})


@dataclass(frozen=True, kw_only=True)
class PresignRequest:
    """What to sign: one object for GET or PUT, or one page of a prefix listing.

    For LIST, ``key`` is the prefix ("" or ending in "/") and ``continuation`` the token of the
    previous page, if any; a page holds at most ``LIST_PAGE_KEYS`` keys.
    """

    operation: PresignOperation
    key: str
    expires_seconds: int
    continuation: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.operation, PresignOperation):
            raise _invalid("operation")
        if type(self.expires_seconds) is not int or not 1 <= self.expires_seconds <= MAX_PRESIGN_SECONDS:
            raise _invalid("expires_seconds")
        if self.operation is PresignOperation.LIST_OBJECTS:
            if normalize_storage_directory(self.key) != self.key:
                raise _invalid("key")
            if self.continuation is not None and (
                type(self.continuation) is not str or not self.continuation.strip()
            ):
                raise _invalid("continuation")
        else:
            validate_storage_key(self.key)
            if self.continuation is not None:
                raise _invalid("continuation")

    @property
    def http_method(self) -> str:
        return _HTTP_METHODS[self.operation]

    def parameters(self, bucket: str) -> dict[str, Any]:
        """The SDK parameters of this request for ``bucket``."""
        if self.operation is not PresignOperation.LIST_OBJECTS:
            return {"Bucket": bucket, "Key": self.key}
        parameters: dict[str, Any] = {"Bucket": bucket, "MaxKeys": LIST_PAGE_KEYS}
        if self.key:
            parameters["Prefix"] = self.key
        if self.continuation is not None:
            parameters["ContinuationToken"] = self.continuation
        return parameters


@dataclass(frozen=True)
class PresignedRequest:
    """A signed request: its HTTP method, URL (a bearer credential) and UTC expiry."""

    method: str
    url: str = field(repr=False)
    expires_at: str


def presign(client: Any, bucket: str, request: PresignRequest) -> PresignedRequest:
    """Sign ``request`` for ``bucket`` with a boto3 ``client``; local and blocking.

    Raises ``storage_presign_failed`` without echoing the request when the SDK refuses it.
    """
    from botocore.exceptions import BotoCoreError, ClientError  # optional: s3

    expires = datetime.now(timezone.utc) + timedelta(seconds=request.expires_seconds)
    try:
        url = client.generate_presigned_url(
            request.operation.value,
            Params=request.parameters(bucket),
            ExpiresIn=request.expires_seconds,
            HttpMethod=request.http_method,
        )
    except (BotoCoreError, ClientError):
        raise ProviderError(
            "storage_presign_failed", "The storage request could not be signed"
        ) from None
    return PresignedRequest(
        method=request.http_method,
        url=url,
        expires_at=expires.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    )


class S3Presigner:
    """Sign requests for the bucket of ``config`` without contacting its endpoint.

    The client is built on first use, and the methods block: call them from a worker thread
    in asynchronous code. Safe to share between threads. ``close`` releases the client;
    a later call builds a new one.
    """

    def __init__(
        self,
        config: S3StorageConfig,
        *,
        client_factory: Callable[[S3StorageConfig], Any] = build_boto3_client,
    ) -> None:
        if not isinstance(config, S3StorageConfig):
            raise ValidationError("invalid_storage_config", "Expected an S3StorageConfig")
        self._config = config
        self._client_factory = client_factory
        self._client: Any = None
        self._lock = threading.Lock()

    def presign(self, request: PresignRequest) -> PresignedRequest:
        """Sign ``request`` for this bucket."""
        return presign(self._ready_client(), self._config.bucket, request)

    def close(self) -> None:
        with self._lock:
            client, self._client = self._client, None
        if client is not None:
            close_client(client)

    def _ready_client(self) -> Any:
        with self._lock:
            if self._client is None:
                self._client = self._client_factory(self._config)
            return self._client
