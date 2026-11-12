# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Messages of ``worker.resolve_object_url``: a worker asks its host for a presigned URL.

While it runs a Job's transfers, a worker asks its host for a presigned GET, PUT or LIST URL
of an object or prefix, and gets the URL (hidden from ``repr``, never to be logged) with its
expiry, or a typed refusal. Storage credentials never reach the worker. Both
messages use schema version 2, the version of every message on the worker channel.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

from khai.core.contracts.jobs import JobHandle
from khai.core.contracts.wire import WireRecord
from khai.core.contracts.workers import require_request_id
from khai.core.errors import ErrorInfo, ValidationError
from khai.core.validation import require_utc
from khai.integrations.storage.s3_urls import parse_object_url

OBJECT_URL_MESSAGE_VERSION = 2
MAX_CONTINUATION_CHARS = 1024
MAX_PRESIGNED_URL_CHARS = 8192
_PRESIGNED_METHODS = frozenset({"GET", "PUT"})
_FIRST_PRINTABLE = 0x20
_DELETE_CONTROL = 0x7F


def _has_control_character(text: str) -> bool:
    return any(ord(char) < _FIRST_PRINTABLE or ord(char) == _DELETE_CONTROL for char in text)


def _is_http_url(url: str | None) -> bool:
    return (
        url is not None
        and url.startswith(("http://", "https://"))
        and len(url) <= MAX_PRESIGNED_URL_CHARS
        and not _has_control_character(url)
    )


class ObjectAccess(str, Enum):
    """What a worker wants to do with an object URL."""

    READ = "read"
    WRITE = "write"
    LIST = "list"


@dataclass(frozen=True, kw_only=True)
class ObjectUrlRequest(WireRecord):
    """A worker's request to its host for a presigned URL, sent while it runs Job ``job``.

    READ and WRITE name one object; LIST names a prefix and asks for one page of its listing;
    ``continuation`` carries the provider's token for every page after the first. ``job`` names
    the Job whose transfer needs the URL; the host checks only that it belongs to the requesting
    worker's scope and target, not that the Job declared the object.
    """

    WIRE_VERSION: ClassVar[int] = OBJECT_URL_MESSAGE_VERSION

    request_id: str
    job: JobHandle
    url: str
    access: ObjectAccess
    continuation: str | None = None

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_object_url_request")
        if parse_object_url(self.url).is_prefix != (self.access is ObjectAccess.LIST):
            raise ValidationError(
                "invalid_object_url_request", "List a prefix; read or write a single object"
            )
        if self.continuation is None:
            return
        if (
            self.access is not ObjectAccess.LIST
            or not self.continuation.strip()
            or len(self.continuation) > MAX_CONTINUATION_CHARS
            or _has_control_character(self.continuation)
        ):
            raise ValidationError(
                "invalid_object_url_request", "A continuation token belongs to a listing request"
            )


@dataclass(frozen=True, kw_only=True)
class ObjectUrlReply(WireRecord):
    """The host's answer to an ObjectUrlRequest: a presigned request, or why it was refused.

    ``url`` is a bearer credential until ``expires_at``: it is hidden from ``repr`` and must
    never be logged or persisted. ``method`` is the HTTP method it was signed for (GET for
    READ and LIST, PUT for WRITE). A refusal carries only ``error``.
    """

    WIRE_VERSION: ClassVar[int] = OBJECT_URL_MESSAGE_VERSION

    request_id: str
    method: str | None = None
    url: str | None = field(default=None, repr=False)
    expires_at: str | None = None
    error: ErrorInfo | None = None

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_object_url_reply")
        presigned = (self.method, self.url, self.expires_at)
        if self.error is not None:
            if any(value is not None for value in presigned):
                raise ValidationError(
                    "invalid_object_url_reply", "A refusal cannot also carry a presigned URL"
                )
            return
        if (
            self.method not in _PRESIGNED_METHODS
            or not _is_http_url(self.url)
            or self.expires_at is None
        ):
            raise ValidationError(
                "invalid_object_url_reply", "A presigned reply needs a GET or PUT URL and its expiry"
            )
        require_utc("expires_at", self.expires_at)
