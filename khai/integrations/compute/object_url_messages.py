# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Messages a worker sends its host on its own initiative, while it runs a Job.

``worker.resolve_object_url``: while it runs a Job's transfers, a worker asks its host for a
presigned GET, PUT or LIST URL of an object or prefix, and gets the URL (hidden from ``repr``,
never to be logged) with its expiry, or a typed refusal. Storage credentials never reach the
worker. Both messages use schema version 2.

``worker.resolve_credential``: when it starts a Job's operation, a worker asks its host for the
value of each of the Job's credentials (``ContainerSpec.credentials``), and gets the value (hidden
from ``repr``, never to be logged or persisted) or a typed refusal. Both messages use the worker
channel's schema version (``WORKER_MESSAGE_VERSION``); version 5 added credentials.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar

from khai.core.contracts.jobs import JobHandle
from khai.core.contracts.wire import WireRecord
from khai.core.contracts.workers import WORKER_MESSAGE_VERSION, require_request_id
from khai.core.errors import ErrorInfo, ValidationError
from khai.core.validation import require_utc
from khai.integrations.storage.s3_urls import parse_object_url

OBJECT_URL_MESSAGE_VERSION = 2
MAX_CONTINUATION_CHARS = 1024
MAX_PRESIGNED_URL_CHARS = 8192
MAX_CREDENTIAL_CHARS = 16384
_CREDENTIAL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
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


@dataclass(frozen=True, kw_only=True)
class CredentialRequest(WireRecord):
    """A worker's request to its host for the value of one credential of Job ``job``, sent when it
    starts the Job's operation.

    ``name`` is one of the Job's ``ContainerSpec.credentials``: the environment variable the
    operation reads the value from. The host checks that the Job belongs to the requesting
    worker's scope and target and that it gives out ``name``, not that the Job declared it.
    """

    WIRE_VERSION: ClassVar[int] = WORKER_MESSAGE_VERSION

    request_id: str
    job: JobHandle
    name: str

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_credential_request")
        if type(self.name) is not str or _CREDENTIAL_NAME.fullmatch(self.name) is None:
            raise ValidationError(
                "invalid_credential_request", "A credential is named by an environment variable"
            )


@dataclass(frozen=True, kw_only=True)
class CredentialReply(WireRecord):
    """The host's answer to a CredentialRequest: the credential's value, or why it was refused.

    ``value`` is a secret: it is hidden from ``repr`` and must never be logged or persisted. A
    refusal carries only ``error``.
    """

    WIRE_VERSION: ClassVar[int] = WORKER_MESSAGE_VERSION

    request_id: str
    value: str | None = field(default=None, repr=False)
    error: ErrorInfo | None = None

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_credential_reply")
        if (self.value is None) == (self.error is None):
            raise ValidationError("invalid_credential_reply", "A reply carries either a value or a refusal")
        if self.value is not None and (
            not self.value or len(self.value) > MAX_CREDENTIAL_CHARS or "\x00" in self.value
        ):
            raise ValidationError(
                "invalid_credential_reply",
                f"A credential value is 1..{MAX_CREDENTIAL_CHARS} characters without NUL",
            )
