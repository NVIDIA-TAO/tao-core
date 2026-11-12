# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opaque pagination cursors for S3 listings.

A cursor encodes the S3 continuation token together with the bucket, directory and
recursion mode of the listing that produced it. It carries nothing derived from
credentials and is not authenticated. Reuse under another bucket, directory or
recursion mode is rejected locally. An edited token is either rejected by the S3
service or read by it as a position inside the same directory, because the prefix of
every request comes from the query, never from the cursor.
"""

import base64
from dataclasses import dataclass

from khai.core.errors import ValidationError
from khai.integrations.storage.s3_errors import invalid_response

_VERSION = "1"
_SEPARATOR = "\x00"
_RECURSIVE = "r"
_IMMEDIATE = "i"
_FIELD_COUNT = 5
_MAX_TOKEN_CHARS = 4096
_MAX_CURSOR_CHARS = 8192


@dataclass(frozen=True)
class ListScope:
    """The listing a cursor belongs to: bucket, normalized directory prefix and recursion mode."""

    bucket: str
    directory: str
    recursive: bool

    def fields(self) -> tuple[str, str, str, str]:
        """Return the cursor fields that identify this scope, version first."""
        return (_VERSION, self.bucket, self.directory, _RECURSIVE if self.recursive else _IMMEDIATE)


def invalid_cursor() -> ValidationError:
    """Return the error for a malformed cursor or one issued for another listing."""
    return ValidationError("invalid_storage_cursor", "Invalid listing cursor", {"operation": "list"})


def encode_cursor(scope: ListScope, token: str) -> str:
    """Wrap an S3 continuation token in a cursor bound to ``scope``.

    A token that could not be carried back intact is an invalid provider response.
    """
    if len(token) > _MAX_TOKEN_CHARS or _SEPARATOR in token:
        raise invalid_response("list")
    text = _SEPARATOR.join((*scope.fields(), token))
    cursor = base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")
    if len(cursor) > _MAX_CURSOR_CHARS:
        raise invalid_response("list")
    return cursor


def decode_cursor(scope: ListScope, cursor: str) -> str:
    """Return the continuation token of a cursor issued for ``scope``.

    Every parse failure and every scope mismatch raises ``invalid_storage_cursor``.
    """
    fields = _parse(cursor)
    if fields is None or tuple(fields[:-1]) != scope.fields() or not fields[-1]:
        raise invalid_cursor()
    return fields[-1]


def _parse(cursor: str) -> list[str] | None:
    if len(cursor) > _MAX_CURSOR_CHARS:
        return None
    padded = cursor + "=" * (-len(cursor) % 4)
    try:
        text = base64.b64decode(padded, altchars=b"-_", validate=True).decode()
    except ValueError:
        return None
    fields = text.split(_SEPARATOR)
    return fields if len(fields) == _FIELD_COUNT else None
