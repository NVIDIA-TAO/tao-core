# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``worker.move_object_part``: a worker moves one part of a file between itself and its host.

A site without object storage has only one connection between a worker and its host: the worker channel. So
the files of a Job go over it, in small parts. The worker asks for each part, as it asks for a signed URL of
an object in object storage, so a slow worker is never flooded and heartbeats pass between two parts. The
object URLs of such files start with ``khai://gateway/`` (``GATEWAY_OBJECTS``).

- READ: the worker asks for up to ``size`` bytes from ``offset`` on, and gets them with the size of the file.
- WRITE: the worker sends ``data`` that starts at ``offset``. The last part has the SHA-256 of the whole file.

A part that was lost with a connection is asked for or sent again. That does no harm: a part says where it
belongs. The data is never logged.
"""

import base64
import binascii
import re
from dataclasses import dataclass, field
from typing import ClassVar

from khai.core.contracts.jobs import JobHandle
from khai.core.contracts.wire import WireRecord
from khai.core.contracts.workers import WORKER_MESSAGE_VERSION, require_request_id
from khai.core.errors import ErrorInfo, ValidationError
from khai.integrations.compute.object_url_messages import ObjectAccess
from khai.integrations.storage.s3_urls import GATEWAY_SCHEME, parse_transfer_url

PART_BYTES = 512 * 1024  # in base64 it still fits into one frame of the channel (``MAX_FRAME_BYTES``)
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _invalid(message: str) -> ValidationError:
    return ValidationError("invalid_object_part", message)


def encoded(data: bytes) -> str:
    """``data`` as a message carries it."""
    return base64.b64encode(data).decode("ascii")


def decoded(text: str) -> bytes:
    """The bytes of ``encoded``. ``invalid_object_part`` for anything else, and for more than one part."""
    try:
        data = base64.b64decode(text.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error):
        raise _invalid("The data of a part is not in base64") from None
    if len(data) > PART_BYTES:
        raise _invalid(f"A part has at most {PART_BYTES} bytes")
    return data


@dataclass(frozen=True, kw_only=True)
class ObjectPartRequest(WireRecord):
    """One part that a worker wants (READ) or brings (WRITE) while it runs Job ``job``, whose own request
    names the object. ``total_bytes``: the size of the whole file that it brings. ``sha256``: of that file,
    with its last part and no other."""

    WIRE_VERSION: ClassVar[int] = WORKER_MESSAGE_VERSION

    request_id: str
    job: JobHandle
    url: str
    access: ObjectAccess
    offset: int
    size: int
    data: str | None = field(default=None, repr=False)
    total_bytes: int | None = None
    sha256: str | None = None

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_object_part")
        target = parse_transfer_url(self.url)
        if target.scheme != GATEWAY_SCHEME or target.is_prefix:
            raise _invalid("A part belongs to one file of the gateway")
        if self.offset < 0 or not 0 <= self.size <= PART_BYTES:
            raise _invalid("A part needs an offset, and a size that one message can carry")
        if self.access is ObjectAccess.READ:
            if self.size == 0 or (self.data, self.total_bytes, self.sha256) != (None, None, None):
                raise _invalid("A worker that reads a part sends no data")
            return
        if self.access is not ObjectAccess.WRITE or self.data is None or self.total_bytes is None:
            raise _invalid("A worker that writes a part sends its data and the size of the file")
        end = self.offset + self.size
        if end > self.total_bytes or (self.size == 0 and self.total_bytes > 0):
            raise _invalid("The part does not fit into the file")
        if (self.sha256 is not None) != (end == self.total_bytes):
            raise _invalid("The last part, and only that one, has the SHA-256 of the file")
        if self.sha256 is not None and _SHA256.fullmatch(self.sha256) is None:
            raise _invalid("A SHA-256 is 64 hexadecimal digits")


@dataclass(frozen=True, kw_only=True)
class ObjectPartReply(WireRecord):
    """The host's answer: the ``data`` with the size of the whole file (READ), how many bytes of the file it
    has now (``received``, WRITE), or why it refuses (``error`` alone)."""

    WIRE_VERSION: ClassVar[int] = WORKER_MESSAGE_VERSION

    request_id: str
    data: str | None = field(default=None, repr=False)
    total_bytes: int | None = None
    received: int | None = None
    error: ErrorInfo | None = None

    def _validate(self) -> None:
        require_request_id(self.request_id, "invalid_object_part")
        read, written = (self.data, self.total_bytes), self.received
        if self.error is not None:
            valid = read == (None, None) and written is None
        elif written is not None:
            valid = read == (None, None) and written >= 0
        else:
            valid = None not in read and self.total_bytes >= 0
        if not valid:
            raise _invalid("An answer has a part of a file, a count of bytes, or an error")
