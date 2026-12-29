# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""S3 object URLs: credential-free names of S3 objects and prefixes, as transfer Jobs use them.

Core checks only the provider-neutral shape of a Job's object URL; this utility parses the
S3 forms the host's endpoint registry, its object URL authority and the worker's transfers
accept. Two forms are accepted:

- ``s3://<bucket>/<key>`` names an object on the endpoint its host chose as default;
- ``http(s)://<host>[:<port>]/<bucket>/<key>`` names an object on that endpoint, path style.

A key ending in "/" names a prefix (a folder): every object whose key starts with it, and
``s3://<bucket>/`` names the whole bucket. The key is the URL path exactly as written, without
percent-decoding, so keys containing ``%``, ``?``, ``#`` or a backslash cannot be named. URLs
with a query, fragment or user information are rejected. Errors never echo the URL.

``parse_transfer_url`` also accepts the URLs of files that go over the worker channel
(``khai://gateway/<key>``, ``khai.core.contracts.jobs.GATEWAY_OBJECTS``). They are no S3 URLs: whoever signs
URLs or opens a bucket uses ``parse_object_url``, which refuses them.
"""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from khai.core.contracts.jobs import GATEWAY_OBJECTS, MAX_OBJECT_URL_CHARS
from khai.core.contracts.storage_objects import normalize_storage_directory, validate_storage_key
from khai.core.errors import ValidationError

S3_SCHEME = "s3"
GATEWAY_SCHEME, _GATEWAY = GATEWAY_OBJECTS.rstrip("/").split("://")

_ENDPOINT_SCHEMES = frozenset({"http", "https"})
_BUCKET = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
_FORBIDDEN_CHARACTERS = frozenset("%?#\\")
_DELETE_CONTROL = 0x7F
_FIRST_PRINTABLE = 0x20


def _invalid(field: str) -> ValidationError:
    return ValidationError("invalid_object_url", "Invalid object URL", {"field": field})


def _require_clean_text(value: object, field: str) -> str:
    if (
        type(value) is not str
        or not value
        or len(value) > MAX_OBJECT_URL_CHARS
        or any(ord(char) < _FIRST_PRINTABLE or ord(char) == _DELETE_CONTROL for char in value)
        or _FORBIDDEN_CHARACTERS & set(value)
    ):
        raise _invalid(field)
    return value


def _require_bucket(bucket: str) -> str:
    if _BUCKET.fullmatch(bucket) is None or ".." in bucket:
        raise _invalid("bucket")
    return bucket


def _endpoint_base(text: str) -> tuple[str, str]:
    """Split an http(s) URL into its normalized ``scheme://host[:port]`` base and its path."""
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise _invalid("endpoint") from None
    scheme = parts.scheme.lower()
    host = parts.hostname
    if (
        scheme not in _ENDPOINT_SCHEMES
        or not host
        or "@" in parts.netloc
        or parts.query
        or parts.fragment
    ):
        raise _invalid("endpoint")
    host = f"[{host}]" if ":" in host else host
    base = f"{scheme}://{host}" if port is None else f"{scheme}://{host}:{port}"
    return base, parts.path


def normalize_endpoint_url(text: str) -> str:
    """Return the ``scheme://host[:port]`` form of an S3 endpoint URL, host lower-cased.

    A trailing "/" is accepted; any other path is not. Raises ``invalid_object_url``.
    """
    base, path = _endpoint_base(_require_clean_text(text, "endpoint"))
    if path not in ("", "/"):
        raise _invalid("endpoint")
    return base


@dataclass(frozen=True)
class ObjectUrl:
    """A parsed object or prefix URL; ``endpoint`` is None for an ``s3://`` URL and
    for one of the gateway, whose ``bucket`` is the gateway.

    ``key`` is the object key, or for a prefix the key prefix: "" or a path ending in "/".
    """

    scheme: str
    endpoint: str | None
    bucket: str
    key: str
    is_prefix: bool

    @property
    def text(self) -> str:
        """The canonical URL: normalized endpoint, then bucket and key as written."""
        base = (
            f"{self.scheme}://{self.bucket}" if self.endpoint is None else f"{self.endpoint}/{self.bucket}"
        )
        return f"{base}/{self.key}"

    def child(self, relative_key: str) -> "ObjectUrl":
        """Return the object ``relative_key`` under this prefix.

        Raises ``invalid_object_url`` when the key is invalid, or valid for storage but not
        expressible as an object URL (for example a key containing "%").
        """
        if not self.is_prefix or type(relative_key) is not str:
            raise _invalid("url")
        child = parse_transfer_url(f"{self.text}{relative_key}")
        if child.is_prefix:
            raise _invalid("key")
        return child

    def covers(self, other: "ObjectUrl") -> bool:
        """Whether ``other`` names this object, or an object under this prefix."""
        if other.is_prefix or (self.scheme, self.endpoint, self.bucket) != (
            other.scheme,
            other.endpoint,
            other.bucket,
        ):
            return False
        return other.key.startswith(self.key) if self.is_prefix else other.key == self.key


def parse_object_url(text: str) -> ObjectUrl:
    """Parse an ``s3://`` or path-style ``http(s)://`` object or prefix URL.

    Raises ``invalid_object_url`` naming the rejected part (``url``, ``endpoint``, ``bucket``
    or ``key``), never its value.
    """
    return _parse(text, (S3_SCHEME,))


def parse_transfer_url(text: str) -> ObjectUrl:
    """Parse the URL of a Job's transfer: an S3 one (``parse_object_url``), or one of the gateway
    (``khai://gateway/<key>``). Raises ``invalid_object_url`` as ``parse_object_url`` does."""
    target = _parse(text, (S3_SCHEME, GATEWAY_SCHEME))
    if target.scheme == GATEWAY_SCHEME and target.bucket != _GATEWAY:
        raise _invalid("url")
    return target


def _parse(text: str, schemes: tuple[str, ...]) -> ObjectUrl:
    """Parse a URL with one of these ``schemes`` or on an endpoint."""
    text = _require_clean_text(text, "url")
    scheme = text.split(":", 1)[0].lower()
    if scheme in schemes:
        parts = urlsplit(text)
        if parts.query or parts.fragment or "@" in parts.netloc or ":" in parts.netloc:
            raise _invalid("url")
        endpoint, bucket, path = None, parts.netloc, parts.path
    elif scheme in _ENDPOINT_SCHEMES:
        endpoint, full_path = _endpoint_base(text)
        bucket, _, rest = full_path[1:].partition("/")
        path = "/" + rest if full_path.startswith("/") and "/" in full_path[1:] else ""
    else:
        raise _invalid("url")
    _require_bucket(bucket)
    if not path.startswith("/"):
        raise _invalid("key")
    key = path[1:]
    try:
        if key == "" or key.endswith("/"):
            return ObjectUrl(scheme, endpoint, bucket, normalize_storage_directory(key), True)
        return ObjectUrl(scheme, endpoint, bucket, validate_storage_key(key), False)
    except ValidationError:
        raise _invalid("key") from None
