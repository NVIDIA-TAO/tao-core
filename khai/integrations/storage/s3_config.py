# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated, secret-safe configuration for S3-compatible object storage.

Importing this module performs no I/O and does not import boto3. Validation never
echoes the access key, the secret or the full endpoint URL, and no error it raises
keeps the rejected text reachable through ``__context__``.
"""

import hmac
import ipaddress
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn
from urllib.parse import SplitResult, urlsplit

from khai.core.errors import ValidationError
from khai.core.interfaces.storage import StorageConfig

AddressingStyle = Literal["path", "virtual", "auto"]

_BUCKET = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
_REGION = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_ADDRESSING_STYLES = frozenset({"path", "virtual", "auto"})
_HOST = re.compile(r"[A-Za-z0-9_.-]+")
_URL_SCHEMES = frozenset({"http", "https"})
_URL_CONFUSING_CHARACTERS = frozenset('\\<>"^`{}|%')
_MAX_CREDENTIAL_CHARS = 1024
_MIN_ATTEMPTS = 1
_MAX_ATTEMPTS = 10
_DELETE_CONTROL = 0x7F
_FIRST_PRINTABLE = 0x20
_MASK = "***"


def _invalid(field: str) -> NoReturn:
    raise ValidationError("invalid_storage_config", "Invalid S3 storage configuration", {"field": field})


def _has_control_character(text: str) -> bool:
    return any(ord(char) < _FIRST_PRINTABLE or ord(char) == _DELETE_CONTROL for char in text)


def _is_clean_text(value: object, *, max_chars: int) -> bool:
    return (
        type(value) is str
        and 0 < len(value) <= max_chars
        and not _has_control_character(value)
        and not any(char.isspace() for char in value)
    )


class RedactedSecret:
    """Hold a credential string that never appears in repr, str, format, pickles or copies.

    Used for the access key id and the secret access key. The value is available only
    through :meth:`reveal`, which is meant for the single place where an SDK client is
    constructed. ``field`` names the configuration field reported when the value is
    rejected.
    """

    __slots__ = ("_value",)

    def __init__(self, value: str, field: str = "secret_access_key") -> None:
        if not _is_clean_text(value, max_chars=_MAX_CREDENTIAL_CHARS):
            _invalid(field)
        object.__setattr__(self, "_value", value)

    def reveal(self) -> str:
        """Return the credential value for client construction only."""
        return self._value

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("RedactedSecret is immutable")

    def __repr__(self) -> str:
        return f"RedactedSecret({_MASK})"

    def __str__(self) -> str:
        return _MASK

    def __format__(self, format_spec: str) -> str:
        return _MASK

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RedactedSecret):
            return NotImplemented
        return hmac.compare_digest(self._value.encode(), other._value.encode())

    def __hash__(self) -> int:
        return hash(RedactedSecret)

    def __copy__(self) -> "RedactedSecret":
        return self

    def __deepcopy__(self, memo: object) -> "RedactedSecret":
        return self

    def __reduce_ex__(self, protocol: object) -> NoReturn:
        raise TypeError("RedactedSecret cannot be pickled")


def _split_endpoint(value: str) -> SplitResult | None:
    try:
        parts = urlsplit(value)
        parts.port  # accessing the port validates it
    except ValueError:
        return None
    return parts


def _is_plain_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    if ":" in hostname:
        try:
            ipaddress.IPv6Address(hostname)
        except ValueError:
            return False
        return True
    return _HOST.fullmatch(hostname) is not None


def _normalized_endpoint(value: object) -> str:
    if not _is_clean_text(value, max_chars=2048) or _URL_CONFUSING_CHARACTERS & set(value):
        _invalid("endpoint_url")
    parts = _split_endpoint(value)
    if parts is None or parts.scheme not in _URL_SCHEMES or not _is_plain_host(parts.hostname):
        _invalid("endpoint_url")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        _invalid("endpoint_url")
    if parts.path not in ("", "/") or "?" in value or "#" in value:
        _invalid("endpoint_url")
    return value.rstrip("/")


def _require_matching(value: object, pattern: re.Pattern[str], field: str) -> str:
    if type(value) is not str or pattern.fullmatch(value) is None:
        _invalid(field)
    return value


def _require_bucket(value: object) -> str:
    bucket = _require_matching(value, _BUCKET, "bucket")
    if ".." in bucket:
        _invalid("bucket")
    return bucket


def _as_finite_float(value: object) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _require_positive_seconds(value: object, field: str) -> None:
    seconds = _as_finite_float(value)
    if seconds is None or seconds <= 0:
        _invalid(field)


def _require_attempts(value: object) -> None:
    if type(value) is not int or not _MIN_ATTEMPTS <= value <= _MAX_ATTEMPTS:
        _invalid("max_attempts")


def _require_object_limit(value: object) -> None:
    if value is not None and (type(value) is not int or value <= 0):
        _invalid("max_object_bytes")


def _require_ca_bundle(value: object) -> None:
    if value is not None and (not isinstance(value, Path) or not value.is_absolute()):
        _invalid("ca_bundle")


@dataclass(frozen=True, kw_only=True, repr=False)
class S3StorageConfig(StorageConfig):
    """Explicit settings for one bucket on an S3-compatible endpoint.

    ``endpoint_url`` is required: nothing is read from the environment. ``http://`` is
    accepted for an explicitly configured trusted network and sends data and signed
    requests unencrypted; use ``https://`` everywhere else. HTTPS always verifies
    certificates; ``ca_bundle`` names a PEM file that REPLACES the default trust store
    for this client, and there is no switch to disable verification.
    ``max_object_bytes`` caps each upload and download when set. ``max_attempts`` is the
    TOTAL number of tries of one request, the first included. The access key id and the
    secret are held in :class:`RedactedSecret` wrappers; plain strings are accepted and
    wrapped.
    """

    endpoint_url: str
    bucket: str
    access_key_id: RedactedSecret | str
    secret_access_key: RedactedSecret | str
    region: str = "us-east-1"
    addressing_style: AddressingStyle = "path"
    connect_timeout_seconds: float = 5
    read_timeout_seconds: float = 60
    max_attempts: int = 3
    max_object_bytes: int | None = None
    ca_bundle: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "endpoint_url", _normalized_endpoint(self.endpoint_url))
        _require_bucket(self.bucket)
        self._wrap_credential("access_key_id")
        self._wrap_credential("secret_access_key")
        _require_matching(self.region, _REGION, "region")
        if type(self.addressing_style) is not str or self.addressing_style not in _ADDRESSING_STYLES:
            _invalid("addressing_style")
        _require_positive_seconds(self.connect_timeout_seconds, "connect_timeout_seconds")
        _require_positive_seconds(self.read_timeout_seconds, "read_timeout_seconds")
        _require_attempts(self.max_attempts)
        _require_object_limit(self.max_object_bytes)
        _require_ca_bundle(self.ca_bundle)

    def _wrap_credential(self, field: str) -> None:
        value = getattr(self, field)
        if not isinstance(value, RedactedSecret):
            object.__setattr__(self, field, RedactedSecret(value, field))

    def describe(self) -> dict[str, str]:
        """Return provider, endpoint host[:port], bucket and region only."""
        parts = urlsplit(self.endpoint_url)
        host = f"[{parts.hostname}]" if ":" in (parts.hostname or "") else parts.hostname
        endpoint = host if parts.port is None else f"{host}:{parts.port}"
        return {"provider": "s3", "endpoint": endpoint, "bucket": self.bucket, "region": self.region}

    def __repr__(self) -> str:
        summary = ", ".join(f"{name}={value}" for name, value in self.describe().items())
        return f"S3StorageConfig({summary})"
