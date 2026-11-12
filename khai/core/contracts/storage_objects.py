# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral object keys, listing queries and listing pages for object storage."""

from dataclasses import dataclass

from khai.core.contracts._wire import WireRecord
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty, require_utc

MAX_STORAGE_KEY_BYTES = 1024
MAX_LIST_LIMIT = 1000

_DIRECTORY_SEPARATOR = "/"
_FORBIDDEN_SEGMENTS = frozenset({"", ".", ".."})
_DELETE_CONTROL = 0x7F
_FIRST_PRINTABLE = 0x20


def _invalid_key(field: str) -> ValidationError:
    return ValidationError("invalid_storage_key", "Invalid storage key or directory", {"field": field})


def _invalid_listing(field: str) -> ValidationError:
    return ValidationError(
        "invalid_storage_listing", "Listing entries are inconsistent with its directory", {"field": field}
    )


def _has_control_character(text: str) -> bool:
    return any(ord(char) < _FIRST_PRINTABLE or ord(char) == _DELETE_CONTROL for char in text)


def _require_path(value: object, field: str) -> str:
    """Check the shared key/prefix rules for a path without its trailing separator."""
    if type(value) is not str or not value or "\\" in value or _has_control_character(value):
        raise _invalid_key(field)
    if any(segment in _FORBIDDEN_SEGMENTS for segment in value.split(_DIRECTORY_SEPARATOR)):
        raise _invalid_key(field)
    return value


def _require_encoded_size(value: str, field: str) -> str:
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise _invalid_key(field) from error
    if size > MAX_STORAGE_KEY_BYTES:
        raise _invalid_key(field)
    return value


def _validated_key(key: object, field: str) -> str:
    return _require_encoded_size(_require_path(key, field), field)


def _normalized_directory(directory: object, field: str) -> str:
    if directory == "":
        return ""
    if type(directory) is not str:
        raise _invalid_key(field)
    path = directory[:-1] if directory.endswith(_DIRECTORY_SEPARATOR) else directory
    return _require_encoded_size(_require_path(path, field) + _DIRECTORY_SEPARATOR, field)


def validate_storage_key(key: str) -> str:
    """Return an object key unchanged, or raise ``invalid_storage_key``.

    A key is a non-empty UTF-8 string of at most 1024 bytes made of "/"-separated
    segments. It has no leading or trailing "/", no empty, "." or ".." segment, no
    backslash and no ASCII control character. The rejected value is never echoed.
    """
    return _validated_key(key, "key")


def normalize_storage_directory(directory: str) -> str:
    """Return a key prefix for a directory: "" for the root, else ending in exactly one "/".

    The same segment rules as :func:`validate_storage_key` apply. Raises
    ``invalid_storage_key`` without echoing the rejected value.
    """
    return _normalized_directory(directory, "directory")


@dataclass(frozen=True, kw_only=True)
class StorageObject(WireRecord):
    """Metadata of one stored object.

    ``etag`` is an opaque provider version tag and not a content checksum; integrity
    evidence belongs to ArtifactRef. ``last_modified`` is a provider-supplied UTC time.
    """

    key: str
    size_bytes: int
    etag: str | None = None
    last_modified: str | None = None

    def _validate(self) -> None:
        validate_storage_key(self.key)
        if self.size_bytes < 0:
            raise ValidationError("invalid_field", "Invalid contract field type", {"field": "size_bytes"})
        if self.etag is not None:
            require_non_empty("etag", self.etag)
        if self.last_modified is not None:
            require_utc("last_modified", self.last_modified)


@dataclass(frozen=True, kw_only=True)
class StorageListQuery(WireRecord):
    """One bounded page request under a directory prefix.

    ``directory`` may be written with or without its trailing "/"; ``prefix`` is the
    normalized form providers use. ``cursor`` is opaque and only valid with the
    directory and recursion mode of the listing that produced it.
    """

    directory: str = ""
    recursive: bool = False
    limit: int = MAX_LIST_LIMIT
    cursor: str | None = None

    @property
    def prefix(self) -> str:
        """Normalized directory prefix: "" or a path ending in "/"."""
        return normalize_storage_directory(self.directory)

    def _validate(self) -> None:
        normalize_storage_directory(self.directory)
        if self.limit < 1:
            raise ValidationError("invalid_field", "Invalid contract field type", {"field": "limit"})
        if self.limit > MAX_LIST_LIMIT:
            raise ValidationError(
                "storage_limit_exceeded", "Listing limit exceeds the maximum page size", {"field": "limit"}
            )
        if self.cursor is not None and not self.cursor.strip():
            raise ValidationError("invalid_storage_cursor", "Invalid listing cursor")


@dataclass(frozen=True, kw_only=True)
class StorageListing(WireRecord):
    """One page of a directory listing; ``next_cursor`` None means the listing is complete."""

    directory: str
    objects: tuple[StorageObject, ...]
    directories: tuple[str, ...] = ()
    next_cursor: str | None = None

    def _validate(self) -> None:
        if normalize_storage_directory(self.directory) != self.directory:
            raise _invalid_key("directory")
        self._validate_objects()
        self._validate_directories()
        if self.next_cursor is not None and not self.next_cursor.strip():
            raise ValidationError("invalid_storage_cursor", "Invalid listing cursor")

    def _validate_objects(self) -> None:
        keys = [item.key for item in self.objects]
        if len(set(keys)) != len(keys):
            raise _invalid_listing("objects")
        if not all(key.startswith(self.directory) for key in keys):
            raise _invalid_listing("objects")

    def _validate_directories(self) -> None:
        if len(set(self.directories)) != len(self.directories):
            raise _invalid_listing("directories")
        for entry in self.directories:
            if _normalized_directory(entry, "directories") != entry or not entry.endswith(
                _DIRECTORY_SEPARATOR
            ):
                raise _invalid_listing("directories")
            if not entry.startswith(self.directory) or len(entry) <= len(self.directory):
                raise _invalid_listing("directories")
