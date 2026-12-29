# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI's file store: every file that a step reads or writes, kept once under its SHA-256
(``<root>/<sha256>``) on the gateway's machine.

A step hands a file on as a reference ``{uri, sha256, schema}``. The digest is its identity and the URI only a
location hint, so a reference written anywhere resolves here once its bytes are stored. Every read verifies
the bytes. Some files are JSON that names further files (a data set names its images): their schemas are the
store's ``CONTAINERS``, and ``references`` follows them.
"""

import hashlib
import json
import os
import re
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import unquote, urlparse

from khai.core.cv.validation import PENDING_PREFIX, READ_CHUNK_BYTES, canonical_json, file_sha256

REFERENCE_FIELDS = frozenset({"uri", "sha256", "schema"})  # a reference is exactly these
SHA256_PATTERN = "^[a-f0-9]{64}$"
JSON_FILE = "json.v1"  # the schema of a stored JSON value without one of its own
USE_NOTED_SECONDS = 3600.0  # how exactly the store knows when a file was used last


def is_reference(value: Any) -> bool:
    """Whether ``value`` is a reference ``{uri, sha256, schema}`` to a stored file."""
    return isinstance(value, dict) and set(value) == REFERENCE_FIELDS


def is_artifact(value: Any) -> bool:
    """Whether ``value`` names a stored file by its checksum: ``uri``, ``sha256`` and ``schema``, and perhaps
    more fields that only references read (a data set's ``role``)."""
    return isinstance(value, Mapping) and REFERENCE_FIELDS <= value.keys()


def bare(value: Any) -> Any:
    """``value`` with every artifact in it cut down to its three fields, as a request needs it."""
    if is_artifact(value):
        return {name: value[name] for name in ("uri", "sha256", "schema")}
    if isinstance(value, Mapping):
        return {name: bare(child) for name, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [bare(child) for child in value]
    return value


def artifacts(value: Any) -> Iterator[Mapping[str, Any]]:
    """Every artifact in ``value``, without the files that a file names inside itself."""
    if is_artifact(value):
        yield value
    elif isinstance(value, (Mapping, list, tuple)):
        for child in value.values() if isinstance(value, Mapping) else value:
            yield from artifacts(child)


def chunks(stream: BinaryIO) -> Iterator[bytes]:
    """``stream`` in read-sized pieces."""
    return iter(lambda: stream.read(READ_CHUNK_BYTES), b"")


# Files whose bytes this process already matched to a digest: (path, digest) -> (size, mtime_ns) at
# that time. A file whose size and modification time are unchanged is not hashed again; any change
# makes ``path`` hash it anew.
_VERIFIED: dict[tuple[str, str], tuple[int, int]] = {}


def _unchanged_since_verified(path: Path, sha256: str) -> bool:
    try:
        status = path.stat()
    except OSError:
        return False
    return _VERIFIED.get((str(path), sha256)) == (status.st_size, status.st_mtime_ns)


def _remember_verified(path: Path, sha256: str) -> None:
    status = path.stat()
    _VERIFIED[(str(path), sha256)] = (status.st_size, status.st_mtime_ns)


class ObjectStore:
    """Content-addressed files under ``root`` (created on first write; reads never create it).
    ``CONTAINERS``: the schemas whose JSON nests further references.
    """

    CONTAINERS: frozenset[str] = frozenset()

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def put_file(self, path: str | Path, schema: str) -> dict[str, str]:
        """Store a file's bytes; their reference."""
        with Path(path).open("rb") as stream:
            return self.put_stream(stream, schema)

    def put_json(self, value: Any, schema: str = JSON_FILE) -> dict[str, str]:
        """Store a value as canonical JSON; its reference."""
        return self.put_stream(BytesIO(canonical_json(value).encode()), schema)

    def put_stream(self, stream: BinaryIO, schema: str) -> dict[str, str]:
        """Store ``stream``'s bytes under their digest (atomically; an existing object is never
        overwritten); their reference.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=self.root, prefix=PENDING_PREFIX)
        checksum = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as output:
                for chunk in chunks(stream):
                    checksum.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            sha = checksum.hexdigest()
            destination = self.root / sha
            try:
                os.link(temporary, destination)
            except FileExistsError:
                if not self.has(sha):  # deleted at this moment (``delete``)
                    os.link(temporary, destination)
            reference = {"uri": destination.as_uri(), "sha256": sha, "schema": str(schema)}
            self.path(reference)
            return reference
        finally:
            Path(temporary).unlink(missing_ok=True)

    def has(self, sha256: str) -> bool:
        """Whether this store holds the object ``sha256`` (not verified; ``path`` verifies). Who asks is
        about to use it, so it is not ``unused`` from now on."""
        path = self.root / sha256
        if not re.fullmatch(SHA256_PATTERN, sha256) or not path.is_file():
            return False
        try:
            if time.time() - path.stat().st_mtime > USE_NOTED_SECONDS:
                os.utime(path)
        except FileNotFoundError:  # deleted at this moment
            return False
        return True

    def held(self, sha256: str, schema: str) -> dict[str, str] | None:
        """The reference of an object this store holds, or None (not verified here; ``path`` verifies
        on read).
        """
        if not self.has(sha256):
            return None
        return {"uri": (self.root / sha256).as_uri(), "sha256": sha256, "schema": str(schema)}

    def located(self, value: Any) -> Any:
        """``value`` with the place of each stored file in this store: a program names a file by the place
        where it saw it. A container is stored again with the places of its files here. So the same data
        always has the same checksum, and what was made with it can be used again. ``ValueError`` for a file
        that the store does not hold."""
        if is_artifact(value):
            held = self.held(str(value["sha256"]), value["schema"])
            if held is None:
                raise ValueError(f"it names the file {value['sha256']}, which KHAI does not have")
            if held["schema"] in self.CONTAINERS:
                named = self.read_json(held)
                placed = self.located(named)
                held = held if placed == named else self.put_json(placed, held["schema"])
            return {**value, **held}
        if isinstance(value, Mapping):
            return {name: self.located(child) for name, child in value.items()}
        return [self.located(child) for child in value] if isinstance(value, (list, tuple)) else value

    def holds(self, value: Any) -> bool:
        """Whether the store still has every file that ``value`` names, also inside container files (not
        verified)."""
        return not self.missing(self.named(value))

    def named(self, value: Any) -> set[str]:
        """The digests of all files that ``value`` names, also inside the container files that are here."""
        found: set[str] = set()
        waiting = [value]
        while waiting:
            for one in artifacts(waiting.pop()):
                sha256 = str(one["sha256"])
                if sha256 not in found:
                    found.add(sha256)
                    if one["schema"] in self.CONTAINERS and (self.root / sha256).is_file():
                        waiting.append(json.loads((self.root / sha256).read_text()))
        return found

    # ---- deleting ------------------------------------------------------------------------------------------
    def unused(self, since: float, least_bytes: int) -> dict[str, int]:
        """The files of at least ``least_bytes`` that nobody has used after ``since``, with their sizes."""
        found: dict[str, int] = {}
        if not self.root.is_dir():
            return found
        with os.scandir(self.root) as entries:
            for entry in entries:
                if re.fullmatch(SHA256_PATTERN, entry.name) and entry.is_file(follow_symlinks=False):
                    status = entry.stat(follow_symlinks=False)
                    if status.st_mtime <= since and status.st_size >= least_bytes:
                        found[entry.name] = status.st_size
        return found

    def delete(self, sha256: str, since: float) -> bool:
        """Delete a file, unless somebody has used it after ``since``; whether it is gone now."""
        if not re.fullmatch(SHA256_PATTERN, sha256):
            raise ValueError("Invalid artifact SHA256")
        path = self.root / sha256
        try:
            if path.stat().st_mtime > since:
                return False
            path.unlink()
        except FileNotFoundError:
            pass
        return True

    def missing(self, digests: Iterable[str]) -> list[str]:
        """The digests this store does not hold, in order and without repeats."""
        return [sha for sha in dict.fromkeys(digests) if not self.has(sha)]

    def path(self, reference: Any) -> Path:
        """The local file of a reference, after verifying its bytes against the digest. ``ValueError``
        for a value that is not a reference, a URI that is not a local file, a malformed digest or bytes
        that do not match it. A file this process verified before is hashed again only when its size or
        modification time changed.
        """
        if not is_reference(reference):
            raise ValueError("Expected an artifact reference")
        uri = urlparse(reference["uri"])
        if uri.scheme != "file" or uri.netloc or uri.query or uri.fragment:
            raise ValueError("Artifacts require a local file URI")
        if not re.fullmatch(SHA256_PATTERN, reference["sha256"]):
            raise ValueError("Invalid artifact SHA256")
        # A copy stored here by digest wins over the URI's location.
        local = self.root / reference["sha256"]
        path = local if local.is_file() else Path(unquote(uri.path)).resolve()
        if _unchanged_since_verified(path, reference["sha256"]):
            return path
        if file_sha256(path) != reference["sha256"]:
            raise ValueError(f"Artifact digest mismatch: {path}")
        _remember_verified(path, reference["sha256"])
        return path

    def read_json(self, reference: Mapping[str, str]) -> Any:
        """The JSON value a stored file holds."""
        return json.loads(self.path(reference).read_text())

    def references(self, value: Any, _seen: set[str] | None = None) -> Iterator[dict[str, str]]:
        """Every distinct reference in ``value`` and, through container files, the references nested
        inside them (each digest once: a data set that many steps name is read once).
        """
        seen = set() if _seen is None else _seen
        if is_reference(value):
            if value["sha256"] in seen:
                return
            seen.add(value["sha256"])
            yield value
            if value["schema"] in self.CONTAINERS:
                yield from self.references(self.read_json(value), seen)
        elif isinstance(value, dict):
            for child in value.values():
                yield from self.references(child, seen)
        elif isinstance(value, list):
            for child in value:
                yield from self.references(child, seen)

    def verify_tree(self, value: Any) -> None:
        """Verify every distinct reference in ``value``, and the references nested inside container
        files."""
        for reference in self.references(value):
            self.path(reference)


__all__ = [
    "JSON_FILE",
    "ObjectStore",
    "REFERENCE_FIELDS",
    "SHA256_PATTERN",
    "artifacts",
    "bare",
    "chunks",
    "is_artifact",
    "is_reference",
]
