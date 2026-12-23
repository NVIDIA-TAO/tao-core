# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runner's local artifact cache: content-addressed files under ``<workspace>/objects/<sha256>``
(host scratch).

The shared data is the Storage Controller's (``ArtifactStore``); this cache holds the copies the runner
reads its own step results from, the objects it stages for an operation's inputs and the outputs it
collects back. A reference is ``{uri, sha256, schema}``; the digest is its identity and the URI only a
location hint, so a reference written anywhere resolves here once its bytes are cached by digest. Every
read verifies the bytes; container schemas (datasets, results, requests, deliveries) nest further
references.
"""

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import unquote, urlparse

from khai.core.cv.artifact_writer import ArtifactWriter
from khai.core.cv.schema import CacheRef
from khai.core.cv.validation import (
    PENDING_PREFIX,
    READ_CHUNK_BYTES,
    atomic_json,
    file_sha256,
    json_schema,
)
from khai.core.cv.vocab import ArtifactSchema

CACHE_REF = json_schema(CacheRef)
SHA256_PATTERN = CACHE_REF["properties"]["sha256"]["pattern"]
REFERENCE_FIELDS = frozenset(CACHE_REF["required"])  # a cache reference is exactly {uri, sha256, schema}
CONTAINERS = frozenset(
    {ArtifactSchema.DATASET, ArtifactSchema.RESULT, ArtifactSchema.REQUEST, ArtifactSchema.DELIVERY}
)


def is_reference(value: Any) -> bool:
    """Whether ``value`` is a cache reference ``{uri, sha256, schema}``."""
    return isinstance(value, dict) and set(value) == REFERENCE_FIELDS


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


REMOTE_SUFFIX = ".remote"  # <root>/<sha256>.remote: an object held remotely, by its parts' object URLs

# Brings an object held remotely here: (its remote record, the file to write) -> None.
Fetch = Callable[[Mapping[str, Any], Path], None]


class ObjectStore(ArtifactWriter):
    """Content-addressed files under ``root`` (created on first write; reads never create it).
    ``CONTAINERS``: the artifact schemas whose JSON nests further references. ``fetch`` brings an
    object held remotely (``put_remote``) here when it is read; None: such an object cannot be read.
    """

    CONTAINERS = CONTAINERS

    def __init__(self, root: str | Path, fetch: Fetch | None = None) -> None:
        self.root = Path(root).resolve()
        self.fetch = fetch

    def put_stream(self, stream: BinaryIO, schema: str) -> dict[str, str]:
        """Store ``stream``'s bytes under their digest (atomically; an existing object is never
        overwritten); their artifact reference.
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
                pass
            reference = {"uri": destination.as_uri(), "sha256": sha, "schema": str(schema)}
            self.path(reference)
            return reference
        finally:
            Path(temporary).unlink(missing_ok=True)

    def has(self, sha256: str) -> bool:
        """Whether this store holds the object ``sha256`` here or remotely (not verified; ``path``
        verifies)."""
        return self.local(sha256) or self.remote(sha256) is not None

    def local(self, sha256: str) -> bool:
        """Whether this store holds the bytes of ``sha256`` here."""
        return bool(re.fullmatch(SHA256_PATTERN, sha256)) and (self.root / sha256).is_file()

    def remote(self, sha256: str) -> dict[str, Any] | None:
        """The remote record of ``sha256`` (``put_remote``) while its bytes are not here, else None."""
        if not re.fullmatch(SHA256_PATTERN, sha256) or (self.root / sha256).is_file():
            return None
        marker = self.root / f"{sha256}{REMOTE_SUFFIX}"
        return json.loads(marker.read_text()) if marker.is_file() else None

    def put_remote(self, record: Mapping[str, Any], schema: str) -> dict[str, str]:
        """Hold the object ``record`` names remotely: ``{sha256, size, parts: [{url, sha256, size}]}``,
        its parts in order (the object is their bytes joined). Its reference, like a local object's."""
        sha256 = record["sha256"]
        if not re.fullmatch(SHA256_PATTERN, sha256) or not record.get("parts"):
            raise ValueError("A remote object needs its sha256 and its parts")
        if not self.local(sha256):
            self.root.mkdir(parents=True, exist_ok=True)
            atomic_json(self.root / f"{sha256}{REMOTE_SUFFIX}", dict(record))
        return {"uri": (self.root / sha256).as_uri(), "sha256": sha256, "schema": str(schema)}

    def held(self, sha256: str, schema: str) -> dict[str, str] | None:
        """The reference of an object this store holds, here or remotely, or None (not verified
        here; ``path`` verifies on read).
        """
        if not self.has(sha256):
            return None
        return {"uri": (self.root / sha256).as_uri(), "sha256": sha256, "schema": str(schema)}

    def verify_held(self, reference: Any) -> None:
        """Check a reference as ``path`` does, without bringing a remotely held object here: its
        record stands for it (the digest its producer computed is the one the reference carries)."""
        if is_reference(reference) and self.remote(reference["sha256"]) is not None:
            return
        self.path(reference)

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
        # A copy cached in this store by digest wins over the URI's location.
        local = self.root / reference["sha256"]
        self._fetched(reference["sha256"], local)
        path = local if local.is_file() else Path(unquote(uri.path)).resolve()
        if _unchanged_since_verified(path, reference["sha256"]):
            return path
        if file_sha256(path) != reference["sha256"]:
            raise ValueError(f"Artifact digest mismatch: {path}")
        _remember_verified(path, reference["sha256"])
        return path

    def _fetched(self, sha256: str, local: Path) -> None:
        """Bring a remotely held ``sha256`` to ``local`` (through ``fetch``, into a temporary file
        renamed once its bytes match), then drop its remote record; nothing for one not remote.
        ``ValueError`` without a ``fetch``."""
        record = self.remote(sha256)
        if record is None:
            return
        if self.fetch is None:
            raise ValueError(f"Artifact {sha256} is held remotely and this cache cannot fetch it")
        fd, temporary = tempfile.mkstemp(dir=self.root, prefix=PENDING_PREFIX)
        os.close(fd)
        try:
            self.fetch(record, Path(temporary))
            if file_sha256(Path(temporary)) != sha256:
                raise ValueError(f"Artifact digest mismatch: the fetched bytes of {sha256}")
            try:
                os.link(temporary, local)
            except FileExistsError:
                pass
        finally:
            Path(temporary).unlink(missing_ok=True)
        _remember_verified(local, sha256)
        (self.root / f"{sha256}{REMOTE_SUFFIX}").unlink(missing_ok=True)

    def read_json(self, reference: Mapping[str, str]) -> Any:
        """The JSON value an artifact holds."""
        return json.loads(self.path(reference).read_text())

    def references(self, value: Any, _seen: set[str] | None = None) -> Iterator[dict[str, str]]:
        """Every distinct reference in ``value`` and, through container artifacts, the references
        nested inside them (each digest once: a dataset a run names in many steps is read once).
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
        artifacts (``verify_held``: a remotely held object is not brought here)."""
        for reference in self.references(value):
            self.verify_held(reference)


__all__ = ["CONTAINERS", "REMOTE_SUFFIX", "Fetch", "ObjectStore", "REFERENCE_FIELDS", "chunks", "is_reference"]
