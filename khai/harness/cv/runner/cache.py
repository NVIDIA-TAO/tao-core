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
from collections.abc import Iterable, Iterator, Mapping
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import unquote, urlparse

from khai.core.cv.schema import CacheRef
from khai.core.cv.validation import (
    PENDING_PREFIX,
    READ_CHUNK_BYTES,
    canonical_json,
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


class ObjectStore:
    """Content-addressed files under ``root`` (created on first write; reads never create it).
    ``CONTAINERS``: the artifact schemas whose JSON nests further references.
    """

    CONTAINERS = CONTAINERS

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def put_file(self, path: str | Path, schema: str) -> dict[str, str]:
        """Store a file's bytes; their artifact reference."""
        with Path(path).open("rb") as stream:
            return self.put_stream(stream, schema)

    def put_json(self, value: Any, schema: str = ArtifactSchema.JSON) -> dict[str, str]:
        """Store a value as canonical JSON; its artifact reference."""
        return self.put_stream(BytesIO(canonical_json(value).encode()), schema)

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
        """Whether this store holds the object ``sha256`` (not verified; ``path`` verifies)."""
        return bool(re.fullmatch(SHA256_PATTERN, sha256)) and (self.root / sha256).is_file()

    def held(self, sha256: str, schema: str) -> dict[str, str] | None:
        """The reference of an object this store holds, or None (not verified here; ``path`` verifies
        on read).
        """
        if not self.has(sha256):
            return None
        return {"uri": (self.root / sha256).as_uri(), "sha256": sha256, "schema": str(schema)}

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
        path = local if local.is_file() else Path(unquote(uri.path)).resolve()
        if _unchanged_since_verified(path, reference["sha256"]):
            return path
        if file_sha256(path) != reference["sha256"]:
            raise ValueError(f"Artifact digest mismatch: {path}")
        _remember_verified(path, reference["sha256"])
        return path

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
        artifacts."""
        for reference in self.references(value):
            self.path(reference)


__all__ = ["CONTAINERS", "ObjectStore", "REFERENCE_FIELDS", "chunks", "is_reference"]
