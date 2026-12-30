# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gateway between two workers: files that go over the worker channel.

A worker that shares no folder with the gateway, at a site without object storage, gets the files of a step
from the gateway and brings its outputs back there, part by part (``object_part_messages``). ``GatewayFiles``
is the gateway's end of it:

- To a worker: the gateway *offers* files that it has. A part is read from the file itself, without a copy.
- From a worker: the gateway *accepts* what comes below a prefix. The parts of a file are put together in the
  relay folder. Once the file is whole and its SHA-256 is right, the engine *takes* it out of there. *Discard*
  ends it, and deletes everything that is still in the folder for that prefix.

So a file is in the relay folder only while it is on its way. What an earlier gateway left there is deleted
when the next one starts: its workers send those files again from the beginning.
"""

import hashlib
import logging
import shutil
import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from khai.core.errors import ConflictError, NotFoundError, ProviderError
from khai.integrations.compute.object_part_messages import (
    ObjectPartReply,
    ObjectPartRequest,
    decoded,
    encoded,
)
from khai.integrations.compute.object_url_messages import ObjectAccess

_LOGGER = logging.getLogger(__name__)
SPARE_BYTES = 1 << 30  # what stays free on the gateway's disk when it takes a file from a worker
_BLOCK_BYTES = 1 << 20


@dataclass
class _Incoming:
    """A file that comes from a worker. ``sha256``: once it is whole."""

    path: Path
    size: int = 0
    sha256: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class GatewayFiles:
    """The files that go over the worker channel now. ``folder``: where files from workers are put together;
    it belongs to this object alone, and what is in it is deleted first. Safe to use from any thread;
    ``answer`` reads and writes files, so call it off the event loop."""

    def __init__(self, folder: Path, *, spare_bytes: int = SPARE_BYTES) -> None:
        self.folder, self.spare_bytes = folder, spare_bytes
        self._lock = threading.Lock()
        self._offered: dict[str, list[Path]] = defaultdict(list)  # URL -> the file, once for each offer
        self._accepted: list[str] = []  # the prefixes
        self._incoming: dict[str, _Incoming] = {}
        shutil.rmtree(folder, ignore_errors=True)

    # ---- the engine's side ---------------------------------------------------------------------------------
    def offer(self, files: Mapping[str, Path]) -> None:
        """Let workers read these files, by their URLs."""
        with self._lock:
            for url, path in files.items():
                self._offered[url].append(Path(path))

    def withdraw(self, urls: Iterable[str]) -> None:
        """End one offer of each URL. Another step may still offer the same file."""
        with self._lock:
            for url in urls:
                offers = self._offered.get(url)
                if offers:
                    offers.pop()
                if not offers:
                    self._offered.pop(url, None)

    def accept(self, prefix: str) -> None:
        """Take files from workers whose URLs start with ``prefix``, until ``discard``."""
        with self._lock:
            self._accepted.append(prefix)

    def take(self, files: Mapping[str, Path]) -> None:
        """Move files that have arrived to their places. ``object_not_received`` when one is not whole."""
        for url, target in files.items():
            with self._lock:
                incoming = self._incoming.get(url)
            if incoming is None:
                raise _not_received()
            with incoming.lock:
                if incoming.sha256 is None:
                    raise _not_received()
                shutil.move(incoming.path, target)
                incoming.sha256, incoming.size = None, 0
            with self._lock:
                self._incoming.pop(url, None)

    def discard(self, prefix: str) -> None:
        """Take nothing more below ``prefix``, and delete what is still here of it."""
        with self._lock:
            if prefix in self._accepted:
                self._accepted.remove(prefix)
            if any(prefix == other for other in self._accepted):  # somebody else waits for the same files
                return
            urls = [url for url in self._incoming if url.startswith(prefix)]
            gone = [self._incoming.pop(url) for url in urls]
        for incoming in gone:
            with incoming.lock:
                incoming.path.unlink(missing_ok=True)

    # ---- the workers' side ---------------------------------------------------------------------------------
    def answer(self, request: ObjectPartRequest) -> ObjectPartReply:
        """Do what a worker asks for. The caller has checked that its Job may. ``KhaiError`` when it cannot be
        done."""
        if request.access is ObjectAccess.READ:
            data, total = self._read(request.url, request.offset, request.size)
            return ObjectPartReply(request_id=request.request_id, data=encoded(data), total_bytes=total)
        return ObjectPartReply(request_id=request.request_id, received=self._write(request))

    def _read(self, url: str, offset: int, size: int) -> tuple[bytes, int]:
        with self._lock:
            offers = self._offered.get(url)
            path = offers[-1] if offers else None
        if path is None:
            raise NotFoundError("object_not_offered", "The gateway does not offer this file now")
        try:
            with path.open("rb") as stream:
                total = stream.seek(0, 2)
                stream.seek(min(offset, total))
                return stream.read(size), total
        except OSError as error:
            _LOGGER.warning("A file for a worker cannot be read: %s", error)
            raise ProviderError("gateway_file_unavailable", "The gateway cannot read this file") from None

    def _write(self, part: ObjectPartRequest) -> int:
        data = decoded(part.data)
        if len(data) != part.size:
            raise ConflictError("object_part_mismatch", "The part has another size than it says")
        with self._lock:
            if not any(part.url.startswith(prefix) for prefix in self._accepted):
                raise NotFoundError("object_not_expected", "The gateway does not wait for this file")
            incoming = self._incoming.get(part.url)
            if incoming is None:
                name = hashlib.sha256(part.url.encode()).hexdigest()
                incoming = self._incoming[part.url] = _Incoming(self.folder / name)
        with incoming.lock:
            if incoming.sha256 is not None and part.sha256 == incoming.sha256:
                return incoming.size  # the file is whole already: the answer to its last part was lost
            if incoming.sha256 is not None and part.offset > 0:
                raise _part_lost()
            if part.offset > incoming.size:
                raise _part_lost()
            try:
                self._add(incoming, part, data)
            except OSError as error:
                _LOGGER.error("A file of a worker cannot be written to %s: %s", self.folder, error)
                raise ProviderError(
                    "gateway_file_unavailable", "The gateway cannot write this file"
                ) from None
            with self._lock:
                wanted = self._incoming.get(part.url) is incoming
            if not wanted:  # it was discarded in the meantime
                incoming.path.unlink(missing_ok=True)
                raise NotFoundError("object_not_expected", "The gateway does not wait for this file")
            return incoming.size

    def _add(self, incoming: _Incoming, part: ObjectPartRequest, data: bytes) -> None:
        """Write a part at its place; after the last one, check the whole file."""
        if part.offset == 0:  # also when a worker starts again from the beginning
            self.folder.mkdir(parents=True, exist_ok=True)
            incoming.path.unlink(missing_ok=True)
            incoming.sha256, incoming.size = None, 0
            if shutil.disk_usage(self.folder).free < part.total_bytes + self.spare_bytes:
                raise ProviderError(
                    "gateway_disk_full",
                    f"The gateway's disk has no room for a file of {part.total_bytes} bytes from a worker",
                )
        with incoming.path.open("ab" if part.offset else "wb") as stream:
            stream.truncate(part.offset)
            stream.write(data)
        incoming.size = part.offset + len(data)
        if part.sha256 is None:
            return
        if _sha256(incoming.path) != part.sha256:
            incoming.path.unlink(missing_ok=True)
            incoming.size = 0
            raise ProviderError(
                "storage_integrity_mismatch", "The file did not arrive as the worker had it", retryable=True
            )
        incoming.sha256 = part.sha256


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def _part_lost() -> ConflictError:
    return ConflictError(
        "object_part_lost", "The gateway lacks earlier parts of this file; send it again", retryable=True
    )


def _not_received() -> ProviderError:
    return ProviderError("object_not_received", "A file of the worker did not arrive", retryable=True)
