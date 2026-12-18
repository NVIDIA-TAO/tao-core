# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded, replayable output from one sandbox process."""

import asyncio
import codecs
import threading
from collections import deque
from typing import Any

_RETAIN_BYTES = 64 * 1024
_RETAIN_EVENTS = 256
_PAGE_EVENTS = 32


class OutputJournal:
    """Keep a tail of decoded output. Cursors count bytes of its UTF-8 representation."""

    def __init__(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._lock = threading.Lock()
        self._events: deque[tuple[int, str, bytes]] = deque(maxlen=_RETAIN_EVENTS)
        self._end = 0
        self._closed = False
        self._waiter: asyncio.Event | None = None
        self._decoders = {
            name: codecs.getincrementaldecoder("utf-8")("replace")
            for name in ("stdout", "stderr", "progress")
        }

    def append(self, stream: str, data: bytes) -> None:
        """Accept bytes from the event loop or a provider thread without waiting for readers."""
        with self._lock:
            if self._closed:
                return
            for index in range(0, len(data), _RETAIN_BYTES):
                self._store(stream, data[index:index + _RETAIN_BYTES])

    def close(self) -> None:
        """Flush any incomplete UTF-8, wake pending reads and discard late writes."""
        with self._lock:
            if not self._closed:
                self._closed = True
                for stream in self._decoders:
                    self._store(stream, b"")
                self._wake()

    def _wake(self) -> None:
        # All current readers share one signal. A flood cannot queue one callback per write.
        if self._waiter is not None:
            self._loop.call_soon_threadsafe(self._waiter.set)
            self._waiter = None

    def _store(self, stream: str, data: bytes) -> None:
        chunk = self._decoders[stream].decode(data, final=self._closed).encode()
        if not chunk:
            return
        self._events.append((self._end, stream, chunk))
        self._end += len(chunk)
        cutoff = self._end - _RETAIN_BYTES
        while self._events[0][0] < cutoff:
            offset, name, first = self._events.popleft()
            # The cutoff may cross a code point. Drop only the incomplete prefix.
            tail = first[cutoff - offset:].decode(errors="ignore").encode()
            if tail:
                self._events.appendleft((offset + len(first) - len(tail), name, tail))
        self._wake()

    async def read(self, cursor: int, wait_ms: int, max_bytes: int) -> dict[str, Any]:
        """Wait at the live end only. A read never consumes events or stops the process."""
        with self._lock:
            if not 0 <= cursor <= self._end or wait_ms < 0 or max_bytes < 1:
                raise ValueError("Invalid cursor, wait or page size")
            if cursor == self._end and wait_ms and not self._closed:
                self._waiter = self._waiter or asyncio.Event()
                waiter = self._waiter
            else:
                waiter = None
        if waiter is not None:
            try:
                await asyncio.wait_for(waiter.wait(), wait_ms / 1000)
            except asyncio.TimeoutError:
                pass
        with self._lock:
            retained, end = tuple(self._events), self._end
        start = retained[0][0] if retained else end
        gap = cursor < start
        cursor = max(cursor, start)
        events = []
        for offset, stream, data in retained:
            index = cursor - offset
            if index >= len(data):
                continue
            if data[index] & 0xC0 == 0x80:
                raise ValueError("Cursor splits a UTF-8 character")
            text = data[index:index + max_bytes].decode(errors="ignore")
            if not text:
                if not events:
                    raise ValueError("Page too small for one character")
                break
            events.append({"stream": stream, "text": text})
            size = len(text.encode())
            cursor += size
            max_bytes -= size
            if index + size < len(data) or not max_bytes or len(events) == _PAGE_EVENTS:
                break
        return {"events": events, "next_cursor": cursor, "end_cursor": end, "gap": gap}
