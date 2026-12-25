# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading the gateway's log and other text files for an agent: a bounded piece at a time, with the secrets
masked. Which files an agent may read is decided by the caller."""

import re
from collections import deque
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from khai.core.errors import ValidationError
from khai.harness.masking import mask_secrets

READ_LINES, READ_BYTES = 400, 64 * 1024  # most lines and bytes of one page
READ_LINE_BYTES = 4096  # a longer line comes back in pieces
READ_SCAN_BYTES = 64 * 1024 * 1024  # most bytes passed over to reach a page's first line
TAIL_BYTES = 64 * 1024  # most bytes of the end of a file
TEXT_PROBE_BYTES = 8192  # a file with a NUL byte in its first bytes is binary
LOG_FILES = 10  # how many of the newest logs are read
LOG_SCAN_BYTES = 64 * 1024 * 1024  # most log bytes that are read, the newest
LOG_LINE_CHARS = 600
DEFAULT_LOG_LINES, MAX_LOG_LINES = 50, 200
TRACEBACK_LINES = 30  # unstamped lines kept after a kept log line (its traceback)
LOG_TIME = re.compile(r"\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}(?::\d{2})?)?")  # a search's since / until
LOG_STAMP = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")  # how a log line starts


def read_page(path: Path, start: int = 1) -> dict[str, Any]:
    """The lines of the text file ``path`` from line ``start`` (1-based) on: at most ``READ_LINES`` lines and
    ``READ_BYTES`` bytes. ``next_start``: where the next page starts, None at the end. ``binary_file`` for a
    file that is not text."""
    lines: list[str] = []
    size, scanned, number, next_start = 0, 0, 0, None
    with path.open("rb") as stream:
        if b"\0" in stream.read(TEXT_PROBE_BYTES):
            raise ValidationError("binary_file", f"{path} is not a text file", {"path": str(path)})
        stream.seek(0)
        while raw := stream.readline(READ_LINE_BYTES):
            number += 1
            scanned += len(raw)
            if number < start:
                if scanned > READ_SCAN_BYTES:
                    break
                continue
            if len(lines) >= READ_LINES or size >= READ_BYTES:
                next_start = number
                break
            lines.append(mask_secrets(raw.decode("utf-8", "replace").rstrip("\r\n")))
            size += len(raw)
    return {"path": str(path), "start": start, "lines": lines, "next_start": next_start}


def read_tail(path: Path, lines: int) -> str:
    """The last ``lines`` of the text file ``path``, at most ``TAIL_BYTES`` of it."""
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - TAIL_BYTES))
        text = stream.read().decode("utf-8", "replace")
    return mask_secrets("\n".join(text.splitlines()[-lines:]))


class LogReader:
    """The gateway's logs: the ``*.log`` files in ``folder``, whose names sort by age. ``folder`` None: this
    gateway keeps no log files."""

    def __init__(self, folder: Path | None) -> None:
        self.folder = folder

    def search(
        self,
        names: Sequence[str],
        *,
        text: str | None = None,
        since: str | None = None,
        until: str | None = None,
        last: int | None = None,
    ) -> dict[str, Any]:
        """``lines`` with its limits checked, and where the logs are (``log_dir``). ``last``: how many lines,
        ``DEFAULT_LOG_LINES`` without it, at most ``MAX_LOG_LINES``."""
        for limit in (since, until):
            if limit is not None and LOG_TIME.fullmatch(limit) is None:
                raise ValidationError(
                    "invalid_arguments",
                    f"{limit!r} is not a log time: use YYYY-MM-DD, YYYY-MM-DD HH:MM or YYYY-MM-DD HH:MM:SS",
                    {"value": limit},
                )
        count = DEFAULT_LOG_LINES if last is None else max(1, min(last, MAX_LOG_LINES))
        lines = self.lines(names, text=text, since=since, until=until, last=count)
        return {"log_dir": None if self.folder is None else str(self.folder), "lines": lines}

    def lines(
        self,
        names: Sequence[str],
        *,
        text: str | None = None,
        since: str | None = None,
        until: str | None = None,
        last: int,
    ) -> list[str]:
        """The ``last`` lines that name one of ``names``, oldest first: with ``text`` in them (any case) when
        given, and logged from ``since`` to ``until`` when given (``YYYY-MM-DD[ HH:MM[:SS]]``, by the log's
        clock). The traceback that follows a line comes with it. Each line is cut to ``LOG_LINE_CHARS``."""
        if not names:
            return []
        wanted = text.lower() if text else None
        # A name is not part of a longer one: plan-2 does not match plan-21.
        naming = re.compile("|".join(f"{re.escape(name)}(?![\\w-])" for name in names))
        kept: deque[str] = deque(maxlen=last)
        for log, offset in self._newest():
            follow = 0  # traceback lines still kept after a kept line
            for line in _lines_of(log, offset):
                if LOG_STAMP.match(line) is None:
                    if follow and line.strip():
                        kept.append(mask_secrets(line[:LOG_LINE_CHARS]))
                        follow -= 1
                    continue
                follow = 0
                stamp = line[:19]
                if (since and stamp[: len(since)] < since) or (until and stamp[: len(until)] > until):
                    continue
                if naming.search(line) is None:
                    continue
                if wanted is not None and wanted not in line.lower():
                    continue
                kept.append(mask_secrets(line[:LOG_LINE_CHARS]))
                follow = TRACEBACK_LINES
        return list(kept)

    def all_lines(self) -> Iterator[str]:
        """Every line of the newest logs, oldest first, as it was written: not cut, nothing masked."""
        for log, offset in self._newest():
            yield from _lines_of(log, offset)

    def _newest(self) -> list[tuple[Path, int]]:
        """The logs to read, oldest first, each with the byte its reading starts at: the newest ``LOG_FILES``
        logs, together their newest ``LOG_SCAN_BYTES``."""
        if self.folder is None or not self.folder.is_dir():
            return []
        logs = sorted(path for path in self.folder.glob("*.log") if path.is_file())[-LOG_FILES:]
        chosen, budget = [], LOG_SCAN_BYTES
        for log in reversed(logs):  # the newest bytes first, within the budget
            if budget <= 0:
                break
            size = log.stat().st_size
            chosen.append((log, max(0, size - budget)))
            budget -= size
        return chosen[::-1]


def _lines_of(log: Path, offset: int) -> Iterator[str]:
    """The lines of ``log`` from byte ``offset`` on (a partial first line is skipped)."""
    with log.open("rb") as stream:
        if offset:
            stream.seek(offset)
            stream.readline()
        for raw in stream:
            yield raw.decode("utf-8", "replace").rstrip("\r\n")


__all__ = ["DEFAULT_LOG_LINES", "MAX_LOG_LINES", "READ_LINES", "LogReader", "read_page", "read_tail"]
