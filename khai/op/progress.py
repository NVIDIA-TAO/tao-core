# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Job's progress lines and its cooperative cancel (the container contract, ``khai.core.cv.container``).

``container.run`` gives every Job one ``Progress`` over the Job's directory and makes it the active one (``active``)
while the operation runs. The loops that do the work (training steps, evaluation and embedding rows, mining and
labelling rows) call ``current().tick(Update(...))`` or iterate ``current().each(phase, items)``, components through
``Component.progress``, so no signature grows:

* ``tick`` appends one ``ProgressLine`` to ``progress.jsonl`` when the phase changes, else at most once per
  ``Pace.every_s`` per phase; ``finish`` writes the last held-back update and the end line. A line that cannot be
  written is logged once and never fails the Job.
* ``tick`` raises ``Cancelled`` once the ``cancel`` file exists or the deadline has passed (checked at most once per
  ``Pace.poll_s``); ``container.run`` turns it into ``Exit.CANCELLED`` and a ``JobFailure`` ``result.json`` (status
  ``cancelled``); the manifest lists the outputs written so far. A step that never ticks (one long load) is stopped
  only by the host's hard stop (the Project container is stopped).

Outside a Job (scripts, tests) ``current()`` is ``NO_PROGRESS``: its ticks do nothing.
"""
import json
import logging
import math
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sized
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

from khai.core.cv.container import CANCEL_FILE, PROGRESS_FILE, ProgressLine
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ErrorCategory, KhaiError

END_PHASE = "end"   # the phase of a Job's last line; its message says how the Job ended
LOG = logging.getLogger(__name__)
Item = TypeVar("Item")


@dataclass(frozen=True)
class Update:
    """One tick of a loop: its phase and, when known, the step, the number of steps, the epoch, metrics, a message."""

    phase: str
    step: int | None = None
    of: int | None = None
    epoch: int | None = None
    metrics: Mapping[str, float] | None = None
    message: str | None = None


@dataclass(frozen=True)
class Pace:
    """How often a Job reports and checks: at most one line per phase per ``every_s``, the cancel file and the deadline
    at most every ``poll_s``; ``deadline`` (zoned): when the Job cancels itself, or None.
    """

    every_s: float
    poll_s: float
    deadline: datetime | None = None


class Cancelled(KhaiError):
    """The Job stopped at a safe point: its cancel file appeared (``ErrorCode.CANCELLED``) or its deadline passed
    (``ErrorCode.DEADLINE_PASSED``).
    """

    category = ErrorCategory.CANCELLED


def _now() -> str:
    """The current UTC time in ISO 8601, to the millisecond, with ``Z``."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Progress:
    """The progress lines and cancel checks of the Job whose directory is ``directory``; ``clock``: monotonic seconds."""

    def __init__(self, directory: Path, pace: Pace, clock: Callable[[], float] = time.monotonic) -> None:
        self.lines, self.cancel = directory / PROGRESS_FILE, directory / CANCEL_FILE
        self.pace, self._clock = pace, clock
        self._phase, self._held, self._written = None, None, {}
        self._checked, self._broken = -math.inf, False

    def tick(self, update: Update) -> None:
        """Report ``update`` (rate-limited per phase) and raise ``Cancelled`` if the Job must stop."""
        now = self._clock()
        if update.phase != self._phase or now - self._written[update.phase] >= self.pace.every_s:
            self._write(update)
            self._phase, self._held, self._written[update.phase] = update.phase, None, now
        else:
            self._held = update
        if now - self._checked >= self.pace.poll_s:
            self._checked = now
            self.check()

    def each(self, phase: str, items: Iterable[Item]) -> Iterator[Item]:
        """``items``, ticking before each one (``step``: the items done, ``of``: their number when known)."""
        total = len(items) if isinstance(items, Sized) else None
        for step, item in enumerate(items):
            self.tick(Update(phase, step=step, of=total))
            yield item

    def check(self) -> None:
        """Raise ``Cancelled`` if the cancel file exists or the deadline has passed."""
        if self.cancel.exists():
            raise Cancelled(ErrorCode.CANCELLED.value, f"Cancelled: {CANCEL_FILE} was written", retryable=True)
        if self.pace.deadline is not None and datetime.now(timezone.utc) >= self.pace.deadline:
            raise Cancelled(ErrorCode.DEADLINE_PASSED.value, f"Cancelled: the deadline {self.pace.deadline.isoformat()} passed")

    def finish(self, message: str) -> None:
        """Write the last held-back update, then the end line (``message``: how the Job ended)."""
        if self._held is not None:
            self._write(self._held)
            self._held = None
        self._write(Update(END_PHASE, message=message))

    def _write(self, update: Update) -> None:
        """Append ``update`` as one validated ``ProgressLine``; a failure is logged once and never raised."""
        try:
            metrics = None if update.metrics is None else {name: float(value) for name, value in update.metrics.items()}
            line = ProgressLine.check({"t": _now(), "phase": update.phase, "step": update.step, "of": update.of,
                                       "epoch": update.epoch, "metrics": metrics, "message": update.message}, "progress")
            with self.lines.open("a") as stream:
                stream.write(json.dumps(line) + "\n")
                stream.flush()
        except (OSError, TypeError, ValueError) as error:   # progress is a report: it never fails the Job
            if not self._broken:
                LOG.warning("progress line not written to %s: %s", self.lines, error)
            self._broken = True


class _Silent(Progress):
    """Outside a Job: nothing to report, nothing to check."""

    def __init__(self) -> None:
        pass

    def tick(self, update: Update) -> None:
        pass

    def check(self) -> None:
        pass

    def finish(self, message: str) -> None:
        pass


NO_PROGRESS: Progress = _Silent()
_ACTIVE: ContextVar[Progress] = ContextVar("khai_progress", default=NO_PROGRESS)


@contextmanager
def active(progress: Progress) -> Iterator[Progress]:
    """Make ``progress`` the one ``current()`` returns while the block runs."""
    token = _ACTIVE.set(progress)
    try:
        yield progress
    finally:
        _ACTIVE.reset(token)


def current() -> Progress:
    """The running Job's ``Progress`` (``NO_PROGRESS`` outside a Job)."""
    return _ACTIVE.get()


__all__ = ["END_PHASE", "NO_PROGRESS", "Cancelled", "Pace", "Progress", "Update", "active", "current"]
