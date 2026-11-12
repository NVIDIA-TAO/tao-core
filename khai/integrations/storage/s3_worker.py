# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run blocking SDK work in worker threads that stop cooperatively when cancelled.

``asyncio.to_thread`` cannot interrupt a running thread. Work therefore receives a
``threading.Event``: cancelling the awaiting task sets it, and the work checks it
between steps and inside transfer progress callbacks. The awaiting task re-raises
``CancelledError`` only once the thread has finished, so the work's own cleanup has
completed by then, unless the thread outlives a bounded settle period.
"""

import asyncio
import concurrent.futures
import logging
import threading
import time
from collections.abc import Callable, Collection
from typing import Any, TypeVar

_logger = logging.getLogger(__name__)
_Result = TypeVar("_Result")


class TransferCancelled(concurrent.futures.CancelledError):
    """Raised inside a worker thread once its caller was cancelled or its storage closed.

    It subclasses ``concurrent.futures.CancelledError`` on purpose: botocore re-raises
    that type instead of retrying the interrupted request, and s3transfer then fails the
    transfer at once and aborts a multipart upload.
    """


def raise_if_cancelled(cancel: threading.Event) -> None:
    """Stop the current worker step once cancellation was requested."""
    if cancel.is_set():
        raise TransferCancelled


def abort_on_cancel(cancel: threading.Event) -> Callable[[int], None]:
    """Return a transfer progress callback that aborts the transfer once ``cancel`` is set."""

    def abort_if_cancelled(_bytes_transferred: int) -> None:
        raise_if_cancelled(cancel)

    return abort_if_cancelled


def start_worker(
    work: Callable[[threading.Event], _Result], cancel: threading.Event
) -> "asyncio.Future[_Result]":
    """Run ``work(cancel)`` in a thread; its outcome is retrieved even if nobody awaits it."""
    worker = asyncio.ensure_future(asyncio.to_thread(work, cancel))
    worker.add_done_callback(_retrieve_outcome)
    return worker


async def settle(workers: Collection["asyncio.Future[Any]"], limit_seconds: float) -> bool:
    """Wait up to ``limit_seconds`` for worker threads to finish.

    Cancellation of the waiting task is absorbed so that cleanup is not cut short. The
    return value tells whether that happened, so the caller can re-raise it. Workers still
    running at the limit are logged and abandoned.
    """
    interrupted = False
    deadline = time.monotonic() + limit_seconds
    pending = {worker for worker in workers if not worker.done()}
    while pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _logger.warning(
                "%d S3 worker thread(s) still running after %.0f s; no longer waiting",
                len(pending),
                limit_seconds,
            )
            break
        try:
            _, pending = await asyncio.wait(pending, timeout=remaining)
        except asyncio.CancelledError:
            interrupted = True
    return interrupted


async def run_cooperatively(
    work: Callable[[threading.Event], _Result],
    limit_seconds: float,
    discard: Callable[[_Result], None] | None = None,
) -> _Result:
    """Await ``work`` in a worker thread, stopping it cooperatively if cancelled.

    On cancellation the work is flagged and awaited for up to ``limit_seconds`` before
    ``CancelledError`` is re-raised. A result the work still produced after the flag was
    set is handed to ``discard``, so resources it holds are released, including one that
    arrives only after the wait gave up.
    """
    cancel = threading.Event()
    worker = start_worker(work, cancel)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel.set()
        await settle((worker,), limit_seconds)
        if discard is not None:
            _discard_on_success(worker, discard)
        raise


def _discard_on_success(worker: "asyncio.Future[_Result]", discard: Callable[[_Result], None]) -> None:
    """Hand the worker's result to ``discard`` now, or when the worker eventually succeeds."""
    if not worker.done():
        worker.add_done_callback(lambda finished: _discard_on_success(finished, discard))
    elif _succeeded(worker):
        discard(worker.result())


def _succeeded(worker: "asyncio.Future[Any]") -> bool:
    return worker.done() and not worker.cancelled() and worker.exception() is None


def _retrieve_outcome(worker: "asyncio.Future[Any]") -> None:
    if not worker.cancelled():
        worker.exception()
