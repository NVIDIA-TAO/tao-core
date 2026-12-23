# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cooperative run control; no arbitrary PID adoption or implicit retries."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Thread
from typing import Any

from khai.core.cv.runs import ControlRequest
from khai.core.cv.vocab import StopCause
from khai.harness.cv.errors import RunCancelled

_LOG = logging.getLogger(__name__)


class RunControl:
    """The control a running step observes: a cancel request on the run (its ``control.json`` in the
    run store ``runs``), the run's wall-time deadline (Unix time; ``None``: no budget) and its loop
    deadline (``loop_deadline``, Unix time; ``None``: none), after which the loop starts no new round
    but nothing is cancelled.
    """

    def __init__(
        self,
        runs: Any,
        run_id: str,
        deadline: float | None = None,
        heartbeat_s: float = 1.0,
    ) -> None:
        self.runs, self.run_id, self.deadline = runs, run_id, deadline
        self.loop_deadline: float | None = None
        self._heartbeat_s = heartbeat_s

    def check_cancelled(self) -> None:
        """Raise ``RunCancelled`` (code: the stop cause) when the run's cancellation was requested or
        its deadline has passed.
        """
        if self.runs.control(self.run_id)["request"] == ControlRequest.CANCEL:
            raise RunCancelled(StopCause.CANCEL_REQUESTED.value, "The run was asked to stop")
        if self.deadline is not None and time.time() >= self.deadline:
            raise RunCancelled(StopCause.WALL_CLOCK_EXHAUSTED.value, "The run reached its deadline")

    @contextmanager
    def observing(self) -> Iterator[None]:
        """Heartbeat the run while the block runs (every ``runner.engine.heartbeat_s``), then release
        it.
        """
        stopped, interval = Event(), self._heartbeat_s

        def pulse():
            """Heartbeat every ``interval`` until the block ends; give up at the first failed write."""
            while not stopped.wait(interval):
                try:
                    self.runs.heartbeat(self.run_id)
                except Exception:
                    # Heartbeats are advisory; the next mandatory state write fails visibly.
                    _LOG.debug("Run heartbeat write failed; the heartbeat stops", exc_info=True)
                    return

        self.runs.heartbeat(self.run_id)
        thread = Thread(target=pulse, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join()
            self.runs.release_heartbeat(self.run_id)
