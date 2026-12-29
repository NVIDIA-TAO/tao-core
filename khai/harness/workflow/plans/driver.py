# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The thread that keeps the plans going.

It looks every few seconds, and at once after ``wake``, which plans KHAI can do something for
(``PlanWork.due``), and does that in a thread for each plan. So a gear that runs for hours holds up no other
plan, and neither does an error: the plan that it happened to waits, and is tried again later. The driver also
has the report of a plan written again when a round has ended.

All state is in the database. A gateway that stops leaves running steps on their workers, and the next one
goes on with them.
"""

import logging
import threading
import time
from collections.abc import Sequence
from typing import Protocol

from khai.harness.logs import bind
from khai.harness.workflow.plans.work import PlanWork

_LOGGER = logging.getLogger(__name__)


class Background(Protocol):
    """Other work of the gateway that uses the engine and belongs to no plan. It has threads of its own."""

    def start(self) -> None:
        """Start, and return at once."""
        ...

    def stop(self, timeout: float) -> None:
        """End within ``timeout`` seconds. The engine is closed already."""
        ...


class PlanDriver:
    """Does the work of ``work`` in the background. ``tick_seconds``: how often it looks. ``beside``: what
    else goes on for as long as the plans do."""

    def __init__(
        self, work: PlanWork, *, tick_seconds: float = 2.0, beside: Sequence[Background] = ()
    ) -> None:
        self.work, self.beside = work, tuple(beside)
        self._tick = tick_seconds
        self._woken, self._stopping = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._busy: dict[str, threading.Thread] = {}
        self._errors: dict[str, int] = {}  # how often in a row the work on a plan failed
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start looking."""
        self._thread = threading.Thread(target=self._run, name="khai-plan-driver", daemon=True)
        self._thread.start()
        for other in self.beside:
            other.start()

    def wake(self) -> None:
        """Look now: something has changed. Can be called from any thread."""
        self._woken.set()

    def stop(self, timeout: float) -> None:
        """Stop looking, and let go of the runs. What runs on the workers goes on."""
        self._stopping.set()
        self.wake()
        self.work.engine.close()
        until = time.monotonic() + timeout
        for other in self.beside:
            other.stop(max(0.0, until - time.monotonic()))
        with self._lock:
            threads = [self._thread, *self._busy.values()]
        for thread in threads:
            if thread is not None:
                thread.join(max(0.0, until - time.monotonic()))

    def look(self) -> None:
        """Start the work on every plan that is due and that no thread works on yet."""
        for plan_id in self.work.due():
            with self._lock:
                if plan_id in self._busy or self._stopping.is_set():
                    continue
                thread = threading.Thread(target=self._work_on, args=(plan_id,), name=plan_id, daemon=True)
                self._busy[plan_id] = thread
                thread.start()
        self.work.refresh_reports()

    def _run(self) -> None:
        while not self._stopping.is_set():
            self._woken.clear()
            try:
                self.look()
            except Exception:  # whatever goes wrong with one look, the plans still need the next one
                _LOGGER.exception("The plans could not be looked at; trying again")
            self._woken.wait(self._tick)

    def _work_on(self, plan_id: str) -> None:
        with bind(plan_id=plan_id):
            try:
                self.work.carry_on(plan_id)
                self._errors.pop(plan_id, None)
            except Exception as error:  # a mistake in KHAI may hold up this plan, but no other one
                if self._stopping.is_set():  # the gateway closes: the next one goes on with what was saved
                    _LOGGER.info("The work on plan %s ended with the gateway: %s", plan_id, error)
                    return
                _LOGGER.exception("The work on plan %s failed", plan_id)
                self._errors[plan_id] = times = self._errors.get(plan_id, 0) + 1
                self.work.held_up(plan_id, error, times)
            finally:
                with self._lock:
                    self._busy.pop(plan_id, None)


__all__ = ["Background", "PlanDriver"]
