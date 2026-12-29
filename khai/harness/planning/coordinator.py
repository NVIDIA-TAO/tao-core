# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PlanRuntime: the plan scheduler (thread 2) and the plan executor (thread 3), started together, and with
them the plans' own driver when they have one (``PlanDriver``).

The application builds it once, lets the chat service wake it (``wake``) when a turn created a
plan or posted a plan command, starts it with the chat thread's ``ChatHost`` and event loop, and
stops it on shutdown. Stopping cancels the executions; their plans stay ``executing`` in the
backend's store and are submitted again by the next start once their lease has run out.
"""

import asyncio
from typing import Any

from khai.core.telemetry import TelemetryRecorder
from khai.harness.planning.manager import PlanScheduler
from khai.harness.planning.ports import PlanAgent, PlanBackend, PlanDriver
from khai.harness.projects.supervisor import PlanExecutor
from khai.harness.runtime.host import ChatHost

STOP_SECONDS = 10.0


class PlanRuntime:
    """Threads 2 and 3 of the gateway process."""

    def __init__(
        self,
        backend: PlanBackend,
        agent: PlanAgent,
        poll_seconds: float,
        max_executing_plans: int,
        telemetry: TelemetryRecorder | None = None,
        driver: PlanDriver | None = None,
    ) -> None:
        self.executor = PlanExecutor(backend, agent, poll_seconds, max_executing_plans, telemetry=telemetry)
        self.scheduler = PlanScheduler(backend, self.executor, poll_seconds, telemetry=telemetry)
        self.executor.on_done = self.scheduler.wake
        self._driver = driver

    def wake(self) -> None:
        """Let the scheduler look at the plans now. Thread-safe."""
        self.scheduler.wake()

    def progress(self, owner: str) -> dict[str, Any]:
        """What the plan threads last saw of ``owner``'s plans, without asking the backend:
        ``executing`` (the last status each executing plan read, ``PlanExecutor.live``), ``queued``
        and ``resuming`` (``PlanScheduler.waiting``). Thread-safe."""
        return {"executing": self.executor.live(owner), **self.scheduler.waiting(owner)}

    def start(self, host: ChatHost, chat_loop: asyncio.AbstractEventLoop) -> None:
        if self._driver is not None:
            self._driver.start()
        self.executor.start(host, chat_loop)
        self.scheduler.start(host, chat_loop)

    def stop(self) -> None:
        self.scheduler.stop(STOP_SECONDS)
        self.executor.stop(STOP_SECONDS)
        if self._driver is not None:
            self._driver.stop(STOP_SECONDS)
