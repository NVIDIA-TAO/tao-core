# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PlanScheduler (thread 2): submits plans to the plan executor and tells the user about them.

A plain thread that runs for the gateway's lifetime. Each round (``step``) it reads every
owner's plans (``PlanBackend.queue``), then:

1. tells the user what they were not told yet, as an automatic chat turn on the chat thread
   (``[automatic]`` and the item's ``text``, which the backend writes): for CV, that a plan was
   submitted for execution, that a gear stage of a running plan ended, that a plan waits for the
   plan agent's decision longer than expected, that a plan ended (with the plan agent's last
   report), and what the plan agent did about the user's plan command; a plan's end waits until
   the executor is done with the plan, so the message carries the plan agent's final report; a
   session that is busy is tried again next round, and each message is recorded as sent
   (``PlanBackend.reported``), so a restart neither loses nor repeats it (``to_report`` is a
   transactional outbox);
2. has the executor handle the pending plan commands of plans no execution drives (queued or
   ended);
3. while the executor has a free slot, submits the oldest started plan nobody drives (after a
   restart), then the oldest queued plan.

The state of every plan is in the backend's store, so the scheduler keeps none of its own. A round
runs when ``wake`` is called (a plan was created, an execution or a plan command's handling ended)
and at least every ``poll_seconds``.
"""

import asyncio
import logging
import queue
import threading
from collections.abc import Mapping
from typing import Any

from khai.core.errors import ConflictError, KhaiError, NotFoundError
from khai.harness.logs import bind, log_event
from khai.harness.planning.ports import PlanBackend
from khai.harness.projects.supervisor import PlanExecutor
from khai.harness.runtime.host import ChatHost

_LOGGER = logging.getLogger(__name__)
CHAT_CALL_SECONDS = 30.0

# Marks a chat turn the plan scheduler started, not the user (the chat CLI shows these turns as
# plan updates: khai.apps ``cli/render.py`` ``AUTOMATIC_PREFIX``).
AUTOMATIC_PREFIX = "[automatic]"


class PlanScheduler:
    """Submit plans and report them (see the module docstring)."""

    def __init__(
        self,
        backend: PlanBackend,
        executor: PlanExecutor,
        poll_seconds: float,
    ) -> None:
        self._backend = backend
        self._executor = executor
        self._poll_seconds = poll_seconds
        self._wake: queue.Queue[None] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._host: ChatHost | None = None
        self._chat_loop: asyncio.AbstractEventLoop | None = None

    def wake(self) -> None:
        """Run a round now. Thread-safe."""
        self._wake.put_nowait(None)

    def start(self, host: ChatHost, chat_loop: asyncio.AbstractEventLoop) -> None:
        """Start thread 2."""
        self._host, self._chat_loop = host, chat_loop
        self._thread = threading.Thread(target=self._run, name="khai-plan-scheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout: float) -> None:
        self._stop.set()
        self.wake()
        if self._thread is not None:
            self._thread.join(timeout)

    def step(self) -> None:
        """One round: report, then submit (see the module docstring)."""
        plans = self._backend.queue()
        for item in plans["to_report"]:
            if item["event"] == "ended" and self._executor.busy(item["plan_id"]):
                continue  # the plan supervisor's last report is stored when its run ends
            self._report(item)
        for plan in plans["commands"]:
            if self._executor.handle_commands(plan):
                log_event(
                    _LOGGER, "plan.commands_handed", plan_id=plan["plan_id"], session_id=plan["owner"]
                )
        waiting = [
            plan
            for plan in plans["executing"]
            if not plan["leased"] and not self._executor.executing(plan["plan_id"])
        ]
        for plan in [*waiting, *plans["queued"]]:
            if self._executor.free_slots <= 0:
                return
            if self._executor.submit(plan):
                log_event(_LOGGER, "plan.submitted", plan_id=plan["plan_id"], session_id=plan["owner"])

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.step()
            except KhaiError as error:
                _LOGGER.warning("plan scheduler round failed: %s", error.info.message)
            except Exception:
                _LOGGER.exception("plan scheduler round failed unexpectedly")
            try:
                self._wake.get(timeout=self._poll_seconds)
            except queue.Empty:
                pass

    def _report(self, item: Mapping[str, Any]) -> None:
        """Tell the user about ``item`` and record it, logged as ``plan.reported``; a busy session is
        tried next round."""
        with bind(session_id=item["owner"], plan_id=item["plan_id"]):
            self._tell(item)

    def _tell(self, item: Mapping[str, Any]) -> None:
        try:
            self._on_chat_thread(item["owner"], f"{AUTOMATIC_PREFIX} {item['text']}")
        except ConflictError:
            log_event(_LOGGER, "plan.report_deferred", level=logging.DEBUG, report=item["event"])
            return
        except NotFoundError:
            pass  # no such chat session: nobody to tell
        self._backend.reported(item["owner"], item["plan_id"], item["event"], item.get("ref"))
        log_event(_LOGGER, "plan.reported", report=item["event"], ref=item.get("ref"))

    def _on_chat_thread(self, session_id: str, text: str) -> None:
        if self._host is None or self._chat_loop is None:
            raise RuntimeError("the plan scheduler is not started")
        future = asyncio.run_coroutine_threadsafe(
            self._host.start_turn(session_id, text), self._chat_loop
        )
        future.result(CHAT_CALL_SECONDS)
