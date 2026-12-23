# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PlanScheduler (thread 2): submits plans to the plan executor and tells the user about them.

A plain thread that runs for the gateway's lifetime. Each round (``step``) it reads every
owner's plans (``PlanBackend.queue``), then:

1. tells the user what they were not told yet, in the session (``[automatic]`` and the item's
   ``text``, which the backend writes, then its ``raw_error`` if it has one, which the gateway
   agent's later turns do not read: ``automatic_message``): for CV, that a plan was submitted for
   execution, that a gear stage of a running plan ended, that a plan waits for the plan agent's
   decision longer than expected, that a plan ended (with the plan agent's last report, or the raw
   error of a plan that failed), and what the plan agent did about the user's plan command. A
   submitted/ended-stage/overdue-decision item is appended as a direct notice, with no Intake turn
   (``DIRECT_NOTICE_EVENTS``); a plan's end and a handled command start an automatic chat turn on
   the chat thread, so Intake reads them and says what they mean. A plan's end waits until
   the executor is done with the plan, so the message carries the plan agent's final report; a
   session that is busy is tried again next round, and each message is recorded as sent
   (``PlanBackend.reported``), so a restart neither loses nor repeats it (``to_report`` is a
   transactional outbox);
2. has the executor handle the pending plan commands of plans no execution drives (queued or
   ended);
3. resumes each failed plan whose automatic resume is due (``resuming``: its gap analysis' VLM
   endpoint rate-limited it; ``PlanBackend.resume``), logged as ``plan.auto_resumed``; the next
   round submits it like any started plan nobody drives;
4. while the executor has a free slot, submits the oldest started plan nobody drives (after a
   restart), then the oldest queued plan.

The state of every plan is in the backend's store, so the scheduler keeps none of its own; it only
remembers which plans its last round saw waiting (``waiting``: queued for a free executor slot, or
failed until their automatic resume), for a live progress view. A round runs when ``wake`` is called
(a plan was created, an execution or a plan command's handling ended) and at least every
``poll_seconds``.
"""

import asyncio
import heapq
import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from khai.core.errors import ConflictError, KhaiError, NotFoundError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.harness.logs import bind, log_event
from khai.harness.planning.ports import PlanBackend
from khai.harness.projects.supervisor import PlanExecutor
from khai.harness.runtime.host import ChatHost

_LOGGER = logging.getLogger(__name__)
CHAT_CALL_SECONDS = 30.0

# Marks a chat turn the plan scheduler started, not the user (the chat CLI shows these turns as
# plan updates: khai.apps ``cli/render.py`` ``AUTOMATIC_PREFIX``).
AUTOMATIC_PREFIX = "[automatic]"
# An item's raw error (``to_report`` ``raw_error``, such as why a plan failed) ends its automatic
# message, after this line: the user sees it as it is and Intake reads it in that turn to explain it,
# but the gateway agent's later turns get the message without it (``without_raw_error``), so its
# context keeps only Intake's own summary.
RAW_ERROR_HEADER = "Raw error:"
RAW_ERROR_LEFT_OUT = "(The raw error was shown to the user and is left out here.)"
RAW_ERROR_MAX_CHARS = 16_000  # longer is cut, so the message stays within a chat turn's limit

# The ``to_report`` events delivered as a direct transcript notice (``ChatHost.post_notice``), with
# no Intake turn: a plan's start, a stage's end and an overdue decision need nobody's reply, so
# nobody reads them. A plan's end and a handled plan command still start a turn, so Intake reads
# them and says what they mean.
DIRECT_NOTICE_EVENTS = frozenset({"submitted", "progress", "decision_overdue"})


def automatic_message(item: Mapping[str, Any]) -> str:
    """The automatic chat turn telling the user about a ``to_report`` item: ``AUTOMATIC_PREFIX``, its
    ``text``, then its ``raw_error`` (if any; at most ``RAW_ERROR_MAX_CHARS``) under
    ``RAW_ERROR_HEADER``."""
    text = f"{AUTOMATIC_PREFIX} {item['text']}"
    raw = item.get("raw_error")
    if not raw:
        return text
    if len(raw) > RAW_ERROR_MAX_CHARS:
        raw = f"{raw[:RAW_ERROR_MAX_CHARS]}\n[... cut: {len(raw) - RAW_ERROR_MAX_CHARS} more characters]"
    return f"{text}\n\n{RAW_ERROR_HEADER}\n{raw}"


def without_raw_error(content: str) -> str:
    """A message as the gateway agent's later turns read it: an automatic message's raw error (all
    after ``RAW_ERROR_HEADER``) replaced by ``RAW_ERROR_LEFT_OUT``; any other message unchanged."""
    if not content.startswith(AUTOMATIC_PREFIX):
        return content
    text, header, _ = content.partition(f"\n\n{RAW_ERROR_HEADER}\n")
    return f"{text}\n\n{RAW_ERROR_LEFT_OUT}" if header else content


def queue_places(
    plans: Mapping[str, Any], free_slots: int, executing_here: Callable[[str], bool]
) -> list[dict[str, Any]]:
    """Each queued plan of ``plans`` (``PlanBackend.queue``) with its place in the queue: ``position``
    (1: the next to start) of ``queue_length``, and ``estimated_wait_seconds`` until it starts, as of
    ``estimated_at`` (epoch seconds).

    The estimate hands out the executor's slots (its ``free_slots`` and those of the plans it runs,
    ``executing_here``) in the order the scheduler submits plans: the started plans nobody drives
    first, then the queued ones, oldest first. Each plan holds its slot for its ``remaining_seconds``
    or ``expected_seconds``; a plan whose run time is not known holds it for good, so a plan waiting
    behind it has no estimate (None).
    """
    executing = list(plans.get("executing", ()))
    here = [plan for plan in executing if executing_here(plan["plan_id"])]
    slots = [_run_time(plan.get("remaining_seconds")) for plan in here] + [0.0] * max(0, free_slots)
    heapq.heapify(slots)
    for plan in executing:
        if plan not in here:
            _occupy(slots, plan.get("remaining_seconds"))
    queued, now = list(plans.get("queued", ())), time.time()
    places = []
    for position, plan in enumerate(queued, start=1):
        start = _occupy(slots, plan.get("expected_seconds"))
        places.append(
            {
                **plan,
                "position": position,
                "queue_length": len(queued),
                "estimated_wait_seconds": None if math.isinf(start) else round(start),
                "estimated_at": now,
            }
        )
    return places


def _run_time(seconds: float | None) -> float:
    """A plan's expected run time in the estimate; an unknown one holds its slot for good."""
    return math.inf if seconds is None else max(0.0, float(seconds))


def _occupy(slots: list[float], seconds: float | None) -> float:
    """Give the slot that frees first to a plan expected to run ``seconds``; when the plan starts."""
    if not slots:
        return math.inf
    start = heapq.heappop(slots)
    heapq.heappush(slots, start + _run_time(seconds))
    return start


class PlanScheduler:
    """Submit plans and report them (see the module docstring)."""

    def __init__(
        self,
        backend: PlanBackend,
        executor: PlanExecutor,
        poll_seconds: float,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self._telemetry = telemetry
        self._backend = backend
        self._executor = executor
        self._poll_seconds = poll_seconds
        self._wake: queue.Queue[None] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._host: ChatHost | None = None
        self._chat_loop: asyncio.AbstractEventLoop | None = None
        self._waiting_lock = threading.Lock()
        self._waiting: dict[str, list[Mapping[str, Any]]] = {"queued": [], "resuming": []}

    def waiting(self, owner: str) -> dict[str, list[Mapping[str, Any]]]:
        """The plans of ``owner`` the last round saw waiting: ``queued`` (for a free executor slot,
        each with its place in the queue of every owner's plans: ``queue_places``) and ``resuming``
        (failed until their automatic resume, with its ``resume_at``). Thread-safe."""
        with self._waiting_lock:
            return {
                kind: [dict(plan) for plan in plans if plan["owner"] == owner]
                for kind, plans in self._waiting.items()
            }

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
        with observe(self._telemetry, "plan.scheduler_tick", component="plan_scheduler", category="planning"):
            plans = self._backend.queue()
            queued = queue_places(plans, self._executor.free_slots, self._executor.executing)
            with self._waiting_lock:
                self._waiting = {"queued": queued, "resuming": list(plans.get("resuming", ()))}
            for item in plans["to_report"]:
                if item["event"] == "ended" and self._executor.busy(item["plan_id"]):
                    continue  # the plan supervisor's last report is stored when its run ends
                self._report(item)
            for plan in plans["commands"]:
                if self._executor.handle_commands(plan):
                    log_event(
                        _LOGGER, "plan.commands_handed", plan_id=plan["plan_id"], session_id=plan["owner"]
                    )
            for plan in plans.get("resuming", ()):
                if plan["due"] and self._resume(plan):
                    self.wake()  # submit it in the next round, without waiting a poll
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

    def _resume(self, plan: Mapping[str, Any]) -> bool:
        """Resume the failed plan whose automatic resume is due; whether it was. Its key names the
        failure (its ``resume_at``), so a retried round never resumes it twice, and a plan resumed or
        stopped meanwhile is left as it is."""
        key = f"auto-resume-{plan['plan_id']}-{plan['resume_at']}"
        with bind(session_id=plan["owner"], plan_id=plan["plan_id"]):
            try:
                resumed = self._backend.resume(plan["owner"], plan["plan_id"], key)
            except ConflictError as error:
                code = error.info.code
                log_event(_LOGGER, "plan.auto_resume_skipped", level=logging.DEBUG, error_code=code)
                return False
            log_event(
                _LOGGER,
                "plan.auto_resumed",
                resume_at=plan["resume_at"],
                auto_resumes=plan.get("auto_resumes", 0) + 1,
                status=resumed.get("status"),
            )
            return True

    def _report(self, item: Mapping[str, Any]) -> None:
        """Tell the user about ``item`` and record it, logged as ``plan.reported``; a busy session is
        tried next round."""
        with bind(session_id=item["owner"], plan_id=item["plan_id"]):
            self._tell(item)

    def _tell(self, item: Mapping[str, Any]) -> None:
        try:
            if item["event"] in DIRECT_NOTICE_EVENTS:
                self._notice(item)
            else:
                self._on_chat_thread(item["owner"], automatic_message(item))
        except ConflictError:
            log_event(_LOGGER, "plan.report_deferred", level=logging.DEBUG, report=item["event"])
            return
        except NotFoundError:
            pass  # no such chat session: nobody to tell
        self._backend.reported(item["owner"], item["plan_id"], item["event"], item.get("ref"))
        log_event(_LOGGER, "plan.reported", report=item["event"], ref=item.get("ref"))

    def _notice(self, item: Mapping[str, Any]) -> None:
        """Deliver ``item`` as a direct notice on the chat thread (no Intake turn): the same
        ``automatic_message`` an automatic turn carries, appended to the session's history."""
        if self._host is None or self._chat_loop is None:
            raise RuntimeError("the plan scheduler is not started")
        request_id = f"plan-notice-{item['plan_id']}-{item['event']}-{item.get('ref') or 'plan'}"
        future = asyncio.run_coroutine_threadsafe(
            self._host.post_notice(
                item["owner"], automatic_message(item), item["plan_id"], request_id
            ),
            self._chat_loop,
        )
        future.result(CHAT_CALL_SECONDS)

    def _on_chat_thread(self, session_id: str, text: str) -> None:
        if self._host is None or self._chat_loop is None:
            raise RuntimeError("the plan scheduler is not started")
        future = asyncio.run_coroutine_threadsafe(
            self._host.start_turn(session_id, text), self._chat_loop
        )
        future.result(CHAT_CALL_SECONDS)
