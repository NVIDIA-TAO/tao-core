# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PlanExecutor (thread 3): the project supervisor; drives submitted plans to their end with the plan
agent (for CV, the plan supervisor).

It runs its own event loop on its own thread. ``submit`` (called by the plan scheduler, thread
2) schedules one plan's execution on that loop, up to ``max_plans`` at a time. Executing a plan:

1. a queued plan is started (``PlanBackend.start``, which takes this executor's lease);
2. every ``poll_seconds`` ``PlanBackend.status`` with ``lease`` advances the plan (for CV it
   reconciles the gears) and renews the lease, and the plan agent is woken: for a pending plan
   command (the user commanded a change or a stop of the plan) first, then for ``next``
   ``decide`` (a gear stage ended). Its report is stored with the plan (``record_run``, which
   marks the plan command handled) and its private history in the chat database
   (``ChatHost.store_agent_run`` on the chat thread). For ``next`` ``gear_decision`` (a running
   gear stage parked on a decision) the executor answers it with an agent task (``tasks``; the
   decision's recommendation when no agent is configured) and posts the answer
   (``PlanBackend.answer_decision``);
3. when the plan has ended, waits idle for a follow-up (an idle plan holds no slot — a follow-up
   starts it again through the queue), or another executor holds its lease, the execution ends and
   ``on_done`` tells the scheduler.

The last status each executing plan read (2.) is kept until its execution ends: ``live`` serves
it to a live progress view without another backend call.

``handle_commands`` wakes the plan agent for the pending plan commands of a plan no
execution drives (queued, idle, or ended); it takes no execution slot.

A failed plan agent run is logged and retried on the next poll; the plan keeps waiting.
``step`` is one round of 2, so it can be tested without threads.
"""

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError, Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any, TypeVar

from khai.core.errors import KhaiError
from khai.core.telemetry import TelemetryRecorder, observe
from khai.harness.agents.agent_tasks import AgentTask, AgentTasks, DefaultAnswers
from khai.harness.logs import bind, log_event
from khai.harness.planning.ports import PlanAgent, PlanBackend
from khai.harness.runtime.host import ChatHost

_LOGGER = logging.getLogger(__name__)
T = TypeVar("T")
EARLIER_REPORTS = 5
LEASED = "plan_leased"


class PlanExecutor:
    """Execute submitted plans on thread 3's event loop (see the module docstring)."""

    def __init__(
        self,
        backend: PlanBackend,
        agent: PlanAgent,
        poll_seconds: float,
        max_plans: int,
        tasks: AgentTasks | None = None,
        telemetry: TelemetryRecorder | None = None,
    ) -> None:
        self._telemetry = telemetry
        self.executor_id = f"executor-{uuid.uuid4().hex[:12]}"
        self._backend = backend
        self.select_agents = None
        self._agent = agent
        self._tasks = tasks or DefaultAnswers()
        self._poll_seconds = poll_seconds
        self._max_plans = max_plans
        self._lock = threading.Lock()  # guards _executing: thread 2 submits, thread 3 finishes
        self._executing: dict[str, Future[None]] = {}
        self._handling: dict[str, Future[None]] = {}  # plans whose commands handle_commands handles
        # The last status each executing plan read: its owner, the status and when (epoch seconds).
        self._latest: dict[str, tuple[str, Mapping[str, Any], float]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._host: ChatHost | None = None
        self._chat_loop: asyncio.AbstractEventLoop | None = None
        self.on_done: Callable[[], None] = lambda: None

    def start(self, host: ChatHost, chat_loop: asyncio.AbstractEventLoop) -> None:
        """Start thread 3 and its event loop."""
        self._host, self._chat_loop = host, chat_loop
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="khai-plan-executor", daemon=True)
        self._thread.start()

    def stop(self, timeout: float) -> None:
        """Cancel the executions (their plans resume on the next start) and stop thread 3."""
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        cancelled = asyncio.run_coroutine_threadsafe(_cancel_all(), loop)
        try:
            cancelled.result(timeout)
        except (FutureTimeoutError, CancelledError):
            _LOGGER.warning("plan executions did not stop within %s s", timeout)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout)

    @property
    def free_slots(self) -> int:
        with self._lock:
            return self._max_plans - len(self._executing)

    def executing(self, plan_id: str) -> bool:
        with self._lock:
            return plan_id in self._executing

    def busy(self, plan_id: str) -> bool:
        """Whether this executor still executes ``plan_id`` or handles its plan commands: the plan
        agent's last report may not be stored yet. Thread-safe."""
        with self._lock:
            return plan_id in self._executing or plan_id in self._handling

    def live(self, owner: str) -> list[dict[str, Any]]:
        """The last status (``status``) each plan of ``owner`` executing here read, and when
        (``read_at``, epoch seconds), oldest plan first; a plan that ended is left out. Thread-safe."""
        with self._lock:
            return [
                {"status": status, "read_at": read_at}
                for plan_id, (who, status, read_at) in self._latest.items()
                if who == owner and plan_id in self._executing
            ]

    def submit(self, plan: Mapping[str, Any]) -> bool:
        """Execute ``plan`` (a ``queue`` entry) on thread 3; False when it is already
        executing here or there is no free slot. Thread-safe."""
        if self._loop is None:
            raise RuntimeError("the plan executor is not started")
        with self._lock:
            if plan["plan_id"] in self._executing or len(self._executing) >= self._max_plans:
                return False
            future = asyncio.run_coroutine_threadsafe(self._execute(dict(plan)), self._loop)
            self._executing[plan["plan_id"]] = future
        future.add_done_callback(lambda done: self._finished(plan["plan_id"], done))
        return True

    def handle_commands(self, plan: Mapping[str, Any]) -> bool:
        """Wake the plan agent for the pending plan commands of ``plan`` (a ``queue``
        ``commands`` entry) on thread 3; False when they are already being handled. Thread-safe."""
        if self._loop is None:
            raise RuntimeError("the plan executor is not started")
        plan_id = plan["plan_id"]
        with self._lock:
            if plan_id in self._handling or plan_id in self._executing:
                return False
            future = asyncio.run_coroutine_threadsafe(self._handle_commands(dict(plan)), self._loop)
            self._handling[plan_id] = future
        future.add_done_callback(lambda done: self._handled(plan_id, done))
        return True

    async def step(self, plan: Mapping[str, Any]) -> bool:
        """One round for an executing plan: advance it, and wake the plan agent for a pending
        plan command or a decision. True when this execution is over (the plan ended, waits idle
        for a follow-up, or another executor drives it)."""
        owner, plan_id = plan["owner"], plan["plan_id"]
        try:
            status = await self._call(self._backend.status, owner, plan_id, self.executor_id)
        except KhaiError as error:
            if error.info.code == LEASED:
                return True
            raise
        with self._lock:
            if status["next"] in ("done", "follow_up"):
                self._latest.pop(plan_id, None)
            else:
                self._latest[plan_id] = (owner, status, time.time())
        if status["commands"]:
            await self._supervise(owner, plan_id, status["commands"][0])
            return False
        if status["next"] in ("done", "follow_up"):
            # an idle task plan waits for a follow-up or a close: this execution is over; the
            # plan re-enters through the queue when its next stage starts
            return True
        if status["next"] == "decide":
            await self._supervise(owner, plan_id)
        if status["next"] == "gear_decision":
            await self._answer(owner, plan_id, status)
        return False

    async def _answer(self, owner: str, plan_id: str, status: Mapping[str, Any]) -> None:
        """Answer the running stage's parked decision with an agent task and post the answer."""
        decision = status["decision"]
        task = AgentTask(
            name=f"decide.{decision['point']}",
            request={key: decision.get(key) for key in ("question", "context", "recommendation")},
            result_schema=decision["answer_schema"],
            default=decision["recommendation"],
        )
        tasks = self.select_agents(plan_id)[1] if self.select_agents else self._tasks
        outcome = await asyncio.to_thread(tasks.run, task)
        answer = {
            "attempt": status["active"]["attempt"],
            "step": decision["step"],
            "answer": outcome.result,
            "answered_by": outcome.answered_by.value,
        }
        if outcome.provenance is not None:
            answer["provenance"] = dict(outcome.provenance)
        await self._call(self._backend.answer_decision, owner, plan_id, answer)
        log_event(
            _LOGGER,
            "plan.gear_decision",
            point=decision["point"],
            step=decision["step"],
            answered_by=outcome.answered_by.value,
        )

    async def _execute(self, plan: dict[str, Any]) -> None:
        """Execute ``plan`` until it ends, logged as ``plan.execution_started`` and
        ``plan.execution_ended`` with the plan's ids."""
        with observe(
            self._telemetry,
            "plan.execution",
            component="project_supervisor",
            category="planning",
            plan_id=plan["plan_id"],
            session_id=plan["owner"],
        ):
            with bind(session_id=plan["owner"], plan_id=plan["plan_id"]):
                log_event(_LOGGER, "plan.execution_started", executor=self.executor_id)
                await self._drive(plan)
                log_event(_LOGGER, "plan.execution_ended", executor=self.executor_id)

    async def _drive(self, plan: dict[str, Any]) -> None:
        owner, plan_id = plan["owner"], plan["plan_id"]
        if plan.get("status") is None:  # a queued entry has no status: start it
            await self._call(self._backend.start, owner, plan_id, self.executor_id)
        while True:
            try:
                if await self.step(plan):
                    return
            except KhaiError as error:
                _LOGGER.warning("plan %s: %s", plan_id, error.info.message)
            await asyncio.sleep(self._poll_seconds)

    async def _handle_commands(self, plan: dict[str, Any]) -> None:
        """Each pending plan command once, oldest first, read again before each one (handling
        one can move the rest to the plan that replaced this one); one that fails waits for the
        next round of the scheduler."""
        owner, plan_id = plan["owner"], plan["plan_id"]
        with bind(session_id=owner, plan_id=plan_id):
            handled: set[str] = set()
            while True:
                status = await self._call(self._backend.status, owner, plan_id)
                pending = [c for c in status["commands"] if c["command_id"] not in handled]
                if not pending:
                    return
                handled.add(pending[0]["command_id"])
                if not await self._supervise(owner, plan_id, pending[0]):
                    return

    async def _supervise(self, owner: str, plan_id: str, command: Mapping[str, Any] | None = None) -> bool:
        """Run the plan agent for a plan command, or for a decision; True when it reported."""
        with observe(
            self._telemetry,
            "plan.supervise",
            component="project_supervisor",
            category="planning",
            plan_id=plan_id,
            session_id=owner,
        ):
            log_event(
                _LOGGER,
                "plan.supervise",
                plan_id=plan_id,
                wake="decide" if command is None else "command",
                command_id=None if command is None else command["command_id"],
                kind=None if command is None else command["kind"],
            )
            earlier = await self._call(self._backend.runs, owner, plan_id, EARLIER_REPORTS)
            agent = self.select_agents(plan_id)[0] if self.select_agents else self._agent
            hosted = self._host is not None and hasattr(self._host, "supervise_agent")
            if hosted:
                assert self._chat_loop is not None
                future = asyncio.run_coroutine_threadsafe(
                    self._host.supervise_agent(owner, agent, plan_id, command, earlier),
                    self._chat_loop,
                )
                run = await asyncio.wrap_future(future)
            else:
                run = await agent.supervise(owner, plan_id, command, earlier)
            if run.report:
                record = {"agent": agent.name, "report": run.report}
                if command is not None:
                    record["command_id"] = command["command_id"]
                await self._call(self._backend.record_run, owner, plan_id, record)
            if not hosted:
                await self._store_history(owner, run)
            if run.error is not None:
                _LOGGER.warning("plan agent for plan %s failed: %s", plan_id, run.error.info.message)
            return bool(run.report)

    async def _store_history(self, owner: str, run: Any) -> None:
        """Store the run's private history on the chat thread; a failure is only logged."""
        if self._host is None or self._chat_loop is None:
            return
        future = asyncio.run_coroutine_threadsafe(self._host.store_agent_run(owner, run), self._chat_loop)
        try:
            await asyncio.wrap_future(future)
        except KhaiError as error:
            _LOGGER.warning("plan agent history not stored: %s", error.info.message)

    async def _call(self, call: Callable[..., T], *arguments: Any) -> T:
        """A blocking backend call on a worker thread, so this loop stays free."""
        return await asyncio.to_thread(call, *arguments)

    def _finished(self, plan_id: str, done: Future[None]) -> None:
        with self._lock:
            self._executing.pop(plan_id, None)
            self._latest.pop(plan_id, None)
        if not done.cancelled() and done.exception() is not None:
            _LOGGER.error("plan %s execution failed", plan_id, exc_info=done.exception())
        self.on_done()

    def _handled(self, plan_id: str, done: Future[None]) -> None:
        with self._lock:
            self._handling.pop(plan_id, None)
        if not done.cancelled() and done.exception() is not None:
            _LOGGER.error("plan %s plan commands failed", plan_id, exc_info=done.exception())
        self.on_done()


async def _cancel_all() -> None:
    """Cancel every other task on this loop (the executions) and wait until they have stopped."""
    tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
