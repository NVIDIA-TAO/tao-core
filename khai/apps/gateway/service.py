# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SessionService: transport-independent session operations behind the gateway."""

import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from khai.core.contracts.sessions import ConversationMessage, SessionQuery, SessionState, SessionSummary
from khai.harness.agents.decision_provenance import disclosure

from khai.core.errors import CapabilityError, ValidationError
from khai.harness.runtime.engine import API_VERSION
from khai.harness.sessions.lifecycle import SessionLifecycle

if TYPE_CHECKING:
    from khai.harness.planning.coordinator import PlanRuntime

MAX_PAGE_SIZE = 200
PLANS_UNAVAILABLE = "plans_unavailable"


def _summary_view(summary: SessionSummary) -> dict[str, Any]:
    return {
        "session_id": summary.key.session_id,
        "version": summary.version,
        "created_at": summary.created_at,
        "updated_at": summary.updated_at,
    }


def _message_view(message: ConversationMessage) -> dict[str, Any]:
    return {
        "message_id": message.message_id,
        "request_id": message.request_id,
        "task_id": message.task_id,
        "role": message.role.value,
        "content": message.content,
    }


def _session_view(state: SessionState) -> dict[str, Any]:
    return {
        "user_id": state.key.scope.user_id,
        "session_id": state.key.session_id,
        "version": state.version,
        "created_at": state.created_at,
        "updated_at": state.updated_at,
        "message_count": len(state.transcript),
    }


class SessionService:
    """Serve session CRUD and public history for one configured scope, and the session's plans
    through ``plan_actions`` (one khai-cv action call, owner the session id)."""

    def __init__(
        self,
        sessions: SessionLifecycle,
        plan_actions: Callable[[str, str, Mapping[str, Any]], Awaitable[Any]] | None = None,
        on_plans_changed: Callable[[], None] | None = None,
    ) -> None:
        self._sessions = sessions
        self._plan_actions = plan_actions
        self._on_plans_changed = on_plans_changed

    def current_user(self) -> dict[str, Any]:
        """Return the acting user. Placeholder: every request is the one configured user.

        Replace with identity derived from the request once authentication exists.
        """
        return {"api_version": API_VERSION, "user_id": self._sessions.binding.scope.user_id}

    async def create(self) -> dict[str, Any]:
        """Create an empty session under a server-generated identifier."""
        state = await self._sessions.create(str(uuid.uuid4()))
        return {"api_version": API_VERSION, **_session_view(state)}

    async def list(self, limit: int, cursor: str | None) -> dict[str, Any]:
        """Return one page of sessions, newest activity first."""
        if not 0 < limit <= MAX_PAGE_SIZE:
            raise ValidationError("invalid_page_size", f"limit must be between 1 and {MAX_PAGE_SIZE}")
        page = await self._sessions.list(
            SessionQuery(scope=self._sessions.binding.scope, limit=limit, cursor=cursor)
        )
        return {
            "api_version": API_VERSION,
            "sessions": [_summary_view(item) for item in page.items],
            "next_cursor": page.next_cursor,
        }

    async def get(self, session_id: str) -> dict[str, Any]:
        """Return session metadata."""
        state = await self._sessions.restore(session_id)
        return {"api_version": API_VERSION, **_session_view(state)}

    async def messages(self, session_id: str) -> dict[str, Any]:
        """Return the public conversation history in transcript order."""
        state = await self._sessions.restore(session_id)
        return {
            "api_version": API_VERSION,
            "session_id": session_id,
            "messages": [_message_view(message) for message in state.transcript],
        }

    async def delete(self, session_id: str) -> None:
        """Delete a session at its current version; the store may refuse to drop retained work."""
        state = await self._sessions.restore(session_id)
        await self._sessions.delete(state.key, state.version)

    async def plans(self, session_id: str) -> dict[str, Any]:
        """List the session's plans."""
        await self._sessions.restore(session_id)
        output = await self._plan_action(session_id, "status", {})
        return {"api_version": API_VERSION, "session_id": session_id, "plans": output["plans"]}

    async def plan(self, session_id: str, plan_id: str) -> dict[str, Any]:
        """One plan's status view: state, targets, stage values and what comes next."""
        await self._sessions.restore(session_id)
        output = await self._plan_action(session_id, "status", {"plan_id": plan_id})
        return {"api_version": API_VERSION, "session_id": session_id, "plan": output}

    async def report(self, session_id: str, plan_id: str) -> dict[str, Any]:
        """The plan's delivery report: its markdown and the record behind it."""
        await self._sessions.restore(session_id)
        output = await self._plan_action(session_id, "report", {"plan_id": plan_id})
        return {"api_version": API_VERSION, "session_id": session_id, **output}

    async def stop(
        self, session_id: str, plan_id: str, reason: str, request_id: str
    ) -> dict[str, Any]:
        """Post a stop plan command (the same path as a chat stop), then wake the scheduler.
        A repeated ``request_id`` returns the first response; a reused id with another reason
        is a conflict."""
        await self._sessions.restore(session_id)
        output = await self._plan_action(
            session_id,
            "plan-command",
            {
                "plan_id": plan_id,
                "kind": "stop",
                "text": reason,
                "idempotency_key": f"rest-{request_id}",
            },
        )
        if self._on_plans_changed is not None:
            self._on_plans_changed()
        return {"api_version": API_VERSION, "session_id": session_id, **output}

    async def _plan_action(self, session_id: str, action: str, values: Mapping[str, Any]) -> Any:
        if self._plan_actions is None:
            raise CapabilityError(
                PLANS_UNAVAILABLE,
                "This gateway has no khai-cv settings (KHAI_WORK_DIR); plans are unavailable",
            )
        return await self._plan_actions(session_id, action, values)


def plan_progress(runtime: "PlanRuntime | None", session_id: str, now: float | None = None) -> dict[str, Any]:
    """The live progress of the session's plans, as the plan threads last saw them (no backend call,
    so an open chat may poll it every few seconds): each executing plan with its status, run time,
    attempt, gear stage and steps (``_executing_view``), then each queued plan with its place in the
    queue of every session's plans (``_queue_place``), then each failed plan waiting for its automatic
    resume (``resume_at``). Empty without a plan runtime."""
    progress = runtime.progress(session_id) if runtime is not None else {}
    now = time.time() if now is None else now
    plans = [_executing_view(item["status"], item["read_at"], now) for item in progress.get("executing", ())]
    plans += [
        {"plan_id": item["plan_id"], "status": "queued", **_queue_place(item, now), **_execution_fields(item)}
        for item in progress.get("queued", ())
    ]
    plans += [
        {"plan_id": item["plan_id"], "status": "failed", "resume_at": item["resume_at"]}
        for item in progress.get("resuming", ())
    ]
    return {"api_version": API_VERSION, "session_id": session_id, "plans": plans}


def _queue_place(item: Mapping[str, Any], now: float) -> dict[str, Any]:
    """A queued plan's ``position`` (1: next to start) of ``queue_length`` and its
    ``estimated_wait_seconds`` (None: not known), less the time since the scheduler estimated it."""
    place = {key: item[key] for key in ("position", "queue_length") if key in item}
    if "estimated_wait_seconds" in item:
        wait, at = item["estimated_wait_seconds"], item.get("estimated_at")
        if wait is not None and at is not None:
            wait = max(0, round(wait - max(0.0, now - at)))
        place["estimated_wait_seconds"] = wait
    return place


def _executing_view(status: Mapping[str, Any], read_at: float, now: float) -> dict[str, Any]:
    """An executing plan's progress from the status the plan executor last read (``read_at``):
    ``elapsed_seconds`` since it started, the ``attempt`` of ``max_attempts`` (teachers) and the
    gear ``stage`` running; while its run is prepared, the ``phase``; once it runs, ``steps_done`` of
    ``steps_total``, the ``running`` steps, the ``next_step`` and the DEFT ``round``."""
    active = status.get("active") or {}
    progress = active.get("progress") or {}
    budget = status.get("budget") or {}
    started = _epoch(status.get("started_at"))
    return {
        "plan_id": status["plan_id"],
        "status": status["status"],
        "next": status.get("next"),
        "elapsed_seconds": None if started is None else max(0, round(now - started)),
        "attempt": active.get("attempt"),
        "max_attempts": budget.get("max_teachers"),
        "stage": active.get("stage"),
        "phase": progress.get("phase"),
        "steps_done": progress.get("steps_done"),
        "steps_total": progress.get("steps_total"),
        "running": list(progress.get("running") or ()),
        "next_step": progress.get("next"),
        "round": progress.get("round"),
        "seconds_left": budget.get("seconds_left"),
        "updated_at": datetime.fromtimestamp(read_at, timezone.utc).isoformat(timespec="seconds"),
        **_execution_fields(status),
        **(
            {
                "decision_provenance": status["decision_provenance"],
                "decision_disclosure": disclosure(status["decision_provenance"]),
            }
            if "decision_provenance" in status
            else {}
        ),
    }


def _execution_fields(item: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve the service's configured constraints and observed-enforcement disclosure verbatim."""
    return {key: item[key] for key in ("execution_constraints", "execution_disclosure") if key in item}


def _epoch(text: Any) -> float | None:
    if not isinstance(text, str):
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
