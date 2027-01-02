# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SessionService: transport-independent session operations behind the gateway."""

import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from khai.core.contracts.sessions import ConversationMessage, SessionQuery, SessionState, SessionSummary
from khai.core.errors import CapabilityError, ValidationError
from khai.harness.masking import mask_secrets
from khai.harness.runtime.engine import API_VERSION
from khai.harness.sessions.lifecycle import SessionLifecycle
from khai.harness.sessions.script_history import script_history

if TYPE_CHECKING:
    from khai.harness.planning.coordinator import PlanRuntime

MAX_PAGE_SIZE = 200
PLANS_NOT_IMPLEMENTED = "plans_not_implemented"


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
        "content": mask_secrets(message.content),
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
    """Serve session CRUD and public history for one configured scope; plans are not implemented."""

    def __init__(self, sessions: SessionLifecycle) -> None:
        self._sessions = sessions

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

    async def provenance(self, session_id: str, limit: int = 50, before: str | None = None) -> dict[str, Any]:
        """Read a page of script metadata from the session's existing invocation checkpoints."""
        if type(limit) is not int or not 0 < limit <= MAX_PAGE_SIZE:
            raise ValidationError("invalid_page_size", f"limit must be between 1 and {MAX_PAGE_SIZE}")
        records, cursor = await script_history(self._sessions, session_id, limit, before)
        return {
            "api_version": API_VERSION,
            "session_id": session_id,
            "records": records,
            "next_before": cursor,
        }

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
        """Fail explicitly: plans are not implemented, so no list can be reported honestly."""
        await self._sessions.restore(session_id)
        raise _plans_not_implemented()

    async def plan(self, session_id: str, plan_id: str) -> dict[str, Any]:
        """Fail explicitly: plans are not implemented."""
        await self._sessions.restore(session_id)
        raise _plans_not_implemented()


def _plans_not_implemented() -> CapabilityError:
    return CapabilityError(PLANS_NOT_IMPLEMENTED, "Plans are not implemented yet")


def plan_progress(runtime: "PlanRuntime | None", session_id: str, now: float | None = None) -> dict[str, Any]:
    """The live progress of the session's plans, as the plan threads last saw them (no backend call,
    so an open chat may poll it every few seconds): each executing plan with its status, run time,
    attempt, gear and steps (``_executing_view``), then each queued plan with its place in the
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


def _executing_view(status: Mapping[str, Any], read_at: float, now: float) -> dict[str, Any]:
    """An executing plan's progress from the status the plan executor last read (``read_at``):
    ``elapsed_seconds`` since it started, the ``attempt`` of ``max_attempts`` (teachers) and the
    gear ``stage`` running; while its run is prepared, the ``phase`` (without a stage, why the plan runs);
    once it runs, ``steps_done`` of ``steps_total``, every step with its status and attempt (``steps``), the
    ``running`` steps, the ``next_step`` and the DEFT ``round``."""
    active = status.get("active") or {}
    progress = active.get("progress") or {}
    budget = status.get("budget") or {}
    started = _epoch(status.get("started_at"))
    why = status.get("reason") if status["status"] == "running" and not active else None
    return {
        "plan_id": status["plan_id"],
        "status": status["status"],
        "next": status.get("next"),
        "elapsed_seconds": None if started is None else max(0, round(now - started)),
        "attempt": active.get("attempt"),
        "max_attempts": budget.get("max_teachers"),
        "stage": active.get("stage"),
        "phase": progress.get("phase") or why,
        "steps_done": progress.get("steps_done"),
        "steps_total": progress.get("steps_total"),
        "steps": [dict(step) for step in progress.get("steps") or ()],
        "running": list(progress.get("running") or ()),
        "next_step": progress.get("next"),
        "round": progress.get("round"),
        "seconds_left": budget.get("seconds_left"),
        "updated_at": datetime.fromtimestamp(read_at, timezone.utc).isoformat(timespec="seconds"),
        **_execution_fields(status),
    }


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
