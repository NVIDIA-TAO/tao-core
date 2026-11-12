# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SessionService: transport-independent session operations behind the gateway."""

import uuid
from typing import Any

from khai.core.contracts.sessions import ConversationMessage, SessionQuery, SessionState, SessionSummary
from khai.core.errors import CapabilityError, ValidationError
from khai.harness.runtime.engine import API_VERSION
from khai.harness.sessions.lifecycle import SessionLifecycle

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
