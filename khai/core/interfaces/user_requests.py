# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persist user prompts, clarification answers and follow-ups, not LLM API requests."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import SessionKey


@runtime_checkable
class UserRequestStore(Protocol):
    """Store immutable UserRequest submissions received by Intake through the app.

    Preserve request_id, task_id, text, attachments and reply_to for clarification,
    retry detection and recovery. LLMRequest is assembled model input sent through
    LLMPort; one user submission can cause many model calls, which are not stored
    through this port. Apply the same configured scope policy as SessionStore;
    trusted local scope labels do not implement end-user authentication.
    """

    async def get(self, session: SessionKey, request_id: str) -> UserRequest | None:
        """Load an immutable user submission within the configured caller scope."""
        ...

    async def put(self, request: UserRequest) -> str:
        """Persist before dispatch and return request_id.

        (session, request_id) is unique. Identical retries are idempotent; changed
        content, task_id or reply_to conflicts rather than replacing a turn.
        Verify permitted task creation or its existing session/task binding under
        the configured application policy. For a
        clarification answer, resolve reply_to, verify the target/gateway/task and
        enforce consumption/idempotency in the routing transaction. Never infer
        the target from whichever task happens to be most recent.
        """
        ...
