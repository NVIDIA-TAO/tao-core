# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped persistence ports for private invocation snapshots and immutable exchanges."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.exchanges import AgentExchange
from khai.core.contracts.invocations import InvocationState
from khai.core.contracts.scope import ExchangeKey, InvocationKey


@runtime_checkable
class InvocationStore(Protocol):
    """Keep private per-agent model/tool histories separate from the chat transcript.

    Enforce the configured scope policy described by SessionStore; local labels
    are not proof of an authenticated user. This port implements no user login.
    """

    async def load(self, key: InvocationKey) -> InvocationState | None:
        """Return an invocation snapshot within the configured caller scope or None."""
        ...

    async def save(self, state: InvocationState, expected_version: int) -> InvocationState:
        """Atomically commit version + 1 or raise ConflictError without writing.

        Input version equals expected_version; zero creates only an absent record.
        Preserve identity, definition version, initiating request, task_id/model/task and
        parent and previous link; rebinding requires a new invocation.
        Set UTC timestamps as for SessionStore. Verify parent and exchange
        references and reject parent cycles before recovery; unknown effects
        require reconciliation. Individual saves cannot introduce a new terminal
        outcome or linked clarification: use the RuntimeStore boundary so the
        snapshot, immutable outcome and pending publication remain one commit.
        Call require_transition_from on the loaded snapshot before assigning the
        committed version. Terminal clarification is immutable; a follow-up uses
        a new key and require_reinvocation_of against the loaded
        predecessor. Validate caused_by against that predecessor's clarification.
        Follow-up input may stay unchanged when a valid structured confirmation
        supplies the answer; verify require_answer_request using the loaded user turn.
        Before COMPLETED, resolve the CompletionRef and call require_completion_outcome;
        public outcomes also require SessionState.require_user_event with loaded turn context.
        Persist the immutable outcome and pending outbox intent with completion via
        the provider's transaction/recovery coordinator. A snapshot save alone is
        not proof of publication or acknowledgement. Missing outcomes fail recovery;
        retry delivery from the outbox, not the finished model/tool invocation.
        No cross-store transaction or scheduler implementation is implied.
        """
        ...


@runtime_checkable
class ExchangeStore(Protocol):
    """Store immutable, scoped deliveries; publication and scheduling are separate effects."""

    async def get(self, key: ExchangeKey) -> AgentExchange | None:
        """Load an authorized exchange without disclosing another session's content."""
        ...

    async def put(self, exchange: AgentExchange) -> ExchangeKey:
        """Commit before delivery; identical retry is idempotent, changed payload conflicts.

        Authorize participant scopes and verify reply_to/caused_by using the loaded
        original. Follow-up tasks use require_follow_up_to with the loaded new
        recipient, whose previous key must match the clarification's sender.
        Also call require_answer_request with the authorized user submission.
        A stored exchange is not evidence that a recipient processed it. Consumers
        must persist their processed cursor/state before acknowledging delivery.
        RESULT/ERROR replies require the loaded sender's matching completion;
        only one terminal outcome may reply to an assignment. New terminal or
        clarification outcomes use RuntimeStore with the matching source snapshot.
        """
        ...
