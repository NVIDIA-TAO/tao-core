# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat/conversation session persistence, separate from DEFT execution state."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.scope import SessionKey
from khai.core.contracts.sessions import SessionPage, SessionQuery, SessionState


@runtime_checkable
class SessionStore(Protocol):
    """Store the public user–Intake conversation and its references/metadata.

    This is not a DEFT Plan session: RunStore owns execution state and
    InvocationStore owns private per-agent model/tool history. A conversation
    references that work without embedding its state or private histories.

    AccessScope labels partition records by user/workspace. Trusted single-user
    composition may supply stable local labels without a login or permissions
    service; providers still enforce the configured scope and key consistency.
    An authenticated multi-user application must bind scopes to verified caller
    permissions and enforce access on every operation. These protocols implement
    neither user authentication nor an authorization service. Caller-supplied
    labels alone never prove permission; changing scope cannot change ownership.
    """

    async def load(self, key: SessionKey) -> SessionState | None:
        """Return a conversation snapshot within the configured caller scope or None."""
        ...

    async def save(self, state: SessionState, expected_version: int) -> SessionState:
        """Commit atomically and return version expected_version + 1.

        state.version must equal expected_version. Zero creates a new record only
        if absent; otherwise the stored version must match. Raise ConflictError
        without writing on mismatch. Never decrease next_event_sequence on save;
        this contract does not promise atomicity with a separate event store.
        This individual save does not advance the delivery counter. New public
        dialogue and its publication belong to the RuntimeStore transaction;
        already committed transcript entries must remain immutable.
        HarnessEvent and StatusCallback share that session counter. The concrete
        append/outbox coordinator commits the counter and new record together;
        identical event_id retries preserve the payload/sequence, changed retries
        conflict. Replay does not allocate another sequence. Worker/Run counters
        are independent; filtered clients may observe sequence gaps.
        Providers set UTC creation/update times on new commits, preserve creation
        time and never move update time backwards. Restore the exact checkpoint
        agent versions from InvocationStore; missing definitions and uncertain
        effects require explicit reconciliation rather than automatic replay.
        Only the configured gateway authors transcript entries. Verify their
        source against loaded invocation records, not caller-claimed identities.
        Preserve the owner and gateway definition binding; changing the gateway
        requires an explicit reviewed binding change or a new session.
        UserRequestStore persists each authorized UserRequest once per request_id;
        a changed retry conflicts. Clarification answers retain task_id, get a new
        request_id and name their question; never infer the answer's target from
        the latest task.
        Public event delivery uses SessionState.require_user_event with loaded
        UserTurnContext; its request_id can differ from the invocation's initiating
        turn, but task correlation and source authorization must match. Internal
        events and private histories must not be forwarded automatically.
        """
        ...

    async def list(self, query: SessionQuery) -> SessionPage:
        """Return a bounded scoped page; cursors are opaque and scope-bound.

        Order by update time descending, then session ID ascending for ties.
        Records without timestamps sort last by session ID. Cursors bind
        scope and ordering; snapshot consistency is provider-specific.
        """
        ...

    async def rebind_gateway(self, key: SessionKey, expected_version: int) -> SessionState:
        """Explicitly bind a quiescent conversation to the provider's configured gateway.

        Reject stale versions or any unfinished invocation. Preserve transcript,
        references, ownership, delivery counter and creation time. Record past
        gateway identities in historical_gateway_agents solely for validating
        immutable historical outcomes; they gain no authority to publish new
        dialogue. Ordinary saves cannot change either binding/history. The same
        destination is an idempotent no-op at the matching expected version.
        This changes no private invocation definition/model or finished outcome.
        """
        ...

    async def delete(self, key: SessionKey, expected_version: int) -> None:
        """Delete history subject to authorization, version and retention checks.

        Referenced Runs/artifacts are not cascade-deleted. Providers must reject
        unsupported deletion/retention combinations rather than silently bypassing
        retention or exposing another scope's history.
        """
        ...
