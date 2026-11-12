# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transactional/recoverable coordination for harness stores and delivery intents."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.runtime import Publication, PublicationQuery, RuntimeCommit, RuntimeReceipt
from khai.core.contracts.scope import SessionKey


@runtime_checkable
class RuntimeStore(Protocol):
    """Application-injected coordinator, commonly sharing one SQLite transaction.

    Enforce configured ownership on every operation, as for SessionStore. Commit
    the session counter/transcript/references, invocation snapshots, immutable user
    requests/exchanges/outcomes and pending publications atomically or through an
    equivalently recoverable journal. No external model/tool effects occur here.
    All sibling port reads observe a fully committed batch or the prior state;
    a journal may not expose partial snapshots, references or delivery sequences.
    """

    async def commit(self, batch: RuntimeCommit) -> RuntimeReceipt:
        """Compare versions; validate loaded identities, routes and completion evidence.

        Same scoped commit_id and payload returns the ORIGINAL receipt before
        version checks; changed payload conflicts. Every failed check rolls back
        the entire batch. Assign snapshot versions +1 and UTC timestamps. Preserve
        existing identity, transcript prefix, invocation/model/gateway bindings,
        terminal outcomes and immutable records. Call pure core routing/transition
        guards against loaded records, including reply/follow-up/answer guards.
        Resolve completion/clarification references before accepting terminal
        snapshots. Validate user events against their loaded source and persisted
        UserRequest. Maintain one session counter across events and callbacks;
        never reuse sequences for different records. An outcome and its pending
        delivery intent are committed with terminal state, never save-then-yield.
        Missing evidence fails recovery. Concurrent/stale updates raise ConflictError.
        Invocation parent links form an acyclic graph, including new parents in
        this batch. RESULT/ERROR replies require the sender's matching COMPLETED
        snapshot and one immutable terminal outcome per assignment.
        Public dialogue uses ConversationMessage.message_id = 'event:' + event_id
        and content = HarnessEvent.payload['text']; provenance and request/task IDs
        match the loaded gateway/user turn. Commit that transcript entry with its
        publication; a later read does not authorize an independent append.
        """
        ...

    async def get_commit(self, session: SessionKey, commit_id: str) -> RuntimeReceipt | None:
        """Recover a committed receipt after uncertain acknowledgement, without new effects."""
        ...

    async def events(self, session: SessionKey, query: PublicationQuery) -> tuple[Publication, ...]:
        """Read ordered bounded durable publications; replays retain IDs and sequences.

        Return committed records even after acknowledgement for cursor-based replay.
        The application filters audiences without renumbering. It must never expose
        private/internal records merely because they share this delivery stream.
        """
        ...

    async def get_event(self, session: SessionKey, event_id: str) -> Publication | None:
        """Load a committed publication for verification/replay, not a deferred transcript write."""
        ...

    async def acknowledge(self, session: SessionKey, event_id: str) -> None:
        """Record delivery acknowledgement idempotently; unknown IDs fail, no effects rerun."""
        ...
