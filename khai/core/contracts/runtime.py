# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic harness state/publication batches; implementations own transactions/outboxes."""

from dataclasses import dataclass

from khai.core.contracts._wire import WireRecord
from khai.core.contracts.callbacks import StatusCallback
from khai.core.contracts.events import HarnessEvent
from khai.core.contracts.exchanges import AgentExchange
from khai.core.contracts.invocations import InvocationState
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.sessions import SessionState
from khai.core.errors import ValidationError
from khai.core.validation import require_non_empty


@dataclass(frozen=True, kw_only=True)
class Publication(WireRecord):
    """Exactly one record in the shared session delivery sequence."""

    event: HarnessEvent | None = None
    callback: StatusCallback | None = None

    def _validate(self) -> None:
        if (self.event is None) == (self.callback is None):
            raise ValidationError("invalid_publication", "Publication needs exactly one event or callback")

    @property
    def record(self) -> HarnessEvent | StatusCallback:
        return self.event if self.event is not None else self.callback


@dataclass(frozen=True, kw_only=True)
class PublicationQuery(WireRecord):
    after_sequence: int = 0
    limit: int = 100

    def _validate(self) -> None:
        if self.after_sequence < 0 or not 1 <= self.limit <= 1000:
            raise ValidationError("invalid_publication_query", "Expected a bounded forward publication page")


@dataclass(frozen=True, kw_only=True)
class RuntimeCommit(WireRecord):
    """Desired snapshots with expected versions and immutable effects to commit together.

    session.version and each invocation.version are the expected stored versions.
    session.next_event_sequence is the desired counter AFTER these publications.
    commit_id is scoped to session; exact retries return the original receipt.
    A commit is persistence, not delivery acknowledgement or tool authorization.
    """

    commit_id: str
    session: SessionState
    invocations: tuple[InvocationState, ...] = ()
    exchanges: tuple[AgentExchange, ...] = ()
    requests: tuple[UserRequest, ...] = ()
    publications: tuple[Publication, ...] = ()

    def _validate(self) -> None:
        require_non_empty("commit_id", self.commit_id)
        session = self.session.key
        if any(state.key.session != session for state in self.invocations):
            raise ValidationError("invalid_commit_scope", "Invocation belongs to another session")
        if any(exchange.key.session != session for exchange in self.exchanges):
            raise ValidationError("invalid_commit_scope", "Exchange belongs to another session")
        if any(request.session != session for request in self.requests):
            raise ValidationError("invalid_commit_scope", "User request belongs to another session")
        if any(item.record.session != session for item in self.publications):
            raise ValidationError("invalid_commit_scope", "Publication belongs to another session")
        groups = (
            [state.key for state in self.invocations],
            [exchange.key for exchange in self.exchanges],
            [request.request_id for request in self.requests],
            [item.record.event_id for item in self.publications],
        )
        if any(len(keys) != len(set(keys)) for keys in groups):
            raise ValidationError("duplicate_commit_record", "Commit cannot repeat record identities")
        if any(state.key not in self.session.invocations for state in self.invocations):
            raise ValidationError(
                "missing_invocation_reference", "Committed invocation needs a session reference"
            )
        sequences = [item.record.sequence for item in self.publications]
        if sequences:
            count = self.session.next_event_sequence - sequences[0]
            if count != len(sequences) or any(
                sequence != sequences[0] + offset for offset, sequence in enumerate(sequences)
            ):
                raise ValidationError(
                    "invalid_publication_sequence", "Commit publications must be contiguous"
                )


@dataclass(frozen=True, kw_only=True)
class RuntimeReceipt(WireRecord):
    """Committed snapshots and replayable publications; no claim of delivery."""

    commit_id: str
    session: SessionState
    invocations: tuple[InvocationState, ...] = ()
    exchanges: tuple[AgentExchange, ...] = ()
    publications: tuple[Publication, ...] = ()

    def _validate(self) -> None:
        require_non_empty("commit_id", self.commit_id)
        if self.session.version <= 0 or any(state.version <= 0 for state in self.invocations):
            raise ValidationError("uncommitted_receipt", "Receipt snapshots must be persisted")
        RuntimeCommit(
            commit_id=self.commit_id,
            session=self.session,
            invocations=self.invocations,
            exchanges=self.exchanges,
            publications=self.publications,
        )
