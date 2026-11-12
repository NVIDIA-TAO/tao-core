# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Atomic batch identity, scope, sequence and initial schema-one wire checks."""

from dataclasses import replace

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.events import HarnessEvent, HarnessEventKind
from khai.core.contracts.runtime import Publication, PublicationQuery, RuntimeCommit, RuntimeReceipt
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.sessions import SessionState
from khai.core.errors import ValidationError


def session():
    return SessionState(
        key=SessionKey(session_id="s", scope=AccessScope(user_id="u", workspace_id="w")),
        gateway_agent=AgentRef(name="intake", version="1"),
    )


def publication(sequence=1, event_id="e"):
    return Publication(
        event=HarnessEvent(
            event_id=event_id,
            request_id="r",
            task_id="t",
            session=session().key,
            agent="intake",
            sequence=sequence,
            time="2026-10-16T00:00:00Z",
            kind=HarnessEventKind.TURN_STARTED,
        )
    )


def test_batch_roundtrip_and_receipt():
    state = replace(session(), next_event_sequence=2)
    batch = RuntimeCommit(commit_id="c", session=state, publications=(publication(),))
    assert RuntimeCommit.from_dict(batch.to_dict()) == batch
    assert batch.to_dict()["schema_version"] == 1
    receipt = RuntimeReceipt(
        commit_id="c", session=replace(state, version=1), publications=batch.publications
    )
    assert RuntimeReceipt.from_dict(receipt.to_dict()) == receipt


@pytest.mark.parametrize("both", [False, True])
def test_publication_exactly_one(both):
    from khai.core.contracts.callbacks import CallbackKind, ExecutionRef, StatusCallback

    values = {}
    if both:
        values = {
            "event": publication().event,
            "callback": StatusCallback(
                event_id="callback",
                request_id="r",
                task_id="t",
                session=session().key,
                execution=ExecutionRef(plan_id="p"),
                source_component="supervisor",
                sequence=2,
                time="2026-10-16T00:00:00Z",
                kind=CallbackKind.STATUS,
                status="running",
            ),
        }
    with pytest.raises(ValidationError) as error:
        Publication(**values)
    assert error.value.code == "invalid_publication"


@pytest.mark.parametrize("after,limit", [(-1, 1), (0, 0), (0, 1001), (True, 2)])
def test_query_limits(after, limit):
    with pytest.raises(ValidationError):
        PublicationQuery(after_sequence=after, limit=limit)


def test_reject_cross_scope_duplicate_and_unbounded_sequences():
    foreign = replace(publication().event, session=replace(session().key, session_id="other"))
    with pytest.raises(ValidationError) as error:
        RuntimeCommit(
            commit_id="c",
            session=replace(session(), next_event_sequence=2),
            publications=(Publication(event=foreign),),
        )
    assert error.value.code == "invalid_commit_scope"
    with pytest.raises(ValidationError):
        RuntimeCommit(
            commit_id="c",
            session=replace(session(), next_event_sequence=3),
            publications=(publication(), publication(2)),
        )
    with pytest.raises(ValidationError):
        RuntimeCommit(
            commit_id="c",
            session=replace(session(), next_event_sequence=10**15),
            publications=(publication(),),
        )
    with pytest.raises(ValidationError):
        RuntimeCommit(
            commit_id="c",
            session=replace(session(), next_event_sequence=4),
            publications=(publication(), publication(3, "f")),
        )


def test_receipt_must_be_persisted():
    with pytest.raises(ValidationError):
        RuntimeReceipt(commit_id="c", session=session())


def test_contiguous_different_records_with_duplicate_event_id_are_rejected():
    with pytest.raises(ValidationError) as error:
        RuntimeCommit(
            commit_id="duplicate-identity",
            session=replace(session(), next_event_sequence=3),
            publications=(publication(1, "same"), publication(2, "same")),
        )
    assert error.value.code == "duplicate_commit_record"


def test_unique_event_ids_with_gap_are_rejected_independently():
    with pytest.raises(ValidationError) as error:
        RuntimeCommit(
            commit_id="sequence-gap",
            session=replace(session(), next_event_sequence=4),
            publications=(publication(1, "first"), publication(3, "second")),
        )
    assert error.value.code == "invalid_publication_sequence"


def test_callback_and_agent_event_share_one_sequence_and_identity_namespace():
    from khai.core.contracts.callbacks import CallbackKind, ExecutionRef, StatusCallback

    callback = StatusCallback(
        event_id="callback",
        request_id="r",
        task_id="t",
        session=session().key,
        execution=ExecutionRef(plan_id="p"),
        source_component="supervisor",
        sequence=2,
        time="2026-10-16T00:00:00Z",
        kind=CallbackKind.STATUS,
        status="running",
    )
    batch = RuntimeCommit(
        commit_id="mixed",
        session=replace(session(), next_event_sequence=3),
        publications=(publication(), Publication(callback=callback)),
    )
    assert RuntimeCommit.from_dict(batch.to_dict()) == batch
    with pytest.raises(ValidationError) as error:
        replace(batch, publications=(publication(), Publication(callback=replace(callback, event_id="e"))))
    assert error.value.code == "duplicate_commit_record"
    with pytest.raises(ValidationError) as error:
        replace(batch, publications=(publication(), Publication(callback=replace(callback, sequence=3))))
    assert error.value.code == "invalid_publication_sequence"


def test_runtime_scope_and_duplicate_guards_cover_each_immutable_group(session_state, invocation_state):
    from khai.core.contracts.exchanges import AgentExchange
    from khai.core.contracts.requests import UserRequest
    from khai.core.contracts.scope import ExchangeKey

    state = invocation_state
    current = replace(session_state, invocations=(state.key,))
    request = UserRequest(request_id="r", task_id=state.task_id, session=current.key, text="Prompt")
    task = AgentExchange(
        key=ExchangeKey(session=current.key, exchange_id="assignment"),
        request_id="r",
        task_id=state.task_id,
        sender=state.key,
        recipient=replace(state.key, invocation_id="child"),
        time="2026-10-16T00:00:00Z",
        task=state.task,
    )
    groups = {"invocations": (state,), "requests": (request,), "exchanges": (task,)}
    for name, values in groups.items():
        with pytest.raises(ValidationError) as error:
            RuntimeCommit(commit_id="duplicate", session=current, **{name: (*values, *values)})
        assert error.value.code == "duplicate_commit_record"
    foreign = replace(current.key, session_id="foreign")
    variants = {
        "invocations": replace(state, key=replace(state.key, session=foreign)),
        "requests": replace(request, session=foreign),
        "exchanges": replace(
            task,
            key=replace(task.key, session=foreign),
            sender=replace(task.sender, session=foreign),
            recipient=replace(task.recipient, session=foreign),
        ),
    }
    for name, value in variants.items():
        with pytest.raises(ValidationError) as error:
            RuntimeCommit(commit_id="foreign", session=current, **{name: (value,)})
        assert error.value.code == "invalid_commit_scope"


def test_missing_reference_and_unpersisted_receipt_are_isolated(session_state, invocation_state):
    with pytest.raises(ValidationError) as error:
        RuntimeCommit(commit_id="missing", session=session_state, invocations=(invocation_state,))
    assert error.value.code == "missing_invocation_reference"
    with pytest.raises(ValidationError) as error:
        RuntimeReceipt(
            commit_id="unpersisted",
            session=replace(session_state, version=1, invocations=(invocation_state.key,)),
            invocations=(invocation_state,),
        )
    assert error.value.code == "uncommitted_receipt"


def test_runtime_protocol_methods_are_async():
    import inspect

    from khai.core.interfaces.runtime import RuntimeStore

    for name in ("commit", "get_commit", "events", "get_event", "acknowledge"):
        assert inspect.iscoroutinefunction(getattr(RuntimeStore, name))
