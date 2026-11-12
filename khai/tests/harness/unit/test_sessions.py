# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observable lifecycle behavior with isolated in-memory provider fakes."""

import asyncio
import unittest
from collections.abc import Callable
from dataclasses import replace

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.events import EventAudience, HarnessEvent, HarnessEventKind
from khai.core.contracts.exchanges import AgentExchange, AgentTask, ClarificationRequest
from khai.core.contracts.invocations import (
    AgentCheckpoint,
    AgentPhase,
    CompletionRef,
    InvocationState,
    UserTurnContext,
)
from khai.core.contracts.llm import AgentModelConfig, Message, ModelRef, Role
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.runtime import Publication
from khai.core.contracts.scope import AccessScope, ExchangeKey, InvocationKey, SessionKey
from khai.core.contracts.sessions import SessionPage, SessionQuery, SessionState, SessionSummary
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.harness.sessions import (
    SessionBinding,
    SessionLifecycle,
    SessionReferences,
    SessionStores,
    require_gateway_message,
)


class FakeSessions:
    def __init__(self) -> None:
        self.rows: dict[SessionKey, SessionState] = {}
        self.save_error: BaseException | None = None
        self.load_override: SessionState | None = None
        self.saved_transform: Callable[[SessionState], SessionState] = lambda state: state
        self.page_override: SessionPage | None = None
        self.save_calls = 0
        self.rebind_calls = 0
        self.rebind_target: AgentRef | None = None

    async def load(self, key: SessionKey) -> SessionState | None:
        return self.load_override or self.rows.get(key)

    async def save(self, state: SessionState, expected_version: int) -> SessionState:
        self.save_calls += 1
        if self.save_error is not None:
            raise self.save_error
        current = self.rows.get(state.key)
        version = current.version if current else 0
        if state.version != expected_version or version != expected_version:
            raise ConflictError("conflict", "Concurrent update")
        saved = self.saved_transform(replace(state, version=state.version + 1))
        self.rows[state.key] = saved
        return saved

    async def list(self, query: SessionQuery) -> SessionPage:
        if self.page_override is not None:
            return self.page_override
        selected = [state for state in self.rows.values() if state.key.scope == query.scope]
        return SessionPage(
            items=tuple(
                SessionSummary(key=item.key, version=item.version) for item in selected[: query.limit]
            )
        )

    async def delete(self, key: SessionKey, expected_version: int) -> None:
        if self.rows[key].version != expected_version:
            raise ConflictError("conflict", "Concurrent update")
        del self.rows[key]

    async def rebind_gateway(self, key: SessionKey, expected_version: int) -> SessionState:
        self.rebind_calls += 1
        state = self.rows[key]
        if state.version != expected_version:
            raise ConflictError("conflict", "Concurrent rebind")
        assert self.rebind_target is not None
        history = tuple(
            agent
            for agent in (*state.historical_gateway_agents, state.gateway_agent)
            if agent != self.rebind_target
        )
        updated = replace(
            state,
            gateway_agent=self.rebind_target,
            historical_gateway_agents=history,
            version=state.version + 1,
        )
        saved = self.saved_transform(updated)
        self.rows[key] = saved
        return saved


class FakeRequests:
    def __init__(self) -> None:
        self.rows: dict[tuple[SessionKey, str], UserRequest] = {}
        self.return_id: str | None = None
        self.put_calls = 0

    async def get(self, session: SessionKey, request_id: str) -> UserRequest | None:
        return self.rows.get((session, request_id))

    async def put(self, request: UserRequest) -> str:
        self.put_calls += 1
        key = (request.session, request.request_id)
        previous = self.rows.get(key)
        if previous is not None and previous != request:
            raise ConflictError("conflict", "Changed request")
        self.rows[key] = request
        return self.return_id or request.request_id


class FakeInvocations:
    def __init__(self) -> None:
        self.rows: dict[InvocationKey, InvocationState] = {}
        self.override: InvocationState | None = None

    async def load(self, key: InvocationKey) -> InvocationState | None:
        return self.override or self.rows.get(key)

    async def save(self, state: InvocationState, expected_version: int) -> InvocationState:
        raise AssertionError("Session lifecycle must not persist private histories")


class FakeExchanges:
    def __init__(self) -> None:
        self.rows: dict[ExchangeKey, AgentExchange] = {}

    async def get(self, key: ExchangeKey) -> AgentExchange | None:
        return self.rows.get(key)

    async def put(self, exchange: AgentExchange) -> ExchangeKey:
        raise AssertionError("Session lifecycle must not publish internal exchanges")


class FakePublications:
    def __init__(self) -> None:
        self.rows: dict[str, Publication] = {}

    async def get_event(self, session, event_id):
        publication = self.rows.get(event_id)
        return publication if publication is None or publication.record.session == session else None

    async def commit(self, batch):
        raise AssertionError("Verification must not commit runtime effects")

    async def get_commit(self, session, commit_id):
        raise AssertionError("Verification needs an exact publication")

    async def events(self, session, query):
        raise AssertionError("Verification must not scan unrelated publications")

    async def acknowledge(self, session, event_id):
        raise AssertionError("Verification does not acknowledge delivery")


class SessionLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.scope = AccessScope(user_id="user", workspace_id="workspace")
        self.gateway = AgentRef(name="intake", version="1")
        self.sessions, self.requests = FakeSessions(), FakeRequests()
        self.invocations, self.exchanges = FakeInvocations(), FakeExchanges()
        self.publications = FakePublications()
        self.lifecycle = SessionLifecycle(
            SessionStores(
                sessions=self.sessions,
                requests=self.requests,
                invocations=self.invocations,
                exchanges=self.exchanges,
                coordinator=self.publications,
            ),
            SessionBinding(scope=self.scope, gateway=self.gateway),
        )
        self.session = await self.lifecycle.create("conversation")
        self.key = self.session.key

    def request(self, request_id: str = "r1") -> UserRequest:
        return UserRequest(request_id=request_id, task_id="task", session=self.key, text="Improve model")

    def invocation(self, name: str = "intake") -> InvocationState:
        key = InvocationKey(session=self.key, invocation_id=name)
        agent = self.gateway if name == "intake" else AgentRef(name=name, version="1")
        return InvocationState(
            key=key,
            request_id="r1",
            task_id="task",
            task=AgentTask(name="work"),
            model=AgentModelConfig(model=ModelRef(provider="fake", name="model"), max_output_tokens=32),
            checkpoint=AgentCheckpoint(active_agent=agent, phase=AgentPhase.READY),
            version=1,
            messages=(Message(role=Role.USER, content="Private domain input"),),
        )

    def event(self, source: InvocationState) -> HarnessEvent:
        return HarnessEvent(
            event_id="e1",
            request_id="r1",
            task_id="task",
            session=self.key,
            invocation=source.key,
            agent=source.agent.name,
            sequence=1,
            time="2026-10-16T01:00:00Z",
            kind=HarnessEventKind.OUTPUT,
            audience=EventAudience.USER,
            payload={"text": "Done", "private_debug": "must not be copied"},
        )

    async def attach(self, source: InvocationState) -> SessionState:
        self.invocations.rows[source.key] = source
        return await self.lifecycle.attach_invocation(source.key)

    async def test_create_and_restore_do_not_rewrite_or_copy_private_history(self) -> None:
        restored = await self.lifecycle.create("conversation")
        self.assertEqual(restored, self.session)
        self.assertEqual(self.sessions.save_calls, 1)
        source = self.invocation()
        attached = await self.attach(source)
        self.assertEqual(attached.invocations, (source.key,))
        self.assertEqual(attached.transcript, ())
        again = await self.lifecycle.attach_invocation(source.key)
        self.assertEqual(again, attached)

    async def test_restore_by_id_selects_only_the_configured_scope(self) -> None:
        other_scope = replace(self.scope, user_id="other-user")
        other_key = replace(self.key, scope=other_scope)
        other_state = replace(self.session, key=other_key, plan_ids=("other-plan",))
        self.sessions.rows[other_key] = other_state
        other = SessionLifecycle(
            self.lifecycle.stores, replace(self.lifecycle.binding, scope=other_scope)
        )
        self.assertEqual(await self.lifecycle.restore(self.key.session_id), self.session)
        self.assertEqual(await other.restore(self.key.session_id), other_state)
        self.assertEqual(self.sessions.save_calls, 1)

    async def test_restore_requires_a_nonempty_string_id(self) -> None:
        for value in ("", " ", None, 1, self.key):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                await self.lifecycle.restore(value)

    async def test_missing_session_and_invocation_fail(self) -> None:
        with self.assertRaises(NotFoundError):
            await self.lifecycle.restore("missing")
        with self.assertRaises(NotFoundError):
            await self.lifecycle.attach_invocation(self.invocation().key)

    async def test_scope_isolation_for_accept_list_delete(self) -> None:
        other_scope = AccessScope(user_id="another", workspace_id="workspace")
        other_key = replace(self.key, scope=other_scope)
        operations = (
            self.lifecycle.accept(replace(self.request(), session=other_key)),
            self.lifecycle.list(SessionQuery(scope=other_scope)),
            self.lifecycle.delete(other_key, 1),
        )
        for operation in operations:
            with self.assertRaises(CapabilityError):
                await operation
        self.assertEqual(self.sessions.save_calls, 1)

    async def test_gateway_binding_change_and_wrong_loaded_key_are_rejected(self) -> None:
        self.sessions.rows[self.key] = replace(
            self.session, gateway_agent=replace(self.gateway, version="2")
        )
        with self.assertRaises(CapabilityError):
            await self.lifecycle.restore(self.key.session_id)
        self.sessions.load_override = replace(self.session, key=replace(self.key, session_id="other"))
        with self.assertRaises(ProviderError):
            await self.lifecycle.restore(self.key.session_id)

    async def test_accept_is_idempotent_and_changed_retries_conflict(self) -> None:
        request = self.request()
        accepted = await self.lifecycle.accept(request)
        self.assertEqual(accepted.transcript[0].content, request.text)
        self.assertEqual(accepted.transcript[0].role, Role.USER)
        self.assertEqual(await self.lifecycle.accept(request), accepted)
        for changed in (replace(request, text="changed"), replace(request, task_id="other")):
            with self.assertRaises(ConflictError):
                await self.lifecycle.accept(changed)
        self.assertEqual(len(self.requests.rows), 1)
        self.assertEqual(self.requests.put_calls, 1)
        self.assertEqual(self.requests.put_calls, 1)

    async def test_interrupted_save_repairs_without_repeating_request_put(self) -> None:
        self.sessions.save_error = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.lifecycle.accept(self.request())
        self.assertEqual(len(self.requests.rows), 1)
        self.assertEqual(self.sessions.rows[self.key].transcript, ())
        self.sessions.save_error = None
        repaired = await self.lifecycle.accept(self.request())
        self.assertEqual(len(repaired.transcript), 1)
        self.assertEqual(self.requests.put_calls, 1)

    async def test_prepare_accept_performs_no_writes_and_preserves_snapshot_version(self) -> None:
        before = self.sessions.save_calls
        prepared = await self.lifecycle.prepare_accept(self.request())
        self.assertEqual(prepared.version, self.session.version)
        self.assertEqual(prepared.transcript[0].content, self.request().text)
        self.assertEqual(self.sessions.rows[self.key], self.session)
        self.assertEqual(self.sessions.save_calls, before)
        self.assertEqual(self.requests.put_calls, 0)
        self.assertEqual(self.requests.rows, {})

    async def test_prepare_accept_rejects_changed_retry_without_writes(self) -> None:
        await self.lifecycle.accept(self.request())
        before = self.sessions.save_calls
        with self.assertRaises(ConflictError):
            await self.lifecycle.prepare_accept(replace(self.request(), text="Changed"))
        self.assertEqual(self.sessions.save_calls, before)
        self.assertEqual(self.requests.put_calls, 1)

    async def test_reference_collections_reject_strings_lists_and_invalid_elements(self) -> None:
        for values in ("plan-42", ["plan"], {"plan"}, None, ("",), (" ",), (1,)):
            for field in ("plan_ids", "project_ids"):
                with self.assertRaises(ValidationError):
                    SessionReferences(**{field: values})
        before = self.sessions.save_calls
        with self.assertRaises(ValidationError):
            await self.lifecycle.add_references(self.key, {"plan_ids": ("plan",)})
        self.assertEqual(self.sessions.save_calls, before)

    async def test_store_conflict_propagates_without_automatic_retry(self) -> None:
        self.sessions.save_error = ConflictError("conflict", "Concurrent update")
        before = self.sessions.save_calls
        with self.assertRaises(ConflictError):
            await self.lifecycle.accept(self.request())
        self.assertEqual(self.sessions.save_calls, before + 1)

    async def test_non_gateway_user_target_rejected_before_persisting(self) -> None:
        with self.assertRaises(CapabilityError):
            await self.lifecycle.accept(replace(self.request(), target="cv"))
        self.assertFalse(self.requests.rows)

    async def test_provider_request_commit_must_preserve_identity(self) -> None:
        self.requests.return_id = "wrong"
        with self.assertRaises(ProviderError):
            await self.lifecycle.accept(self.request())
        self.assertFalse(self.sessions.rows[self.key].transcript)

    async def test_saved_versions_and_content_are_checked(self) -> None:
        for transform in (
            lambda state: replace(state, version=state.version + 1),
            lambda state: replace(state, plan_ids=("unexpected",)),
            lambda state: replace(state, next_event_sequence=state.next_event_sequence + 1),
        ):
            self.sessions.rows[self.key] = self.session
            self.sessions.saved_transform = transform
            with self.assertRaises(ProviderError):
                await self.lifecycle.add_references(self.key, SessionReferences(plan_ids=("plan",)))

    async def test_provider_timestamps_preserve_creation_and_monotonic_update(self) -> None:
        stamped = replace(
            self.session, created_at="2026-10-16T01:00:00Z", updated_at="2026-10-16T01:00:01Z"
        )
        for transform in (
            lambda state: replace(state, created_at="2026-10-16T01:00:00.5Z"),
            lambda state: replace(state, updated_at="2026-10-16T01:00:00.9Z"),
            lambda state: replace(state, created_at=None, updated_at=None),
        ):
            self.sessions.rows[self.key] = stamped
            self.sessions.saved_transform = transform
            with self.assertRaises(ProviderError):
                await self.lifecycle.add_references(self.key, SessionReferences(plan_ids=("plan",)))
        self.sessions.rows[self.key] = stamped
        self.sessions.saved_transform = lambda state: replace(
            state, updated_at="2026-10-16T01:00:01+00:00"
        )
        saved = await self.lifecycle.add_references(self.key, SessionReferences(plan_ids=("plan",)))
        self.assertEqual(saved.updated_at, "2026-10-16T01:00:01+00:00")

    async def test_references_are_deduplicated_and_delete_is_versioned(self) -> None:
        references = SessionReferences(plan_ids=("plan", "plan"), project_ids=("project",))
        saved = await self.lifecycle.add_references(self.key, references)
        self.assertEqual(saved.plan_ids, ("plan",))
        self.assertEqual(await self.lifecycle.add_references(self.key, references), saved)
        with self.assertRaises(ConflictError):
            await self.lifecycle.delete(self.key, self.session.version)
        await self.lifecycle.delete(self.key, saved.version)
        self.assertNotIn(self.key, self.sessions.rows)

    async def test_scoped_list_validates_provider_output_and_page_limit(self) -> None:
        page = await self.lifecycle.list(SessionQuery(scope=self.scope))
        self.assertEqual(tuple(item.key for item in page.items), (self.key,))
        other = replace(self.key, scope=replace(self.scope, user_id="other"))
        self.sessions.page_override = SessionPage(items=(SessionSummary(key=other, version=1),))
        with self.assertRaises(CapabilityError):
            await self.lifecycle.list(SessionQuery(scope=self.scope))
        self.sessions.page_override = SessionPage(
            items=(
                SessionSummary(key=self.key, version=1),
                SessionSummary(key=replace(self.key, session_id="2"), version=1),
            )
        )
        with self.assertRaises(ProviderError):
            await self.lifecycle.list(SessionQuery(scope=self.scope, limit=1))

    async def test_gateway_output_uses_loaded_provenance_and_explicit_public_text(self) -> None:
        await self.lifecycle.accept(self.request())
        source = self.invocation()
        attached = await self.attach(source)
        event = self.event(source)
        message = require_gateway_message(
            attached, event, UserTurnContext(invocation=source, request=self.request())
        )
        committed = replace(attached, next_event_sequence=2, transcript=(*attached.transcript, message))
        self.sessions.rows[self.key] = committed
        self.publications.rows[event.event_id] = Publication(event=event)
        before = self.sessions.save_calls
        saved = await self.lifecycle.append_gateway(event)
        self.assertEqual(saved.transcript[-1].content, "Done")
        self.assertEqual(saved.next_event_sequence, 2)
        self.assertEqual(len(saved.transcript), 2)
        self.assertEqual(await self.lifecycle.append_gateway(event), saved)
        self.assertEqual(self.sessions.save_calls, before)
        with self.assertRaises(ConflictError):
            await self.lifecycle.append_gateway(replace(event, payload={"text": "Changed"}))

    async def test_missing_source_user_turn_unpublished_and_internal_output_fail(self) -> None:
        source = self.invocation()
        event = self.event(source)
        with self.assertRaises(NotFoundError):
            await self.lifecycle.append_gateway(event)
        self.publications.rows[event.event_id] = Publication(event=event)
        self.sessions.rows[self.key] = replace(self.session, next_event_sequence=2)
        with self.assertRaises(NotFoundError):
            await self.lifecycle.append_gateway(event)
        await self.attach(source)
        with self.assertRaises(NotFoundError):
            await self.lifecycle.append_gateway(event)
        await self.lifecycle.accept(self.request())
        with self.assertRaises(ConflictError):
            await self.lifecycle.append_gateway(event)
        self.sessions.rows[self.key] = replace(self.sessions.rows[self.key], next_event_sequence=1)
        with self.assertRaises(ValidationError):
            await self.lifecycle.append_gateway(event)
        self.sessions.rows[self.key] = replace(self.sessions.rows[self.key], next_event_sequence=2)
        internal = self.invocation("cv")
        await self.attach(internal)
        self.publications.rows[event.event_id] = Publication(event=self.event(internal))
        with self.assertRaises(CapabilityError):
            await self.lifecycle.append_gateway(self.event(internal))

    async def test_gateway_verification_needs_explicit_coordinator_and_atomic_transcript(self) -> None:
        lifecycle = SessionLifecycle(
            replace(self.lifecycle.stores, coordinator=None), self.lifecycle.binding
        )
        with self.assertRaises(CapabilityError) as error:
            await lifecycle.append_gateway(self.event(self.invocation()))
        self.assertEqual(error.exception.code, "publication_store_required")
        with self.assertRaises(ValidationError):
            replace(self.lifecycle.stores, coordinator=object())
        self.assertIs(self.lifecycle.stores.sessions, self.sessions)
        self.assertIs(self.lifecycle.binding.gateway, self.gateway)

    async def test_missing_or_changed_transcript_pair_cannot_be_late_appended(self) -> None:
        await self.lifecycle.accept(self.request())
        source = self.invocation()
        attached = await self.attach(source)
        event = self.event(source)
        self.publications.rows[event.event_id] = Publication(event=event)
        self.sessions.rows[self.key] = replace(attached, next_event_sequence=2)
        before = self.sessions.save_calls
        with self.assertRaises(ConflictError) as error:
            await self.lifecycle.append_gateway(event)
        self.assertEqual(error.exception.code, "atomic_transcript_required")
        self.assertEqual(self.sessions.save_calls, before)
        self.assertEqual(self.sessions.rows[self.key].transcript, attached.transcript)

    async def test_rebind_preserves_historical_dialogue_but_not_new_output_authority(self) -> None:
        await self.lifecycle.accept(self.request())
        source = self.invocation()
        source = replace(
            source,
            completion=CompletionRef(event_id="e1"),
            checkpoint=replace(source.checkpoint, phase=AgentPhase.COMPLETED),
        )
        attached = await self.attach(source)
        event = self.event(source)
        message = require_gateway_message(
            attached, event, UserTurnContext(invocation=source, request=self.request())
        )
        original = replace(
            attached,
            next_event_sequence=2,
            transcript=(*attached.transcript, message),
            plan_ids=("plan",),
            project_ids=("project",),
        )
        self.sessions.rows[self.key] = original
        self.publications.rows[event.event_id] = Publication(event=event)
        destination = replace(self.gateway, version="2")
        self.sessions.rebind_target = destination
        lifecycle = SessionLifecycle(
            self.lifecycle.stores, replace(self.lifecycle.binding, gateway=destination)
        )
        with self.assertRaises(CapabilityError):
            await lifecycle.restore(self.key.session_id)
        rebound = await lifecycle.rebind_gateway(self.key, original.version)
        self.assertEqual(rebound.gateway_agent, destination)
        self.assertEqual(rebound.historical_gateway_agents, (self.gateway,))
        self.assertEqual(rebound.transcript, original.transcript)
        self.assertEqual(rebound.invocations, original.invocations)
        self.assertEqual(
            (rebound.plan_ids, rebound.project_ids, rebound.next_event_sequence),
            (original.plan_ids, original.project_ids, original.next_event_sequence),
        )
        self.assertEqual(self.invocations.rows[source.key], source)
        self.assertEqual(await lifecycle.append_gateway(event), rebound)
        with self.assertRaises(CapabilityError):
            rebound.require_user_output(source)
        self.assertEqual(await lifecycle.rebind_gateway(self.key, rebound.version), rebound)
        self.assertEqual(self.sessions.rebind_calls, 1)

    async def test_rebind_requires_scoped_matching_version_and_no_active_invocations(self) -> None:
        destination = replace(self.gateway, version="2")
        self.sessions.rebind_target = destination
        lifecycle = SessionLifecycle(
            self.lifecycle.stores, replace(self.lifecycle.binding, gateway=destination)
        )
        with self.assertRaises(ConflictError):
            await lifecycle.rebind_gateway(self.key, self.session.version + 1)
        with self.assertRaises(CapabilityError):
            await lifecycle.rebind_gateway(
                replace(self.key, scope=replace(self.scope, user_id="other")), 1
            )
        attached = await self.attach(self.invocation())
        with self.assertRaises(ConflictError) as error:
            await lifecycle.rebind_gateway(self.key, attached.version)
        self.assertEqual(error.exception.code, "active_session_invocation")
        self.assertEqual(self.sessions.rebind_calls, 0)

    async def test_rebind_to_current_gateway_is_noop_even_with_active_work(self) -> None:
        attached = await self.attach(self.invocation())
        result = await self.lifecycle.rebind_gateway(self.key, attached.version)
        self.assertEqual(result, attached)
        self.assertEqual(self.sessions.rebind_calls, 0)

    async def test_rebind_validates_provider_result_content_and_version(self) -> None:
        destination = replace(self.gateway, version="2")
        self.sessions.rebind_target = destination
        lifecycle = SessionLifecycle(
            self.lifecycle.stores, replace(self.lifecycle.binding, gateway=destination)
        )
        for transform in (
            lambda state: replace(state, plan_ids=("unexpected",)),
            lambda state: replace(state, version=state.version + 1),
        ):
            self.sessions.rows[self.key] = self.session
            self.sessions.saved_transform = transform
            with self.assertRaises(ProviderError):
                await lifecycle.rebind_gateway(self.key, self.session.version)

    async def test_pure_gateway_guard_rejects_wrong_task_and_hidden_payload(self) -> None:
        source = self.invocation()
        session = await self.attach(source)
        context = UserTurnContext(invocation=source, request=self.request())
        for event in (
            replace(self.event(source), task_id="wrong"),
            replace(self.event(source), audience=EventAudience.INTERNAL),
            replace(self.event(source), payload={"private_debug": "secret"}),
        ):
            with self.assertRaises((CapabilityError, ValidationError)):
                require_gateway_message(session, event, context)

    async def test_loaded_invocation_key_and_persisted_version_checked(self) -> None:
        source = self.invocation()
        self.invocations.override = replace(source, version=0)
        with self.assertRaises(ProviderError):
            await self.lifecycle.attach_invocation(source.key)
        self.invocations.override = replace(source, key=replace(source.key, invocation_id="different"))
        with self.assertRaises(ProviderError):
            await self.lifecycle.attach_invocation(source.key)

    async def setup_question(self) -> AgentExchange:
        gateway = self.invocation()
        cv = replace(self.invocation("cv"), parent=gateway.key)
        original = AgentExchange(
            key=ExchangeKey(session=self.key, exchange_id="task"),
            request_id="r1",
            task_id="task",
            sender=gateway.key,
            recipient=cv.key,
            time="2026-10-16T01:00:00Z",
            task=cv.task,
        )
        question = AgentExchange(
            key=ExchangeKey(session=self.key, exchange_id="question"),
            request_id="r1",
            task_id="task",
            sender=cv.key,
            recipient=gateway.key,
            time="2026-10-16T01:00:01Z",
            reply_to=original.key,
            clarification_request=ClarificationRequest(
                question="Which dataset?", requested_fields=("dataset",)
            ),
        )
        gateway = replace(
            gateway,
            handling=question.key,
            checkpoint=replace(gateway.checkpoint, phase=AgentPhase.AWAITING_INPUT),
        )
        cv = replace(
            cv,
            clarification=question.key,
            checkpoint=replace(cv.checkpoint, phase=AgentPhase.CLARIFICATION_REQUIRED),
        )
        await self.attach(gateway)
        await self.attach(cv)
        self.exchanges.rows[original.key] = original
        self.exchanges.rows[question.key] = question
        return question

    async def test_clarification_answer_uses_exact_persisted_question(self) -> None:
        question = await self.setup_question()
        answer = replace(self.request("r2"), reply_to=question.key, text="Use dataset A")
        saved = await self.lifecycle.accept(answer)
        self.assertEqual(saved.transcript[-1].request_id, "r2")
        self.assertEqual(saved.transcript[-1].task_id, "task")
        gateway_key = question.recipient
        gateway = self.invocations.rows[gateway_key]
        self.invocations.rows[gateway_key] = replace(gateway, handling=None)
        self.assertEqual(await self.lifecycle.accept(answer), saved)
        self.assertEqual(len(self.invocations.rows), 2)

    async def test_multiple_partial_answers_keep_exact_question_and_separate_immutable_turns(
        self,
    ) -> None:
        question = await self.setup_question()
        first = replace(self.request("r2"), reply_to=question.key, text="First partial answer")
        second = replace(self.request("r3"), reply_to=question.key, text="Second partial answer")
        prepared = await self.lifecycle.prepare_accept(first)
        self.assertEqual(self.requests.put_calls, 0)
        self.assertEqual(prepared.transcript[-1].request_id, "r2")
        await self.lifecycle.accept(first)
        accepted = await self.lifecycle.accept(second)
        self.assertEqual([message.request_id for message in accepted.transcript], ["r2", "r3"])
        self.assertEqual(self.requests.rows[(self.key, "r2")], first)
        self.assertEqual(self.requests.rows[(self.key, "r3")], second)
        self.assertEqual(self.invocations.rows[question.recipient].handling, question.key)
        with self.assertRaises(ConflictError):
            await self.lifecycle.prepare_accept(replace(first, text="Changed answer"))

    async def test_clarification_wrong_question_task_and_missing_origin_fail(self) -> None:
        question = await self.setup_question()
        answer = replace(self.request("r2"), reply_to=question.key)
        with self.assertRaises(ValidationError):
            await self.lifecycle.accept(replace(answer, task_id="unrelated"))
        with self.assertRaises(NotFoundError):
            await self.lifecycle.accept(
                replace(answer, reply_to=replace(question.key, exchange_id="missing"))
            )
        del self.exchanges.rows[question.reply_to]
        with self.assertRaises(NotFoundError):
            await self.lifecycle.accept(answer)
        self.assertFalse(self.requests.rows)

    async def test_clarification_requires_loaded_terminal_source_and_gateway_handling(self) -> None:
        question = await self.setup_question()
        source = self.invocations.rows[question.sender]
        self.invocations.rows[source.key] = replace(
            source, clarification=None, checkpoint=replace(source.checkpoint, phase=AgentPhase.READY)
        )
        with self.assertRaises(ValidationError):
            await self.lifecycle.accept(replace(self.request("r2"), reply_to=question.key))
        self.invocations.rows[source.key] = source
        gateway = self.invocations.rows[question.recipient]
        self.invocations.rows[gateway.key] = replace(gateway, handling=None)
        with self.assertRaises(ValidationError):
            await self.lifecycle.accept(replace(self.request("r2"), reply_to=question.key))
