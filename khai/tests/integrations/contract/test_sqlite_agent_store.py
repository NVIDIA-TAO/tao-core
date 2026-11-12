# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent SQLite contract checks: actual transactions, recovery and scoped records."""

import asyncio
import sqlite3
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.callbacks import CallbackKind, ExecutionRef, StatusCallback
from khai.core.contracts.events import EventAudience, HarnessEvent, HarnessEventKind
from khai.core.contracts.exchanges import (
    AgentExchange,
    AgentTask,
    ClarificationRequest,
    ClarificationResponse,
)
from khai.core.contracts.invocations import (
    AgentCheckpoint,
    AgentPhase,
    CompletionRef,
    InvocationState,
)
from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    Message,
    ModelRef,
    Role,
)
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.runtime import Publication, PublicationQuery, RuntimeCommit
from khai.core.contracts.scope import (
    AccessScope,
    ExchangeKey,
    InvocationKey,
    SessionKey,
)
from khai.core.contracts.sessions import ConversationMessage, SessionQuery, SessionState
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    SchemaVersionError,
    ValidationError,
)
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig

TIME = "2026-10-16T01:00:00Z"
GUARD_ERRORS = (CapabilityError, ConflictError, NotFoundError, ValidationError)


class SQLiteAgentStoreContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "agent.sqlite3"
        self.scope = AccessScope(user_id="user-a", workspace_id="workspace")
        self.gateway = AgentRef(name="intake", version="1")
        self.config = SQLiteStoreConfig(
            path=self.path,
            scope=self.scope,
            gateway=self.gateway,
            busy_timeout_seconds=2.0,
        )
        self.store = await SQLiteAgentStore.open(self.config)
        self.key = SessionKey(scope=self.scope, session_id="session")
        self.request = UserRequest(
            request_id="r1", task_id="task", session=self.key, text="Improve accuracy"
        )
        self.intake = InvocationState(
            key=InvocationKey(session=self.key, invocation_id="intake"),
            request_id="r1",
            task_id="task",
            task=AgentTask(name="intake", input={"text": self.request.text}),
            model=AgentModelConfig(model=ModelRef(provider="test", name="model"), max_output_tokens=64),
            checkpoint=AgentCheckpoint(active_agent=self.gateway, phase=AgentPhase.READY),
            messages=(Message(role=Role.USER, content="private invocation input"),),
        )
        self.user_message = ConversationMessage(
            message_id="request:r1",
            request_id="r1",
            task_id="task",
            role=Role.USER,
            content=self.request.text,
        )
        self.initial = RuntimeCommit(
            commit_id="initial",
            session=SessionState(
                key=self.key,
                gateway_agent=self.gateway,
                invocations=(self.intake.key,),
                transcript=(self.user_message,),
            ),
            requests=(self.request,),
            invocations=(self.intake,),
        )
        self.receipt = await self.store.coordinator.commit(self.initial)

    def output_batch(self, receipt=None) -> RuntimeCommit:
        receipt = self.receipt if receipt is None else receipt
        source = next(state for state in receipt.invocations if state.key == self.intake.key)
        event = HarnessEvent(
            event_id="output",
            request_id="r1",
            task_id="task",
            session=self.key,
            invocation=source.key,
            agent=self.gateway.name,
            sequence=receipt.session.next_event_sequence,
            time=TIME,
            kind=HarnessEventKind.OUTPUT,
            audience=EventAudience.USER,
            payload={"text": "Your result is ready"},
        )
        completed = replace(
            source,
            checkpoint=replace(source.checkpoint, phase=AgentPhase.COMPLETED),
            completion=CompletionRef(event_id=event.event_id),
            messages=(
                *source.messages,
                Message(role=Role.ASSISTANT, content="private model reasoning"),
            ),
        )
        message = ConversationMessage(
            message_id=f"event:{event.event_id}",
            request_id=event.request_id,
            task_id=event.task_id,
            role=Role.ASSISTANT,
            content=event.payload["text"],
            source_agent=self.gateway,
            source_invocation=source.key,
        )
        return RuntimeCommit(
            commit_id="complete",
            session=replace(
                receipt.session,
                next_event_sequence=event.sequence + 1,
                transcript=(*receipt.session.transcript, message),
            ),
            invocations=(completed,),
            publications=(Publication(event=event),),
        )

    async def child_receipt(self):
        cv = replace(
            self.intake,
            key=replace(self.intake.key, invocation_id="cv"),
            parent=self.intake.key,
            task=AgentTask(name="cv", input={"metric": "accuracy"}),
            checkpoint=AgentCheckpoint(
                active_agent=AgentRef(name="cv", version="1"), phase=AgentPhase.READY
            ),
        )
        assignment = AgentExchange(
            key=ExchangeKey(session=self.key, exchange_id="assignment"),
            request_id="r1",
            task_id="task",
            sender=self.intake.key,
            recipient=cv.key,
            time=TIME,
            task=cv.task,
        )
        batch = RuntimeCommit(
            commit_id="child",
            session=replace(self.receipt.session, invocations=(self.intake.key, cv.key)),
            invocations=(cv,),
            exchanges=(assignment,),
        )
        return await self.store.coordinator.commit(batch)

    async def test_individual_snapshot_cannot_make_internal_agent_await_user(self) -> None:
        child = (await self.child_receipt()).invocations[0]
        invalid = replace(child, checkpoint=replace(child.checkpoint, phase=AgentPhase.AWAITING_INPUT))
        with self.assertRaises(CapabilityError):
            await self.store.invocations.save(invalid, child.version)
        self.assertEqual(await self.store.invocations.load(child.key), child)

    async def test_unattached_invocation_stays_dormant_until_registered(self) -> None:
        state = replace(self.intake, key=replace(self.intake.key, invocation_id="unattached"))
        saved = await self.store.invocations.save(state, 0)
        self.assertEqual(saved.checkpoint.phase, AgentPhase.READY)
        advancing = replace(saved, checkpoint=replace(saved.checkpoint, phase=AgentPhase.AWAITING_MODEL))
        with self.assertRaises(CapabilityError):
            await self.store.invocations.save(advancing, saved.version)
        self.assertEqual(await self.store.invocations.load(state.key), saved)

    async def question_receipt(self):
        children = await self.child_receipt()
        cv = children.invocations[0]
        intake = await self.store.invocations.load(self.intake.key)
        question = AgentExchange(
            key=ExchangeKey(session=self.key, exchange_id="question"),
            request_id="r1",
            task_id="task",
            sender=cv.key,
            recipient=intake.key,
            time=TIME,
            reply_to=ExchangeKey(session=self.key, exchange_id="assignment"),
            clarification_request=ClarificationRequest(
                question="Which dataset?", requested_fields=("dataset",)
            ),
        )
        cv = replace(
            cv,
            clarification=question.key,
            checkpoint=replace(cv.checkpoint, phase=AgentPhase.CLARIFICATION_REQUIRED),
        )
        intake = replace(
            intake,
            handling=question.key,
            checkpoint=replace(intake.checkpoint, phase=AgentPhase.AWAITING_INPUT),
        )
        batch = RuntimeCommit(
            commit_id="question",
            session=children.session,
            invocations=(intake, cv),
            exchanges=(question,),
        )
        return await self.store.coordinator.commit(batch)

    async def test_public_private_and_immutable_records_survive_reopen(self) -> None:
        other = await SQLiteAgentStore.open(self.config)
        session = await other.sessions.load(self.key)
        invocation = await other.invocations.load(self.intake.key)
        self.assertEqual(session, self.receipt.session)
        self.assertEqual(invocation, self.receipt.invocations[0])
        self.assertEqual(session.transcript, (self.user_message,))
        self.assertNotIn("private invocation input", repr(session.to_dict()))
        self.assertEqual(await other.requests.get(self.key, "r1"), self.request)
        self.assertEqual(session.version, 1)
        self.assertIsNotNone(session.created_at)
        self.assertIsNotNone(invocation.updated_at)

    async def test_newer_database_schema_is_rejected_without_creating_tables(
        self,
    ) -> None:
        newer_path = Path(self.directory.name) / "newer.sqlite3"
        connection = sqlite3.connect(newer_path)
        self.addCleanup(connection.close)
        connection.execute("PRAGMA user_version=2")
        connection.commit()
        with self.assertRaises(SchemaVersionError):
            await SQLiteAgentStore.open(replace(self.config, path=newer_path))
        self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 2)
        tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        self.assertEqual(tables, [])

    async def test_sqlite_configuration_rejects_implicit_memory_and_invalid_timeouts(
        self,
    ) -> None:
        with self.assertRaises(ValidationError):
            replace(self.config, path=Path(":memory:"))
        for timeout in (0, -1, True, float("inf"), float("nan")):
            with self.assertRaises(ValidationError):
                replace(self.config, busy_timeout_seconds=timeout)

    async def test_atomic_outcome_and_publication_can_be_recovered_and_replayed(
        self,
    ) -> None:
        batch = self.output_batch()
        complete = await self.store.coordinator.commit(batch)
        self.assertEqual(complete.session.next_event_sequence, 2)
        self.assertTrue(complete.invocations[0].is_terminal)
        self.assertEqual(await self.store.coordinator.get_commit(self.key, "complete"), complete)
        self.assertEqual(await self.store.coordinator.commit(batch), complete)
        self.assertEqual(await self.store.sessions.load(self.key), complete.session)
        self.assertEqual(
            await self.store.coordinator.events(self.key, PublicationQuery()),
            batch.publications,
        )
        self.assertEqual(
            await self.store.coordinator.get_event(self.key, "output"),
            batch.publications[0],
        )
        await self.store.coordinator.acknowledge(self.key, "output")
        await self.store.coordinator.acknowledge(self.key, "output")
        self.assertEqual(
            await self.store.coordinator.events(self.key, PublicationQuery()),
            batch.publications,
        )
        self.assertEqual(
            await self.store.coordinator.events(self.key, PublicationQuery(after_sequence=1)),
            (),
        )
        self.assertNotIn("private model reasoning", repr(complete.session.to_dict()))

    async def test_changed_commit_retry_conflicts_before_stale_version_checks(
        self,
    ) -> None:
        original = await self.store.coordinator.commit(self.output_batch())
        changed = replace(
            self.output_batch(),
            session=replace(self.output_batch().session, plan_ids=("changed",)),
        )
        with self.assertRaises(ConflictError):
            await self.store.coordinator.commit(changed)
        self.assertEqual(await self.store.coordinator.get_commit(self.key, "complete"), original)
        self.assertEqual(await self.store.sessions.load(self.key), original.session)

    async def test_missing_terminal_outcome_rolls_back_requests_and_state(self) -> None:
        invalid = replace(
            self.output_batch(),
            publications=(),
            session=replace(self.receipt.session, plan_ids=("not-committed",)),
            requests=(replace(self.request, request_id="new-request"),),
        )
        with self.assertRaises(GUARD_ERRORS):
            await self.store.coordinator.commit(invalid)
        self.assertEqual(await self.store.sessions.load(self.key), self.receipt.session)
        self.assertEqual(
            await self.store.invocations.load(self.intake.key),
            self.receipt.invocations[0],
        )
        self.assertIsNone(await self.store.requests.get(self.key, "new-request"))
        self.assertIsNone(await self.store.coordinator.get_commit(self.key, "complete"))
        self.assertEqual(await self.store.coordinator.events(self.key, PublicationQuery()), ())

    async def test_stale_session_update_is_atomic(self) -> None:
        await self.store.sessions.save(replace(self.receipt.session, plan_ids=("accepted",)), 1)
        with self.assertRaises(ConflictError):
            await self.store.coordinator.commit(self.output_batch())
        self.assertIsNone(await self.store.coordinator.get_event(self.key, "output"))
        self.assertEqual((await self.store.sessions.load(self.key)).plan_ids, ("accepted",))

    async def test_two_connections_race_one_wins_without_sequence_reuse(self) -> None:
        other = await SQLiteAgentStore.open(self.config)
        first = self.output_batch()
        second = replace(first, commit_id="competing")
        outcomes = await asyncio.gather(
            self.store.coordinator.commit(first),
            other.coordinator.commit(second),
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(item, ConflictError) for item in outcomes), 1)
        self.assertEqual(sum(not isinstance(item, BaseException) for item in outcomes), 1)
        self.assertEqual(len(await self.store.coordinator.events(self.key, PublicationQuery())), 1)
        self.assertEqual((await self.store.sessions.load(self.key)).next_event_sequence, 2)

    async def test_concurrent_identical_commit_returns_same_receipt(self) -> None:
        other = await SQLiteAgentStore.open(self.config)
        batch = self.output_batch()
        first, second = await asyncio.gather(
            self.store.coordinator.commit(batch), other.coordinator.commit(batch)
        )
        self.assertEqual(first, second)
        self.assertEqual(first.session.version, 2)

    async def test_cancelled_thread_awaiter_recovers_by_commit_identity(self) -> None:
        original_to_thread = asyncio.to_thread
        started, finished = threading.Event(), threading.Event()

        async def observed_to_thread(function, *arguments):
            def run():
                started.set()
                try:
                    return function(*arguments)
                finally:
                    finished.set()

            return await original_to_thread(run)

        lock = sqlite3.connect(self.path)
        self.addCleanup(lock.close)
        lock.execute("BEGIN IMMEDIATE")
        with patch("asyncio.to_thread", observed_to_thread):
            task = asyncio.create_task(self.store.coordinator.commit(self.output_batch()))
            self.assertTrue(await original_to_thread(started.wait, 1.0))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            lock.rollback()
            self.assertTrue(await original_to_thread(finished.wait, 2.0))
        recovered = await self.store.coordinator.get_commit(self.key, "complete")
        self.assertIsNotNone(recovered)
        self.assertEqual(await self.store.coordinator.commit(self.output_batch()), recovered)
        self.assertEqual(recovered.session.next_event_sequence, 2)

    async def test_scope_checks_cover_all_read_write_surfaces(self) -> None:
        foreign = replace(self.key, scope=replace(self.scope, user_id="other"))
        foreign_invocation = replace(self.intake.key, session=foreign)
        operations = (
            self.store.sessions.load(foreign),
            self.store.sessions.delete(foreign, 1),
            self.store.sessions.list(SessionQuery(scope=foreign.scope)),
            self.store.requests.get(foreign, "r1"),
            self.store.requests.put(replace(self.request, session=foreign)),
            self.store.invocations.load(foreign_invocation),
            self.store.exchanges.get(ExchangeKey(session=foreign, exchange_id="unknown")),
            self.store.coordinator.get_commit(foreign, "initial"),
            self.store.coordinator.events(foreign, PublicationQuery()),
            self.store.coordinator.get_event(foreign, "output"),
            self.store.coordinator.acknowledge(foreign, "output"),
        )
        for operation in operations:
            with self.assertRaises(CapabilityError):
                await operation

    async def test_same_database_can_partition_identical_session_ids(self) -> None:
        other_scope = replace(self.scope, user_id="other")
        other = await SQLiteAgentStore.open(replace(self.config, scope=other_scope))
        key = replace(self.key, scope=other_scope)
        state = await other.sessions.save(SessionState(key=key, gateway_agent=self.gateway), 0)
        self.assertEqual(state.version, 1)
        self.assertEqual(
            (await self.store.sessions.list(SessionQuery(scope=self.scope))).items[0].key,
            self.key,
        )
        self.assertEqual(
            (await other.sessions.list(SessionQuery(scope=other_scope))).items[0].key,
            key,
        )

    async def test_gateway_rebinding_and_private_history_in_public_transcript_fail(
        self,
    ) -> None:
        changed = replace(self.receipt.session, gateway_agent=replace(self.gateway, version="2"))
        with self.assertRaises(GUARD_ERRORS):
            await self.store.sessions.save(changed, 1)
        forged = ConversationMessage(
            message_id="forged",
            request_id="r1",
            task_id="task",
            role=Role.ASSISTANT,
            content="private model reasoning",
            source_agent=self.gateway,
            source_invocation=self.intake.key,
        )
        with self.assertRaises(GUARD_ERRORS):
            await self.store.sessions.save(
                replace(self.receipt.session, transcript=(self.user_message, forged)), 1
            )
        self.assertEqual(await self.store.sessions.load(self.key), self.receipt.session)

    async def test_session_counter_and_missing_invocation_reference_cannot_be_forged(
        self,
    ) -> None:
        for state in (
            replace(self.receipt.session, next_event_sequence=9),
            replace(
                self.receipt.session,
                invocations=(
                    *self.receipt.session.invocations,
                    replace(self.intake.key, invocation_id="missing"),
                ),
            ),
            replace(self.receipt.session, transcript=()),
        ):
            with self.assertRaises(GUARD_ERRORS):
                await self.store.sessions.save(state, 1)

    async def test_invocation_versions_bindings_and_missing_completion_evidence(
        self,
    ) -> None:
        loaded = self.receipt.invocations[0]
        with self.assertRaises(ConflictError):
            await self.store.invocations.save(loaded, 0)
        for state in (
            replace(loaded, request_id="different"),
            replace(
                loaded,
                model=replace(loaded.model, model=replace(loaded.model.model, name="other")),
            ),
            self.output_batch().invocations[0],
        ):
            with self.assertRaises(GUARD_ERRORS):
                await self.store.invocations.save(state, 1)

    async def test_user_requests_are_immutable_and_need_exact_clarification_reference(
        self,
    ) -> None:
        self.assertEqual(await self.store.requests.put(self.request), "r1")
        with self.assertRaises(ConflictError):
            await self.store.requests.put(replace(self.request, text="changed"))
        answer = replace(
            self.request,
            request_id="r2",
            reply_to=ExchangeKey(session=self.key, exchange_id="missing"),
        )
        with self.assertRaises(GUARD_ERRORS):
            await self.store.requests.put(answer)
        self.assertIsNone(await self.store.requests.get(self.key, "r2"))

    async def test_invalid_public_event_source_rolls_back_whole_batch(self) -> None:
        batch = self.output_batch()
        event = replace(batch.publications[0].event, agent="cv")
        invalid = replace(batch, publications=(Publication(event=event),))
        with self.assertRaises(GUARD_ERRORS):
            await self.store.coordinator.commit(invalid)
        self.assertEqual(await self.store.sessions.load(self.key), self.receipt.session)
        self.assertIsNone(await self.store.coordinator.get_event(self.key, event.event_id))

    async def test_public_output_cannot_name_a_missing_user_submission(self) -> None:
        batch = self.output_batch()
        event = replace(batch.publications[0].event, request_id="never-submitted")
        output = replace(batch.session.transcript[-1], request_id=event.request_id)
        invalid = replace(
            batch,
            session=replace(batch.session, transcript=(self.user_message, output)),
            publications=(Publication(event=event),),
        )
        with self.assertRaises(GUARD_ERRORS):
            await self.store.coordinator.commit(invalid)
        self.assertEqual(await self.store.sessions.load(self.key), self.receipt.session)
        self.assertIsNone(await self.store.coordinator.get_event(self.key, event.event_id))

    async def test_empty_model_turn_stays_private_without_claiming_completion(
        self,
    ) -> None:
        source = self.receipt.invocations[0]
        empty_turn = Message(role=Role.ASSISTANT, content="", finish_reason=FinishReason.END_TURN)
        updated = replace(source, messages=(*source.messages, empty_turn))
        saved = await self.store.invocations.save(updated, source.version)
        self.assertFalse(saved.is_terminal)
        self.assertEqual(saved.messages[-1], empty_turn)
        self.assertEqual((await self.store.sessions.load(self.key)).transcript, (self.user_message,))
        self.assertEqual(await self.store.coordinator.events(self.key, PublicationQuery()), ())

    async def test_terminal_invocation_cannot_be_reopened_or_rewritten(self) -> None:
        complete = await self.store.coordinator.commit(self.output_batch())
        loaded = complete.invocations[0]
        reopened = replace(
            loaded,
            completion=None,
            checkpoint=replace(loaded.checkpoint, phase=AgentPhase.READY),
        )
        with self.assertRaises(GUARD_ERRORS):
            await self.store.invocations.save(reopened, loaded.version)
        with self.assertRaises(GUARD_ERRORS):
            await self.store.invocations.save(replace(loaded, messages=()), loaded.version)

    async def test_clarification_is_persisted_with_terminal_source_and_loaded_original(
        self,
    ) -> None:
        receipt = await self.question_receipt()
        cv = next(state for state in receipt.invocations if state.agent.name == "cv")
        self.assertTrue(cv.is_terminal)
        question = await self.store.exchanges.get(cv.clarification)
        self.assertEqual(question.clarification_request.question, "Which dataset?")
        self.assertEqual(await self.store.exchanges.put(question), question.key)
        with self.assertRaises(ConflictError):
            await self.store.exchanges.put(
                replace(
                    question,
                    clarification_request=ClarificationRequest(question="Changed?"),
                )
            )

    async def followup_batch(self) -> RuntimeCommit:
        receipt = await self.question_receipt()
        old = next(state for state in receipt.invocations if state.agent.name == "cv")
        gateway = next(state for state in receipt.invocations if state.agent.name == "intake")
        answer = replace(
            self.request,
            request_id="r2",
            text="Use dataset A",
            reply_to=old.clarification,
        )
        task = AgentTask(
            name="cv",
            input={"metric": "accuracy"},
            clarification_response=ClarificationResponse(values={"dataset": "A"}),
        )
        new = replace(
            old,
            key=replace(old.key, invocation_id="cv-followup"),
            request_id="r2",
            previous=old.key,
            task=task,
            version=0,
            messages=(),
            clarification=None,
            created_at=None,
            updated_at=None,
            checkpoint=replace(old.checkpoint, phase=AgentPhase.READY),
        )
        followup = AgentExchange(
            key=ExchangeKey(session=self.key, exchange_id="followup"),
            request_id="r2",
            task_id="task",
            sender=gateway.key,
            recipient=new.key,
            time=TIME,
            task=task,
            caused_by=old.clarification,
        )
        session = replace(receipt.session, invocations=(*receipt.session.invocations, new.key))
        answer_message = replace(
            self.user_message,
            message_id="request:r2",
            request_id="r2",
            content=answer.text,
        )
        return RuntimeCommit(
            commit_id="followup",
            invocations=(new,),
            exchanges=(followup,),
            requests=(answer,),
            session=replace(session, transcript=(*session.transcript, answer_message)),
        )

    async def test_clarification_followup_needs_persisted_matching_user_answer(
        self,
    ) -> None:
        accepted = await self.followup_batch()
        old = await self.store.invocations.load(accepted.invocations[0].previous)
        missing = replace(
            accepted,
            requests=(),
            session=replace(accepted.session, transcript=(self.user_message,)),
        )
        with self.assertRaises(GUARD_ERRORS):
            await self.store.coordinator.commit(missing)
        committed = await self.store.coordinator.commit(accepted)
        self.assertEqual(committed.invocations[0].previous, old.key)
        self.assertEqual(committed.invocations[0].messages, ())
        self.assertEqual(await self.store.invocations.load(old.key), old)

    async def test_new_linked_invocation_rejects_private_history_or_non_ready_checkpoint(
        self,
    ) -> None:
        batch = await self.followup_batch()
        new = batch.invocations[0]
        for changed in (
            replace(
                new,
                messages=(Message(role=Role.USER, content="copied predecessor history"),),
            ),
            replace(new, checkpoint=replace(new.checkpoint, phase=AgentPhase.AWAITING_MODEL)),
        ):
            with self.assertRaises(GUARD_ERRORS):
                await self.store.coordinator.commit(replace(batch, invocations=(changed,)))
        self.assertIsNone(await self.store.invocations.load(new.key))

    async def test_new_linked_invocation_requires_its_causal_exchange(self) -> None:
        batch = await self.followup_batch()
        with self.assertRaises(GUARD_ERRORS):
            await self.store.coordinator.commit(replace(batch, exchanges=()))
        self.assertIsNone(await self.store.invocations.load(batch.invocations[0].key))

    async def test_identical_answer_retry_survives_gateway_progress(self) -> None:
        batch = await self.followup_batch()
        await self.store.coordinator.commit(batch)
        source = await self.store.invocations.load(self.intake.key)
        advanced = replace(
            source,
            handling=None,
            checkpoint=replace(source.checkpoint, phase=AgentPhase.READY),
        )
        await self.store.invocations.save(advanced, source.version)
        self.assertEqual(await self.store.requests.put(batch.requests[0]), "r2")

    async def test_old_input_question_remains_valid_after_gateway_completion(
        self,
    ) -> None:
        source = self.receipt.invocations[0]
        question = replace(
            self.output_batch().publications[0].event,
            event_id="input-question",
            kind=HarnessEventKind.NEEDS_INPUT,
            payload={"text": "Which target?"},
        )
        transcript = ConversationMessage(
            message_id="event:input-question",
            request_id="r1",
            task_id="task",
            role=Role.ASSISTANT,
            content="Which target?",
            source_agent=self.gateway,
            source_invocation=source.key,
        )
        asked = await self.store.coordinator.commit(
            RuntimeCommit(
                commit_id="ask",
                session=replace(
                    self.receipt.session,
                    next_event_sequence=2,
                    transcript=(*self.receipt.session.transcript, transcript),
                ),
                invocations=(
                    replace(
                        source,
                        checkpoint=replace(source.checkpoint, phase=AgentPhase.AWAITING_INPUT),
                    ),
                ),
                publications=(Publication(event=question),),
            )
        )
        completed = await self.store.coordinator.commit(self.output_batch(asked))
        self.assertEqual(len(completed.session.transcript), 3)
        self.assertEqual(completed.session.transcript[1], transcript)
        self.assertEqual(len(await self.store.coordinator.events(self.key, PublicationQuery())), 2)

    async def test_machine_callback_and_agent_event_share_ordered_delivery_counter(
        self,
    ) -> None:
        batch = self.output_batch()
        event = batch.publications[0].event
        callback = StatusCallback(
            event_id="status",
            request_id="r1",
            task_id="task",
            session=self.key,
            execution=ExecutionRef(plan_id="plan", project_id="project"),
            source_component="supervisor",
            sequence=2,
            time=TIME,
            kind=CallbackKind.STATUS,
            status="completed",
        )
        batch = replace(
            batch,
            session=replace(
                batch.session,
                next_event_sequence=3,
                plan_ids=("plan",),
                project_ids=("project",),
            ),
            publications=(*batch.publications, Publication(callback=callback)),
        )
        await self.store.coordinator.commit(batch)
        records = await self.store.coordinator.events(self.key, PublicationQuery())
        self.assertEqual(tuple(item.record.sequence for item in records), (1, 2))
        self.assertEqual(
            tuple(item.record.event_id for item in records),
            (event.event_id, callback.event_id),
        )
        self.assertEqual(len((await self.store.sessions.load(self.key)).transcript), 2)

    async def test_event_id_namespace_collision_is_a_conflict_and_rolls_back(
        self,
    ) -> None:
        receipt = await self.store.coordinator.commit(self.output_batch())
        collision = StatusCallback(
            event_id="output",
            request_id="r1",
            task_id="task",
            session=self.key,
            execution=ExecutionRef(plan_id="plan"),
            source_component="supervisor",
            sequence=2,
            time=TIME,
            kind=CallbackKind.STATUS,
            status="completed",
        )
        batch = RuntimeCommit(
            commit_id="collision",
            session=replace(receipt.session, plan_ids=("plan",), next_event_sequence=3),
            publications=(Publication(callback=collision),),
        )
        with self.assertRaises(ConflictError):
            await self.store.coordinator.commit(batch)
        self.assertEqual(await self.store.sessions.load(self.key), receipt.session)
        self.assertIsNone(await self.store.coordinator.get_commit(self.key, "collision"))

    async def test_unknown_acknowledgement_and_versioned_deletion_fail_closed(
        self,
    ) -> None:
        with self.assertRaises(NotFoundError):
            await self.store.coordinator.acknowledge(self.key, "unknown")
        with self.assertRaises(ConflictError):
            await self.store.sessions.delete(self.key, self.receipt.session.version + 1)
        with self.assertRaises(CapabilityError):
            await self.store.sessions.delete(self.key, self.receipt.session.version)
        self.assertIsNotNone(await self.store.invocations.load(self.intake.key))
        empty_key = replace(self.key, session_id="unreferenced")
        empty = await self.store.sessions.save(
            SessionState(key=empty_key, gateway_agent=self.gateway), 0
        )
        await self.store.sessions.delete(empty_key, empty.version)
        self.assertIsNone(await self.store.sessions.load(empty_key))

    async def test_parent_cycle_rolls_back_every_new_invocation(self) -> None:
        first = replace(self.intake, key=replace(self.intake.key, invocation_id="cycle-a"))
        second = replace(self.intake, key=replace(self.intake.key, invocation_id="cycle-b"))
        first, second = replace(first, parent=second.key), replace(second, parent=first.key)
        batch = RuntimeCommit(
            commit_id="cycle",
            session=replace(
                self.receipt.session,
                invocations=(*self.receipt.session.invocations, first.key, second.key),
            ),
            invocations=(first, second),
        )
        with self.assertRaises(ValidationError) as error:
            await self.store.coordinator.commit(batch)
        self.assertEqual(error.exception.code, "invocation_parent_cycle")
        self.assertIsNone(await self.store.invocations.load(first.key))
        self.assertIsNone(await self.store.invocations.load(second.key))
        self.assertEqual(await self.store.sessions.load(self.key), self.receipt.session)

    async def test_nonterminal_sender_cannot_publish_result(self) -> None:
        from khai.core.contracts.exchanges import AgentResult

        receipt = await self.child_receipt()
        child = receipt.invocations[0]
        result = AgentExchange(
            key=ExchangeKey(session=self.key, exchange_id="premature-result"),
            sender=child.key,
            recipient=self.intake.key,
            request_id="r1",
            task_id="task",
            time=TIME,
            reply_to=ExchangeKey(session=self.key, exchange_id="assignment"),
            result=AgentResult(output={"answer": "unfinished"}),
        )
        with self.assertRaises(ValidationError) as error:
            await self.store.exchanges.put(result)
        self.assertEqual(error.exception.code, "missing_completion")
        self.assertIsNone(await self.store.exchanges.get(result.key))

    async def test_completed_assignment_cannot_have_second_outcome(self) -> None:
        from khai.core.contracts.exchanges import AgentResult

        receipt = await self.child_receipt()
        child = receipt.invocations[0]
        result = AgentExchange(
            key=ExchangeKey(session=self.key, exchange_id="result"),
            sender=child.key,
            recipient=self.intake.key,
            request_id="r1",
            task_id="task",
            time=TIME,
            reply_to=ExchangeKey(session=self.key, exchange_id="assignment"),
            result=AgentResult(output={"answer": "complete"}),
        )
        terminal = replace(
            child,
            checkpoint=replace(child.checkpoint, phase=AgentPhase.COMPLETED),
            completion=CompletionRef(exchange=result.key),
        )
        await self.store.coordinator.commit(
            RuntimeCommit(
                commit_id="child-complete",
                session=receipt.session,
                invocations=(terminal,),
                exchanges=(result,),
            )
        )
        self.assertEqual(await self.store.exchanges.put(result), result.key)
        changed = replace(result, key=replace(result.key, exchange_id="second"))
        with self.assertRaises(GUARD_ERRORS):
            await self.store.exchanges.put(changed)
        self.assertIsNone(await self.store.exchanges.get(changed.key))

    async def test_read_does_not_wait_for_reserved_writer_lock(self) -> None:
        with sqlite3.connect(self.path) as writer:
            writer.execute("BEGIN IMMEDIATE")
            try:
                loaded = await asyncio.wait_for(self.store.sessions.load(self.key), 0.3)
                self.assertEqual(loaded, self.receipt.session)
                self.assertEqual(
                    await asyncio.wait_for(self.store.coordinator.get_commit(self.key, "initial"), 0.3),
                    self.receipt,
                )
            finally:
                writer.rollback()

    async def test_sqlite_open_and_busy_errors_do_not_keep_raw_exceptions(self) -> None:
        from khai.core.errors import ProviderError

        with self.assertRaises(ProviderError) as opened:
            await SQLiteAgentStore.open(replace(self.config, path=Path(self.directory.name)))
        self.assertIsNone(opened.exception.__context__)
        self.assertIsNone(opened.exception.__cause__)
        self.assertNotIn(self.directory.name, str(opened.exception))
        bounded = await SQLiteAgentStore.open(replace(self.config, busy_timeout_seconds=0.01))
        with sqlite3.connect(self.path) as writer:
            writer.execute("BEGIN IMMEDIATE")
            try:
                with self.assertRaises(ProviderError) as busy:
                    await bounded.sessions.save(replace(self.receipt.session, plan_ids=("p",)), 1)
                self.assertTrue(busy.exception.info.retryable)
                self.assertIsNone(busy.exception.__context__)
            finally:
                writer.rollback()

    async def test_open_rejects_unavailable_wal(self) -> None:
        from khai.core.errors import ProviderError

        with patch.object(SQLiteAgentStore, "_connect", side_effect=lambda: sqlite3.connect(":memory:")):
            with self.assertRaises(ProviderError) as error:
                await SQLiteAgentStore.open(self.config)
        self.assertEqual(error.exception.code, "sqlite_wal_unavailable")

    async def test_explicit_gateway_rebind_preserves_history_but_not_old_output_authority(self) -> None:
        other = await SQLiteAgentStore.open(
            replace(self.config, gateway=replace(self.gateway, version="2"))
        )
        with self.assertRaises(ConflictError):
            await other.sessions.rebind_gateway(self.key, self.receipt.session.version)
        completed = await self.store.coordinator.commit(self.output_batch())
        rebound = await other.sessions.rebind_gateway(self.key, completed.session.version)
        self.assertEqual(rebound.transcript, completed.session.transcript)
        self.assertEqual(rebound.invocations, completed.session.invocations)
        self.assertEqual(rebound.next_event_sequence, completed.session.next_event_sequence)
        self.assertEqual(rebound.created_at, completed.session.created_at)
        self.assertEqual(rebound.historical_gateway_agents, (self.gateway,))
        self.assertEqual(await other.invocations.load(self.intake.key), completed.invocations[0])
        with self.assertRaises(CapabilityError):
            rebound.require_user_output(completed.invocations[0])
        with self.assertRaises(GUARD_ERRORS):
            await other.sessions.save(replace(rebound, historical_gateway_agents=()), rebound.version)
        self.assertEqual(await other.sessions.rebind_gateway(self.key, rebound.version), rebound)
        with self.assertRaises(ConflictError):
            await other.sessions.rebind_gateway(self.key, completed.session.version)
        returned = await self.store.sessions.rebind_gateway(self.key, rebound.version)
        self.assertEqual(returned.gateway_agent, self.gateway)
        self.assertEqual(returned.historical_gateway_agents, (other._config.gateway,))
        self.assertEqual(returned.transcript, completed.session.transcript)
        self.assertEqual(await self.store.invocations.load(self.intake.key), completed.invocations[0])

    async def test_multiple_partial_answers_preserve_original_child_question(self) -> None:
        receipt = await self.question_receipt()
        gateway = next(state for state in receipt.invocations if state.agent == self.gateway)
        first = replace(self.request, request_id="partial-1", text="Data A", reply_to=gateway.handling)
        second = replace(first, request_id="partial-2", text="Use accuracy too")
        self.assertEqual(await self.store.requests.put(first), first.request_id)
        self.assertEqual(await self.store.requests.put(second), second.request_id)
        self.assertEqual(await self.store.requests.get(self.key, first.request_id), first)
        self.assertEqual(await self.store.requests.get(self.key, second.request_id), second)
        self.assertEqual((await self.store.invocations.load(gateway.key)).handling, gateway.handling)

    async def test_remaining_scope_write_surfaces_reject_foreign_records(self) -> None:
        foreign = replace(self.key, scope=replace(self.scope, user_id="foreign"))
        state = replace(self.intake, key=replace(self.intake.key, session=foreign))
        session = SessionState(key=foreign, gateway_agent=self.gateway, invocations=(state.key,))
        exchange = AgentExchange(
            key=ExchangeKey(session=foreign, exchange_id="foreign-task"),
            sender=state.key,
            recipient=replace(state.key, invocation_id="child"),
            request_id="r1",
            task_id="task",
            time=TIME,
            task=state.task,
        )
        for operation in (
            self.store.sessions.save(session, 0),
            self.store.invocations.save(state, 0),
            self.store.exchanges.put(exchange),
            self.store.coordinator.commit(RuntimeCommit(commit_id="foreign", session=session)),
        ):
            with self.assertRaises(CapabilityError):
                await operation
        self.assertEqual(await self.store.sessions.load(self.key), self.receipt.session)

    async def test_session_pages_use_time_order_stable_ties_and_bound_cursors(self) -> None:
        import base64
        import json

        keys = [replace(self.key, session_id=value) for value in ("a", "b", "unknown")]
        for key in keys:
            await self.store.sessions.save(SessionState(key=key, gateway_agent=self.gateway), 0)
        timestamps = {
            "a": "2026-10-16T00:00:00.500000Z",
            "b": "2026-10-16T00:00:00.500Z",
            "session": "2026-10-16T00:00:00Z",
            "unknown": None,
        }
        with sqlite3.connect(self.path) as database:
            for rowid, payload in database.execute(
                "SELECT rowid,payload FROM records WHERE kind='session'"
            ).fetchall():
                document = json.loads(payload)
                document["created_at"] = timestamps[document["key"]["session_id"]]
                document["updated_at"] = timestamps[document["key"]["session_id"]]
                database.execute(
                    "UPDATE records SET payload=? WHERE rowid=?", (json.dumps(document), rowid)
                )
        first = await self.store.sessions.list(SessionQuery(scope=self.scope, limit=2))
        self.assertEqual([item.key.session_id for item in first.items], ["a", "b"])
        second = await self.store.sessions.list(
            SessionQuery(scope=self.scope, limit=2, cursor=first.next_cursor)
        )
        self.assertEqual([item.key.session_id for item in second.items], ["session", "unknown"])
        self.assertIsNone(second.next_cursor)
        with self.assertRaises(ValidationError):
            await self.store.sessions.list(SessionQuery(scope=self.scope, cursor="%not-base64"))
        document = json.loads(base64.urlsafe_b64decode(first.next_cursor))
        document["scope"] = replace(self.scope, user_id="other").to_dict()
        forged = base64.urlsafe_b64encode(json.dumps(document).encode()).decode()
        with self.assertRaises(ValidationError):
            await self.store.sessions.list(SessionQuery(scope=self.scope, cursor=forged))
        latest = await self.store.sessions.load(keys[0])
        await self.store.sessions.save(replace(latest, plan_ids=("new",)), latest.version)
        continued = await self.store.sessions.list(
            SessionQuery(scope=self.scope, cursor=first.next_cursor)
        )
        self.assertEqual([item.key.session_id for item in continued.items], ["session", "unknown"])
        # The anchor can move or disappear without invalidating the cursor's sort key.
        anchor = await self.store.sessions.load(keys[1])
        moved = await self.store.sessions.save(anchor, anchor.version)
        continued = await self.store.sessions.list(
            SessionQuery(scope=self.scope, cursor=first.next_cursor)
        )
        self.assertEqual([item.key.session_id for item in continued.items], ["session", "unknown"])
        await self.store.sessions.delete(keys[1], moved.version)
        continued = await self.store.sessions.list(
            SessionQuery(scope=self.scope, cursor=first.next_cursor)
        )
        self.assertEqual([item.key.session_id for item in continued.items], ["session", "unknown"])

    async def test_unsupported_existing_database_is_not_changed_to_wal(self) -> None:
        existing = Path(self.directory.name) / "foreign.db"
        with sqlite3.connect(existing) as database:
            database.execute("CREATE TABLE foreign_data(value TEXT)")
            before = database.execute("PRAGMA journal_mode").fetchone()[0]
        with self.assertRaises(SchemaVersionError):
            await SQLiteAgentStore.open(replace(self.config, path=existing))
        with sqlite3.connect(existing) as database:
            self.assertEqual(database.execute("PRAGMA journal_mode").fetchone()[0], before)
            self.assertEqual(database.execute("PRAGMA user_version").fetchone()[0], 0)

    def test_python310_lock_classification_does_not_require_errorcode_attribute(self) -> None:
        from khai.integrations.storage.sqlite import _sqlite_error

        self.assertTrue(_sqlite_error(sqlite3.OperationalError("database is locked")).info.retryable)
        self.assertTrue(
            _sqlite_error(sqlite3.OperationalError("database table is locked: records")).info.retryable
        )
        self.assertFalse(_sqlite_error(sqlite3.OperationalError("private file failed")).info.retryable)
