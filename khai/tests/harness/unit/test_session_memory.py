# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit memory hooks preserve ownership and never ingest conversation implicitly."""

import asyncio
import unittest
from dataclasses import replace

from test_sessions import FakeExchanges, FakeInvocations, FakeRequests, FakeSessions

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.memory import MemoryItem, MemoryQuery, MemoryRecord, MemoryRef
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.retrieval import RetrievalProvenance
from khai.core.contracts.scope import AccessScope
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    ProviderError,
    ValidationError,
)
from khai.harness.sessions import SessionBinding, SessionLifecycle, SessionStores


class FakeMemory:
    def __init__(self) -> None:
        self.records: dict[MemoryRef, MemoryRecord] = {}
        self.remembered: list[MemoryRecord] = []
        self.recalled: list[MemoryQuery] = []
        self.recall_result = None
        self.remember_result = None
        self.failure: BaseException | None = None

    async def remember(self, record: MemoryRecord) -> MemoryRef:
        self.remembered.append(record)
        if self.failure is not None:
            raise self.failure
        stored = self.records.get(record.ref)
        if stored is not None and stored != record:
            raise ConflictError("memory_changed", "Memory version already has different content")
        self.records[record.ref] = record
        return self.remember_result if self.remember_result is not None else record.ref

    async def recall(self, query: MemoryQuery) -> tuple[MemoryItem, ...]:
        self.recalled.append(query)
        if self.failure is not None:
            raise self.failure
        if self.recall_result is not None:
            return self.recall_result
        matches = tuple(
            MemoryItem(record=record)
            for record in self.records.values()
            if query.accepts(MemoryItem(record=record))
        )
        return matches[: query.limit]


class SessionMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.scope = AccessScope(user_id="user", workspace_id="workspace")
        self.gateway = AgentRef(name="intake", version="1")
        self.sessions = FakeSessions()
        self.requests = FakeRequests()
        self.memory = FakeMemory()
        self.stores = SessionStores(
            sessions=self.sessions,
            requests=self.requests,
            invocations=FakeInvocations(),
            exchanges=FakeExchanges(),
            memory=self.memory,
        )
        self.binding = SessionBinding(scope=self.scope, gateway=self.gateway)
        self.lifecycle = SessionLifecycle(self.stores, self.binding)
        self.session = await self.lifecycle.create("conversation")
        self.key = self.session.key
        self.record = MemoryRecord(
            ref=MemoryRef(memory_id="preference", session=self.key, version="1"),
            content="Reviewed preference: local execution.",
            provenance=RetrievalProvenance(
                source_id="reviewed-source", source_version="1", source_sha256="a" * 64
            ),
        )
        self.query = MemoryQuery(session=self.key, text="execution")

    async def test_memory_remains_optional_and_no_session_operation_ingests_implicitly(self) -> None:
        lifecycle = SessionLifecycle(replace(self.stores, memory=None), self.binding)
        self.assertEqual(await lifecycle.restore(self.key.session_id), self.session)
        await self.lifecycle.accept(
            UserRequest(request_id="r1", task_id="task", session=self.key, text="My private user prompt")
        )
        self.assertEqual(self.memory.remembered, [])
        self.assertEqual(self.memory.recalled, [])
        with self.assertRaises(CapabilityError):
            await lifecycle.remember(self.record)
        with self.assertRaises(CapabilityError):
            await lifecycle.recall(self.query)

    async def test_explicit_remember_recall_preserves_the_reviewed_record_and_session(self) -> None:
        self.assertEqual(await self.lifecycle.remember(self.record), self.record.ref)
        self.assertEqual(await self.lifecycle.remember(self.record), self.record.ref)
        self.assertEqual(await self.lifecycle.recall(self.query), (MemoryItem(record=self.record),))
        self.assertEqual(await self.lifecycle.restore(self.key.session_id), self.session)
        self.assertEqual(self.memory.remembered, [self.record, self.record])
        self.assertEqual(self.memory.recalled, [self.query])

    async def test_empty_recall_does_not_invent_or_persist_memory(self) -> None:
        self.assertEqual(await self.lifecycle.recall(self.query), ())
        self.assertEqual(self.memory.records, {})
        self.assertEqual(await self.lifecycle.restore(self.key.session_id), self.session)

    async def test_provider_and_policy_bindings_are_explicit_and_strict(self) -> None:
        with self.assertRaises(ValidationError):
            replace(self.stores, memory=object())
        for flag in (1, 0, "true", None):
            with self.assertRaises(ValidationError):
                replace(self.binding, allow_cross_session_memory=flag)
        with self.assertRaises(ValidationError):
            replace(self.binding, scope="user")

    async def test_remember_requires_existing_scoped_source_session(self) -> None:
        missing = replace(
            self.record, ref=replace(self.record.ref, session=replace(self.key, session_id="missing"))
        )
        foreign = replace(
            self.record,
            ref=replace(
                self.record.ref, session=replace(self.key, scope=replace(self.scope, user_id="other"))
            ),
        )
        for record, error in ((missing, NotFoundError), (foreign, CapabilityError)):
            with self.assertRaises(error):
                await self.lifecycle.remember(record)
        self.assertEqual(self.memory.remembered, [])

    async def test_recall_requires_existing_scoped_target_session(self) -> None:
        missing = replace(self.query, session=replace(self.key, session_id="missing"))
        foreign = replace(
            self.query, session=replace(self.key, scope=replace(self.scope, user_id="other"))
        )
        for query, error in ((missing, NotFoundError), (foreign, CapabilityError)):
            with self.assertRaises(error):
                await self.lifecycle.recall(query)
        self.assertEqual(self.memory.recalled, [])

    async def test_remember_accepts_historical_source_without_rebinding_its_gateway(self) -> None:
        self.sessions.rows[self.key] = replace(
            self.session, gateway_agent=replace(self.gateway, version="2")
        )
        self.assertEqual(await self.lifecycle.remember(self.record), self.record.ref)
        self.assertEqual(self.sessions.rows[self.key].gateway_agent.version, "2")
        with self.assertRaises(CapabilityError):
            await self.lifecycle.restore(self.key.session_id)

    async def test_remember_provider_must_return_the_exact_typed_reference(self) -> None:
        for result in ("reference", replace(self.record.ref, memory_id="other")):
            self.memory.remember_result = result
            with self.assertRaises(ProviderError):
                await self.lifecycle.remember(self.record)

    async def test_changed_version_retry_propagates_the_provider_conflict(self) -> None:
        await self.lifecycle.remember(self.record)
        changed = replace(self.record, content="Changed without a new version")
        with self.assertRaises(ConflictError):
            await self.lifecycle.remember(changed)
        self.assertEqual(self.memory.remembered[-1], changed)
        self.assertEqual(self.memory.records[self.record.ref], self.record)

    async def test_cross_session_recall_requires_trusted_policy_before_provider_call(self) -> None:
        with self.assertRaises(CapabilityError):
            await self.lifecycle.recall(replace(self.query, include_cross_session=True))
        self.assertEqual(self.memory.recalled, [])

    async def test_cross_session_memory_requires_query_opt_in_and_source_sharing_flag(self) -> None:
        target = await self.lifecycle.create("target")
        allowed = SessionLifecycle(self.stores, replace(self.binding, allow_cross_session_memory=True))
        item = MemoryItem(record=replace(self.record, shared_across_sessions=True))
        self.memory.recall_result = (item,)
        query = replace(self.query, session=target.key)
        with self.assertRaises(CapabilityError):
            await allowed.recall(query)
        query = replace(query, include_cross_session=True)
        self.assertEqual(await allowed.recall(query), (item,))
        self.memory.recall_result = (MemoryItem(record=self.record),)
        with self.assertRaises(CapabilityError):
            await allowed.recall(query)

    async def test_cross_session_results_never_cross_user_or_workspace_scope(self) -> None:
        allowed = SessionLifecycle(self.stores, replace(self.binding, allow_cross_session_memory=True))
        query = replace(self.query, include_cross_session=True)
        for scope in (replace(self.scope, user_id="other"), replace(self.scope, workspace_id="other")):
            record = replace(
                self.record,
                shared_across_sessions=True,
                ref=replace(self.record.ref, session=replace(self.key, scope=scope)),
            )
            self.memory.recall_result = (MemoryItem(record=record),)
            with self.assertRaises(CapabilityError):
                await allowed.recall(query)

    async def test_deleted_origin_is_rejected_but_older_gateway_source_remains_readable(self) -> None:
        target = await self.lifecycle.create("target")
        allowed = SessionLifecycle(self.stores, replace(self.binding, allow_cross_session_memory=True))
        self.memory.recall_result = (
            MemoryItem(record=replace(self.record, shared_across_sessions=True)),
        )
        query = replace(self.query, session=target.key, include_cross_session=True)
        del self.sessions.rows[self.key]
        with self.assertRaises(NotFoundError):
            await allowed.recall(query)
        self.sessions.rows[self.key] = replace(
            self.session, gateway_agent=replace(self.gateway, version="2")
        )
        self.assertEqual(await allowed.recall(query), self.memory.recall_result)
        self.assertEqual(self.sessions.rows[self.key].gateway_agent.version, "2")

    async def test_provider_result_types_bounds_and_duplicate_references_are_checked(self) -> None:
        item = MemoryItem(record=self.record)
        other = MemoryItem(record=replace(self.record, ref=replace(self.record.ref, memory_id="other")))
        for result in ([item], (object(),), (item, item), (item, other)):
            self.memory.recall_result = result
            with self.assertRaises(ProviderError):
                await self.lifecycle.recall(
                    replace(self.query, limit=1 if result == (item, other) else 5)
                )

    async def test_provider_results_preserve_requested_kind_and_source_version_filters(self) -> None:
        self.memory.recall_result = (MemoryItem(record=self.record),)
        for query in (
            replace(self.query, kinds=("preference",)),
            replace(self.query, source_versions=("unknown-version",)),
        ):
            with self.assertRaises(CapabilityError):
                await self.lifecycle.recall(query)

    async def test_provider_failures_and_cancellation_propagate_without_retry(self) -> None:
        for error in (
            ProviderError("unavailable", "Memory provider unavailable"),
            asyncio.CancelledError(),
        ):
            self.memory.failure = error
            before = (len(self.memory.remembered), len(self.memory.recalled))
            with self.assertRaises(type(error)):
                await self.lifecycle.remember(self.record)
            with self.assertRaises(type(error)):
                await self.lifecycle.recall(self.query)
            self.assertEqual(
                (len(self.memory.remembered), len(self.memory.recalled)), (before[0] + 1, before[1] + 1)
            )
            self.assertEqual(await self.lifecycle.restore(self.key.session_id), self.session)

    async def test_invalid_public_api_values_fail_before_provider_access(self) -> None:
        with self.assertRaises(ValidationError):
            await self.lifecycle.remember("untyped")
        with self.assertRaises(ValidationError):
            await self.lifecycle.recall("untyped")
        self.assertEqual(self.memory.remembered, [])
        self.assertEqual(self.memory.recalled, [])
