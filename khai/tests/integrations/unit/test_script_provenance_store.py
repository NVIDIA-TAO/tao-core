# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private script intents, terminal outcomes and history through a real SQLite store."""

import asyncio
import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.script_provenance import MAX_PATCH_BYTES, ScriptRecord
from khai.core.contracts.sessions import SessionState
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    NotFoundError,
    ProviderError,
    SchemaVersionError,
    ValidationError,
)
from khai.integrations.storage.sqlite import SQLiteAgentStore, SQLiteStoreConfig


def intent(index: int) -> ScriptRecord:
    return ScriptRecord(record_id=f"{index:020d}-{'a' * 32}", state="pending", request={})


class ScriptProvenanceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = SQLiteStoreConfig(
            path=Path(directory.name) / "agent.sqlite3",
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            gateway=AgentRef(name="intake", version="1"),
            busy_timeout_seconds=2,
        )
        self.store = await SQLiteAgentStore.open(self.config)
        self.key = SessionKey(scope=self.config.scope, session_id="session")
        await self.store.sessions.save(SessionState(key=self.key, gateway_agent=self.config.gateway), 0)
        self.history = self.store.provenance

    async def test_process_start_survives_restart_and_racing_or_conflicting_retries(self):
        other = await SQLiteAgentStore.open(self.config)
        request, action = "a" * 64, "b" * 64
        first, second = await asyncio.gather(
            self.store.provenance.reserve_process(self.key, request, action, intent(1)),
            other.provenance.reserve_process(self.key, request, action, intent(2)),
        )
        self.assertEqual(sum(record is None for record in (first, second)), 1)
        pending = first or second
        self.assertEqual(await other.provenance.list(self.key, 10, None), ((pending,), None))
        with self.assertRaises(ConflictError):
            await other.provenance.reserve_process(self.key, request, "c" * 64, intent(3))
        done = replace(pending, state="succeeded", result={"exit_code": 0})
        await other.provenance.finish(self.key, done)
        reopened = await SQLiteAgentStore.open(self.config)
        recovered = await reopened.provenance.reserve_process(self.key, request, action, intent(4))
        self.assertEqual(recovered, done)
        for _ in range(2):
            await reopened.provenance.reserve_process(self.key, "d" * 64, action, None)
        with self.assertRaises(ConflictError):
            await reopened.provenance.reserve_process(self.key, "d" * 64, action, intent(5))

    async def test_restart_preserves_pending_and_completed_calls_outside_public_chat(self):
        pending = intent(1)
        done = replace(pending, state="succeeded", result={"exit_code": 0})
        await self.history.start(self.key, pending)
        restarted = await SQLiteAgentStore.open(self.config)
        self.assertEqual(await restarted.provenance.list(self.key, 1, None), ((pending,), None))
        with self.assertRaises(ConflictError):
            await restarted.provenance.start(self.key, pending)
        await restarted.provenance.finish(self.key, done)
        await self.history.finish(self.key, done)
        self.assertEqual(await self.history.list(self.key, 1, None), ((done,), None))
        state = await self.store.sessions.load(self.key)
        self.assertEqual((state.transcript, state.version), ((), 1))

    async def test_rejects_missing_or_changed_intent_and_terminal_overwrite(self):
        pending = intent(1)
        done = replace(pending, state="succeeded", result={"exit_code": 0})
        with self.assertRaises(ValidationError):
            await self.history.start(self.key, done)
        with self.assertRaises(NotFoundError):
            await self.history.finish(self.key, done)
        await self.history.start(self.key, pending)
        with self.assertRaises(ValidationError):
            await self.history.finish(self.key, pending)
        with self.assertRaises(ConflictError):
            await self.history.finish(self.key, replace(done, request={"timeout_seconds": 60}))
        self.assertEqual(await self.history.list(self.key, 1, None), ((pending,), None))
        await self.history.finish(self.key, done)
        with self.assertRaises(ConflictError):
            await self.history.finish(self.key, replace(done, state="failed", result={"exit_code": 1}))
        with self.assertRaises(ConflictError):
            await self.history.finish(self.key, replace(done, result={"exit_code": False}))
        with self.assertRaises(ConflictError):
            await self.history.start(self.key, pending)
        self.assertEqual(await self.history.list(self.key, 1, None), ((done,), None))

    async def test_two_writers_can_only_reserve_one_launch_and_one_outcome(self):
        record = intent(1)
        other = await SQLiteAgentStore.open(self.config)
        results = await asyncio.gather(
            self.history.start(self.key, record),
            other.provenance.start(self.key, record),
            return_exceptions=True,
        )
        self.assertEqual(results.count(None), 1)
        self.assertEqual(sum(isinstance(result, ConflictError) for result in results), 1)
        self.assertEqual(await self.history.list(self.key, 2, None), ((record,), None))
        outcomes = (
            replace(record, state="succeeded", result={"exit_code": 0}),
            replace(record, state="failed", result={"exit_code": 1}),
        )
        results = await asyncio.gather(
            self.history.finish(self.key, outcomes[0]),
            other.provenance.finish(self.key, outcomes[1]),
            return_exceptions=True,
        )
        self.assertEqual(results.count(None), 1)
        self.assertEqual(sum(isinstance(result, ConflictError) for result in results), 1)
        self.assertEqual(await self.history.list(self.key, 2, None), ((outcomes[results.index(None)],), None))

    async def test_exclusive_cursor_is_stable_when_newer_calls_arrive(self):
        self.assertEqual(await self.history.list(self.key, 200, None), ((), None))
        for index in (2, 1, 4, 3):
            await self.history.start(self.key, intent(index))
        page, cursor = await self.history.list(self.key, 2, None)
        self.assertEqual(page, (intent(4), intent(3)))
        self.assertEqual(cursor, intent(3).record_id)
        await self.history.start(self.key, intent(5))
        self.assertEqual(await self.history.list(self.key, 2, cursor), ((intent(2), intent(1)), None))
        for limit, before in ((0, None), (201, None), (True, None), (5, ""), (5, "../x")):
            with self.subTest(limit=limit, before=before), self.assertRaises(ValidationError):
                await self.history.list(self.key, limit, before)

    async def test_session_and_scope_isolation(self):
        pending = intent(1)
        await self.history.start(self.key, pending)
        second = replace(self.key, session_id="other")
        with self.assertRaises(NotFoundError):
            await self.history.start(second, pending)
        await self.store.sessions.save(SessionState(key=second, gateway_agent=self.config.gateway), 0)
        self.assertEqual(await self.history.list(second, 1, None), ((), None))
        with self.assertRaises(NotFoundError):
            await self.history.finish(second, replace(pending, state="succeeded", result={"exit_code": 0}))
        await self.history.start(second, pending)
        foreign = replace(self.key, scope=replace(self.config.scope, user_id="foreign"))
        with self.assertRaises(CapabilityError):
            await self.history.list(foreign, 1, None)
        with self.assertRaises(CapabilityError):
            await self.history.start(foreign, pending)
        await self.store.sessions.delete(second, 1)
        await self.store.sessions.save(SessionState(key=second, gateway_agent=self.config.gateway), 0)
        self.assertEqual(await self.history.list(second, 1, None), ((), None))
        self.assertEqual(await self.history.list(self.key, 1, None), ((pending,), None))

    async def test_patch_is_private_scoped_and_retained_with_the_record_only(self):
        record = replace(intent(1), request={"tool": "workspace_diff"})
        patch = "+private ✓\n"
        result = {"patch_sha256": hashlib.sha256(patch.encode()).hexdigest()}
        done = replace(record, state="succeeded", result=result)
        await self.history.start(self.key, record)
        self.assertEqual(await self.history.get(self.key, record.record_id), record)
        self.assertIsNone(await self.history.load_patch(self.key, record.record_id))
        await self.history.finish(self.key, done, patch=patch)
        history = (await SQLiteAgentStore.open(self.config)).provenance
        await history.finish(self.key, done, patch=patch)
        self.assertEqual(await history.get(self.key, record.record_id), done)
        self.assertEqual(await history.list(self.key, 1, None), ((done,), None))
        self.assertEqual(await history.load_patch(self.key, record.record_id), patch)
        other = replace(self.key, session_id="other")
        await self.store.sessions.save(SessionState(key=other, gateway_agent=self.config.gateway), 0)
        foreign = replace(self.key, scope=replace(self.config.scope, user_id="foreign"))
        for read in (history.get, history.load_patch):
            self.assertIsNone(await read(other, record.record_id))
            with self.assertRaises(CapabilityError):
                await read(foreign, record.record_id)
            with self.assertRaises(ValidationError):
                await read(self.key, "bad")
        await self.store.sessions.delete(self.key, 1)
        with self.assertRaises(NotFoundError):
            await history.load_patch(self.key, record.record_id)
        with closing(sqlite3.connect(self.config.path)) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM records WHERE kind='workspace_diff'").fetchone())

    async def test_export_requires_exact_patch_and_rolls_back_both_rows(self):
        record = replace(intent(1), request={"tool": "workspace_diff"})
        await self.history.start(self.key, record)
        done = replace(record, state="succeeded", result={"patch_sha256": hashlib.sha256(b"").hexdigest()})
        for patch in (None, "other", "\udc80"):
            with self.assertRaises(ValidationError):
                await self.history.finish(self.key, done, patch=patch)
        for patch in ("\x00", "é" * (MAX_PATCH_BYTES // 2 + 1)):
            invalid = replace(done, result={"patch_sha256": hashlib.sha256(patch.encode()).hexdigest()})
            with self.assertRaises(ValidationError):
                await self.history.finish(self.key, invalid, patch=patch)
        with self.assertRaises(ValidationError):
            await self.history.finish(self.key, replace(done, state="failed"), patch="")
        with closing(sqlite3.connect(self.config.path)) as db, db:
            db.execute("CREATE TRIGGER abort_finish BEFORE UPDATE ON records "
                       "WHEN NEW.kind='script_provenance' BEGIN SELECT RAISE(ABORT,'fault'); END")
        with self.assertRaises(ConflictError):
            await self.history.finish(self.key, done, patch="")
        self.assertEqual(await self.history.get(self.key, record.record_id), record)
        with closing(sqlite3.connect(self.config.path)) as db, db:
            self.assertIsNone(db.execute("SELECT 1 FROM records WHERE kind='workspace_diff'").fetchone())
            db.execute("DROP TRIGGER abort_finish")
        await self.history.finish(self.key, done, patch="")
        self.assertEqual(await self.history.load_patch(self.key, record.record_id), "")
        for payload, error in [
            ('{"version":1,"patch":"changed"}', ProviderError),
            ('{"version":2,"patch":""}', SchemaVersionError),
        ]:
            with closing(sqlite3.connect(self.config.path)) as db, db:
                db.execute("UPDATE records SET payload=? WHERE kind='workspace_diff'", (payload,))
            with self.assertRaises(error):
                await self.history.load_patch(self.key, record.record_id)

    async def test_rejects_inconsistent_stored_identity(self):
        await self.history.start(self.key, intent(1))
        with closing(sqlite3.connect(self.config.path)) as db, db:
            db.execute(
                "UPDATE records SET identifier=? WHERE kind='script_provenance'", (intent(2).record_id,)
            )
        with self.assertRaises(ProviderError):
            await self.history.list(self.key, 1, None)
        with self.assertRaises(ProviderError):
            await self.history.get(self.key, intent(2).record_id)
