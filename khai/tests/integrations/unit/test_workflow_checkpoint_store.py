# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Workflow checkpoints through the same SQLite store used for script provenance."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.scope import AccessScope, SessionKey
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

REQUEST = "model-gear_01"


def checkpoint(revision=1):
    return {"version": 1, "request_id": REQUEST, "revision": revision, "steps": [{"status": "pending"}]}


class WorkflowCheckpointTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_restart_roundtrip_and_private_state(self):
        self.assertIsNone(await self.history.get_workflow(self.key, REQUEST))
        first = checkpoint()
        await self.history.save_workflow(self.key, REQUEST, 0, first)
        first["steps"].clear()
        reopened = (await SQLiteAgentStore.open(self.config)).provenance
        recovered = await reopened.get_workflow(self.key, REQUEST)
        self.assertEqual(recovered, checkpoint())
        recovered["steps"][0]["status"] = "done"
        self.assertEqual(await self.history.get_workflow(self.key, REQUEST), checkpoint())
        recovered["revision"] = 2
        await reopened.save_workflow(self.key, REQUEST, 1, recovered)
        self.assertEqual(await self.history.get_workflow(self.key, REQUEST), recovered)
        self.assertEqual(await self.history.list(self.key, 1, None), ((), None))
        session = await self.store.sessions.load(self.key)
        self.assertEqual((session.version, session.transcript), (1, ()))

    async def test_only_one_writer_can_claim_each_transition(self):
        other = (await SQLiteAgentStore.open(self.config)).provenance
        for expected in (0, 1):
            states = [dict(checkpoint(expected + 1), writer=index) for index in range(2)]
            claims = await asyncio.gather(
                self.history.save_workflow(self.key, REQUEST, expected, states[0]),
                other.save_workflow(self.key, REQUEST, expected, states[1]),
                return_exceptions=True,
            )
            self.assertEqual(claims.count(None), 1)
            winner = claims.index(None)
            self.assertIsInstance(claims[1 - winner], ConflictError)
            self.assertEqual(claims[1 - winner].code, "workflow_conflict")
            self.assertEqual(await other.get_workflow(self.key, REQUEST), states[winner])
            with self.assertRaises(ConflictError):
                await self.history.save_workflow(self.key, REQUEST, expected, states[winner])

    async def test_session_scope_gateway_and_retention(self):
        await self.history.save_workflow(self.key, REQUEST, 0, checkpoint())
        second = replace(self.key, session_id="other")
        with self.assertRaises(NotFoundError):
            await self.history.save_workflow(second, REQUEST, 0, checkpoint())
        await self.store.sessions.save(SessionState(key=second, gateway_agent=self.config.gateway), 0)
        self.assertIsNone(await self.history.get_workflow(second, REQUEST))
        self.assertIsNone(await self.history.get_workflow(self.key, "other"))
        foreign = replace(self.key, scope=replace(self.config.scope, workspace_id="other"))
        gateway = replace(self.config.gateway, version="2")
        changed = await SQLiteAgentStore.open(replace(self.config, gateway=gateway))
        for history, key in ((self.history, foreign), (changed.provenance, self.key)):
            with self.assertRaises(CapabilityError):
                await history.get_workflow(key, REQUEST)
            with self.assertRaises(CapabilityError):
                await history.save_workflow(key, REQUEST, 1, checkpoint(2))
        await self.store.sessions.delete(self.key, 1)
        await self.store.sessions.save(SessionState(key=self.key, gateway_agent=self.config.gateway), 0)
        self.assertIsNone(await self.history.get_workflow(self.key, REQUEST))

    async def test_invalid_envelope_does_not_reserve_an_attempt(self):
        for request in ("", "step\n", "a" * 65, "a/b", 1):
            with self.subTest(request=request), self.assertRaises(ValidationError):
                await self.history.get_workflow(self.key, request)
            with self.subTest(request=request), self.assertRaises(ValidationError):
                await self.history.save_workflow(self.key, request, 0, dict(checkpoint(), request_id=request))
        for expected, state in (
            (False, checkpoint()), (-1, checkpoint(0)), (0, {}), (0, None),
            (0, checkpoint(True)), (0, checkpoint(2)), (0, dict(checkpoint(), request_id="other")),
            (0, dict(checkpoint(), version=2)), (0, dict(checkpoint(), version=True)),
            (0, dict(checkpoint(), output=float("nan"))), (0, dict(checkpoint(), output={1: 2})),
        ):
            with self.subTest(expected=expected, state=state), self.assertRaises(ValidationError):
                await self.history.save_workflow(self.key, REQUEST, expected, state)
        self.assertIsNone(await self.history.get_workflow(self.key, REQUEST))
        with self.assertRaises(ConflictError):
            await self.history.save_workflow(self.key, REQUEST, 1, checkpoint(2))

    async def test_damaged_or_newer_state_cannot_be_reclaimed(self):
        await self.history.save_workflow(self.key, REQUEST, 0, checkpoint())
        for state, error in (
            (None, ProviderError), (dict(checkpoint(), request_id="other"), ProviderError),
            (checkpoint(False), ProviderError), (checkpoint(-1), ProviderError),
            (dict(checkpoint(), version=2), SchemaVersionError),
        ):
            with closing(sqlite3.connect(self.config.path)) as db, db:
                db.execute(
                    "UPDATE records SET payload=? WHERE kind='workflow_checkpoint'",
                    (json.dumps(state, sort_keys=True, separators=(",", ":")),),
                )
            with self.subTest(state=state), self.assertRaises(error):
                await self.history.get_workflow(self.key, REQUEST)
            with self.subTest(state=state), self.assertRaises(error):
                await self.history.save_workflow(self.key, REQUEST, 0, checkpoint())
