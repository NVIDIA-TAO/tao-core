# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Production runner events survive central recording, persistence and export."""

import asyncio
import json

from khai.core.contracts.scope import AccessScope
from khai.core.cv.defaults import load
from khai.core.cv.vocab import EngineEvent, event_type
from khai.core.telemetry import TelemetryRecorder
from khai.harness.cv.runner.workspace import WorkspaceRunStore
from khai.integrations.telemetry.store import SQLiteTelemetryStore


def test_native_engine_enums_match_string_events_in_sqlite_export(tmp_path):
    async def exercise():
        scope = AccessScope(user_id="test-user", workspace_id="test-workspace")
        sink = await SQLiteTelemetryStore.open(tmp_path / "telemetry.sqlite")
        recorder = TelemetryRecorder(sink, scope)
        runs = WorkspaceRunStore(tmp_path / "workspace", defaults=load(), telemetry=recorder)
        run = runs.create({"status": "running", "steps": {}})
        try:
            with recorder.bind(plan_id="plan-test", project_id="project-test", request_id="request-test"):
                for event in EngineEvent:
                    runs.save(run, {"event": event, "step": "first"})
                    runs.save(run, {"event": event.value, "step": "first"})
            await sink.flush()
            page = await sink.query(scope, filters={"run_id": run["id"]})
            exported = json.loads(json.dumps([record.to_dict() for record in page.records]))
            assert len(exported) == len(EngineEvent) * 2
            assert len(runs.events(run["id"])) == len(exported)
            assert recorder.failed_events == 0
            assert sink.health()["rejected_events"] == 0
            for sequence, record in enumerate(exported, 1):
                event = record["event"]
                expected = event_type(list(EngineEvent)[(sequence - 1) // 2])
                assert event["event_name"] == "deft.run_event"
                assert event["attributes"] == {"event_type": expected, "step_id": "first"}
                assert event["event_id"] == f"deft:{run['id']}:{sequence}"
                assert event["measurements"]["sequence"] == sequence
                assert event["plan_id"] == "plan-test"
                assert event["project_id"] == "project-test"
                assert event["request_id"] == "request-test"
            recorder.record(
                "invalid.control",
                component="test",
                category="test",
                attributes={"event_type": {"private_payload": "not-a-label"}},
            )
            await sink.flush()
            assert recorder.failed_events == 1
            assert sink.health()["rejected_events"] == 1
            assert len((await sink.query(scope)).records) == len(exported)
        finally:
            await sink.close()

    asyncio.run(exercise())
