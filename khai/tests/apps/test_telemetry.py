# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retained SQLite telemetry exported through the gateway, with scoped explicit deletion."""

import asyncio
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.cli.main import main
from khai.apps.config.telemetry import TelemetrySettings
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.apps.gateway.telemetry import date_range
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.telemetry import TelemetryEvent
from khai.core.errors import ConflictError, ProviderError, ValidationError
from apps_support import make_config
from test_cli import serve


class TelemetryGatewayTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config = replace(make_config(Path(self.directory.name)), telemetry=TelemetrySettings())
        self.application = asyncio.run(ApplicationFactory(self.config).open())
        self.addCleanup(lambda: asyncio.run(self.application.close_resources()))
        self.store = self.application.telemetry_store
        self.client = TestClient(
            create_app(
                SessionService(self.application.sessions),
                telemetry=self.store,
                telemetry_scope=self.config.scope,
            ),
            base_url="http://127.0.0.1",
        )
        self.addCleanup(self.client.close)

    def append(self, event_id, occurred_at, scope=None):
        event = TelemetryEvent(
            event_id=event_id,
            occurred_at=occurred_at,
            scope=scope or self.config.scope,
            source_id="test-worker",
            component="worker",
            category="compute",
            event_name="job.completed",
            job_id=event_id,
            outcome="success",
            measurements={"duration_ms": 12.0, "ttft_ms": None},
        )
        asyncio.run(self.store.append((event,)))

    def test_old_records_are_retained_and_date_filter_uses_occurrence_not_arrival(self):
        self.append("ancient", "2010-01-01T01:00:00Z")
        self.append("outside", "2026-11-12T16:59:59Z")
        self.append("inside", "2026-11-12T17:00:00Z")
        self.append("end", "2026-11-13T17:00:00Z")
        self.append("another-user", "2026-11-13T01:00:00Z", AccessScope(user_id="other", workspace_id="ws"))
        page = self.client.get(
            "/v1/telemetry/events",
            params={
                "start": "2026-11-13",
                "end": "2026-11-13",
                "timezone": "Asia/Ho_Chi_Minh",
                "filters": json.dumps({"source_id": "test-worker"}),
            },
        ).json()
        self.assertEqual([row["event"]["event_id"] for row in page["records"]], ["inside"])
        old = self.client.get(
            "/v1/telemetry/events", params={"start": "2010-01-01", "end": "2010-01-01"}
        ).json()
        self.assertEqual(old["records"][0]["event"]["event_id"], "ancient")
        self.assertNotEqual(old["records"][0]["recorded_at"], old["records"][0]["event"]["occurred_at"])
        self.assertEqual(
            self.client.get("/v1/telemetry/status").json()["retention"], "until_explicit_deletion"
        )

    def test_delete_snapshot_cannot_delete_new_arrivals_or_session_state(self):
        session = self.client.post("/v1/sessions").json()["session_id"]
        self.append("first", "2026-01-01T01:00:00Z")
        snapshot = self.client.get("/v1/telemetry/events").json()["highwater"]
        self.append("later", "2026-01-01T02:00:00Z")
        request = {"confirm": True, "all": True, "highwater": snapshot}
        response = self.client.post("/v1/telemetry/delete", json=request)
        self.assertEqual(response.status_code, 200)
        records = self.client.get("/v1/telemetry/events").json()["records"]
        self.assertEqual([row["event"]["event_id"] for row in records], ["later"])
        self.assertEqual(self.client.get(f"/v1/sessions/{session}").status_code, 200)
        # An unacknowledged worker retry must not resurrect an explicitly deleted event.
        self.append("first", "2026-01-01T01:00:00Z")
        self.assertEqual(
            [
                row["event"]["event_id"]
                for row in self.client.get(
                    "/v1/telemetry/events", params={"filters": json.dumps({"source_id": "test-worker"})}
                ).json()["records"]
            ],
            ["later"],
        )

    def test_cli_exports_and_deletes_through_real_http_gateway(self):
        self.append("historical", "2010-01-01T00:00:00Z")
        app = create_app(
            SessionService(self.application.sessions), telemetry=self.store, telemetry_scope=self.config.scope
        )
        with serve(app) as port:
            env = {
                "HOME": self.directory.name,  # no published gateway address of the default workspace
                "KHAI_GATEWAY_PORT": str(port),
                "KHAI_ENV_FILE": str(Path(self.directory.name) / "none.env"),
            }
            for format in ("jsonl", "csv"):
                output = Path(self.directory.name) / ("export." + format)
                err = io.StringIO()
                code = main(
                    [
                        "telemetry",
                        "export",
                        "--from",
                        "2010-01-01",
                        "--to",
                        "2010-01-01",
                        "--format",
                        format,
                        "--output",
                        str(output),
                    ],
                    environment=env,
                    stdout=io.StringIO(),
                    stderr=err,
                )
                self.assertEqual(code, 0, err.getvalue())
                if format == "jsonl":
                    self.assertEqual(json.loads(output.read_text())["event"]["event_id"], "historical")
                else:
                    with output.open() as handle:
                        self.assertEqual(list(csv.DictReader(handle))[0]["event_id"], "historical")
            err = io.StringIO()
            code = main(
                ["telemetry", "delete", "--to", "2010-01-01", "--yes"],
                environment=env,
                stdout=io.StringIO(),
                stderr=err,
            )
            self.assertEqual(code, 0, err.getvalue())
            selected = asyncio.run(self.store.query(self.config.scope, end="2010-01-02T00:00:00Z"))
            self.assertEqual(selected.records, ())

    def test_endpoint_cleanup_failure_still_flushes_telemetry(self):
        class BrokenEndpoints:
            def close(self):
                raise RuntimeError("endpoint cleanup failed")

        self.append("last", "2026-01-01T00:00:00Z")
        broken = replace(self.application, storage_endpoints=BrokenEndpoints())
        with self.assertRaisesRegex(RuntimeError, "endpoint cleanup failed"):
            asyncio.run(broken.close_resources())
        self.assertTrue(self.store.health()["closed"])

    def test_unavailable_database_still_exposes_collection_health(self):
        class FailedStore:
            async def flush(self, **kwargs):
                raise ProviderError("telemetry_unavailable", "write failed")

            def health(self):
                return {"write_failures": 2, "complete": False}

        with TestClient(
            create_app(
                SessionService(self.application.sessions),
                telemetry=FailedStore(),
                telemetry_scope=self.config.scope,
            ),
            base_url="http://127.0.0.1",
        ) as client:
            response = client.get("/v1/telemetry/status")
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["persistence_available"])
            self.assertIsNone(response.json()["event_count"])

    def test_invalid_and_unconfirmed_deletion_is_rejected(self):
        for body in (
            {},
            {"confirm": True, "highwater": 0},
            {"confirm": True, "all": True, "highwater": True},
        ):
            self.assertEqual(self.client.post("/v1/telemetry/delete", json=body).status_code, 422)
        for params in (
            {"start": "wrong"},
            {"timezone": "fake/zone"},
            {"filters": '{"payload":"secret"}'},
            {"start": "2026-11-13T10:00:00"},
        ):
            self.assertEqual(self.client.get("/v1/telemetry/events", params=params).status_code, 422)

    def test_idle_gateway_has_no_periodic_resource_events(self):
        # A gateway can serve requests without constructing any host resource probe.
        with patch(
            "khai.integrations.telemetry.host_resources.HostResourceProbe.__init__",
            side_effect=AssertionError("Gateway must not construct a resource monitor"),
        ):
            application = asyncio.run(ApplicationFactory(self.config).open())
            try:
                with TestClient(create_app(
                    SessionService(application.sessions),
                    telemetry=application.telemetry_store,
                    telemetry_scope=self.config.scope,
                ), base_url="http://127.0.0.1") as client:
                    client.get("/v1/telemetry/status")
                    page = client.get("/v1/telemetry/events").json()
                self.assertFalse(any(row["event"]["category"] == "resource" for row in page["records"]))
            finally:
                asyncio.run(application.close_resources())

    def test_session_reads_and_writes_do_not_emit_state_store_noise(self):
        session_id = self.client.post("/v1/sessions").json()["session_id"]
        self.assertEqual(self.client.get(f"/v1/sessions/{session_id}").status_code, 200)
        # A conflicting write still fails normally, without emitting a low-level DB event.
        state = asyncio.run(self.application.sessions.restore(session_id))
        asyncio.run(self.application.store.sessions.save(state, expected_version=state.version))
        with self.assertRaises(ConflictError):
            asyncio.run(self.application.store.sessions.save(state, expected_version=state.version))
        events = [row["event"] for row in self.client.get("/v1/telemetry/events").json()["records"]]
        self.assertTrue(any(event["category"] == "session" for event in events))
        self.assertFalse(any(event["component"] == "state_store" for event in events))
        self.assertFalse(any(event["event_name"] in {"state.read", "state.write"} for event in events))

    def test_session_actions_emit_without_log_level_dependency(self):
        with patch("logging.Logger.isEnabledFor", return_value=False):
            self.client.post("/v1/sessions")
        page = self.client.get("/v1/telemetry/events").json()
        self.assertTrue(any(row["event"]["category"] == "session" for row in page["records"]))


class DateAndConfigTests(unittest.TestCase):
    def test_dst_calendar_day_is_not_assumed_24_hours(self):
        lower, upper = date_range("2026-03-08", "2026-03-08", "America/New_York")
        self.assertEqual(lower, "2026-03-08T05:00:00.000000Z")
        self.assertEqual(upper, "2026-03-09T04:00:00.000000Z")

    def test_telemetry_cannot_use_state_database(self):
        config = make_config(Path("/tmp/telemetry-config"))
        with self.assertRaises(ValidationError):
            replace(config, telemetry=TelemetrySettings(path=config.database.path))
        with self.assertRaises(ValidationError):
            TelemetrySettings.from_environment({"KHAI_TELEMETRY_QUEUE_CAPACITY": "nan"})


class FakeTelemetryClient:
    def __init__(self):
        self.calls = []
        self.deleted = None

    def close(self):
        pass

    def telemetry_events(self, **values):
        self.calls.append(values)
        sequence = 2 if values.get("after") else 1
        record = {
            "sequence": sequence,
            "recorded_at": "2026-11-13T01:00:00Z",
            "event": {
                "event_id": str(sequence),
                "occurred_at": "2026-11-13T00:00:00Z",
                "scope": {"user_id": "u", "workspace_id": "w"},
                "component": "worker",
                "event_name": "job.completed",
                "measurements": {"duration_ms": 4, "ttft_ms": None},
                "attributes": {},
            },
        }
        return {
            "api_version": 1,
            "highwater": 2,
            "records": [record],
            "next_cursor": 1 if sequence == 1 else None,
        }

    def telemetry_delete(self, selection):
        self.deleted = selection
        return {"deleted": 2}


class TelemetryCliTests(unittest.TestCase):
    def test_export_uses_stable_cursor_and_local_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "events.jsonl"
            client = FakeTelemetryClient()
            stdout, stderr = io.StringIO(), io.StringIO()
            code = main(
                [
                    "telemetry",
                    "export",
                    "--from",
                    "2026-11-13",
                    "--to",
                    "2026-11-13",
                    "--output",
                    str(output),
                ],
                environment={},
                client_factory=lambda settings: client,
                stdout=stdout,
                stderr=stderr,
            )
            self.assertEqual(code, 0, stderr.getvalue())
            self.assertEqual(
                [json.loads(line)["sequence"] for line in output.read_text().splitlines()], [1, 2]
            )
            self.assertEqual(client.calls[1]["highwater"], 2)
            self.assertEqual(client.calls[1]["after"], 1)
            self.assertIsNone(
                json.loads(output.read_text().splitlines()[0])["event"]["measurements"]["ttft_ms"]
            )

    def test_delete_requires_yes_and_selection(self):
        client = FakeTelemetryClient()
        code = main(
            ["telemetry", "delete", "--all"],
            environment={},
            client_factory=lambda settings: client,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        self.assertEqual(code, 1)
        self.assertIsNone(client.deleted)
        code = main(
            ["telemetry", "delete", "--all", "--yes"],
            environment={},
            client_factory=lambda settings: client,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        self.assertEqual(code, 0)
        self.assertEqual(client.deleted["highwater"], 2)
