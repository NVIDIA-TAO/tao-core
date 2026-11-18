# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Filtered report snapshots preserve evidence without overcounting cumulative telemetry."""

import io
import json
import sqlite3
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from khai.apps.cli.client import GatewayError
from khai.apps.telemetry.snapshot import GROUP_LIMIT, ReportSnapshot

SELECTION = {"start": "2026-11-01", "end": "2026-11-17", "timezone": "UTC", "filters": {}}


def record(sequence, name="llm.call", *, measurements=None, attributes=None, **fields):
    return {
        "schema_version": 1,
        "sequence": sequence,
        "recorded_at": "2026-11-17T00:00:00Z",
        "event": {
            "schema_version": 1,
            "event_id": f"event-{sequence}",
            "occurred_at": "2026-11-17T00:00:00Z",
            "scope": {"schema_version": 1, "user_id": "u", "workspace_id": "w"},
            "source_id": "worker-a",
            "component": "model_provider",
            "category": "llm",
            "event_name": name,
            "outcome": "success",
            "measurements": measurements or {},
            "attributes": attributes or {},
            **fields,
        },
    }


def page(records, *, highwater=None, cursor=None):
    return {
        "api_version": 1,
        "records": records,
        "highwater": highwater
        if highwater is not None
        else max((row["sequence"] for row in records), default=0),
        "next_cursor": cursor,
        "range": {
            "start": "2026-11-01T00:00:00Z",
            "end_exclusive": "2026-11-18T00:00:00Z",
            "timezone": "UTC",
        },
    }


class Client:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.calls = []

    def telemetry_events(self, **kwargs):
        self.calls.append(kwargs)
        result = next(self.pages)
        if isinstance(result, Exception):
            raise result
        return result


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_streamed_json_keeps_all_fields_dates_and_nulls_from_fixed_selection(self):
        first = record(3, measurements={"input_tokens": 8, "output_tokens": 2})
        second = record(9, measurements={"input_tokens": 0, "output_tokens": None})
        second["event"]["future_field"] = {"nested": [None, "é", "</script>"]}
        client = Client([page([first], highwater=12, cursor=3), page([second], highwater=12)])
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(client, SELECTION)
            exported = io.StringIO()
            snapshot.write_json(exported)
            data = json.loads(exported.getvalue())
            self.assertEqual(data["records"], [first, second])
            self.assertEqual(data["highwater"], 12)
            self.assertEqual(data["record_count"], 2)
            self.assertEqual(data["selection"], SELECTION)
            self.assertEqual(data["coverage"], "selected_records_only")
            self.assertEqual(data["schema_version"], 1)
            self.assertTrue(data["generated_at"].endswith("Z"))
            self.assertEqual(client.calls[1]["after"], 3)
            self.assertEqual(client.calls[1]["highwater"], 12)
            self.assertEqual(client.calls[1]["limit"], 500)
            with self.assertRaises(RuntimeError):
                snapshot.capture(client, SELECTION)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_llm_totals_do_not_add_turn_aggregation_or_invent_missing_usage(self):
        rows = [
            record(1, measurements={"input_tokens": 10, "output_tokens": 3}, attributes={"model": "a"}),
            record(2, measurements={"input_tokens": None, "output_tokens": 0}, attributes={"model": "b"}),
            record(3, "turn.completed", measurements={"input_tokens": 10, "output_tokens": 3}),
        ]
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page(rows)]), SELECTION)
            llm = snapshot.summary["llm"]
            self.assertEqual(llm["call_count"], 2)
            self.assertIsNone(llm["input_tokens"])
            self.assertEqual(llm["known_input_tokens"], 10)
            self.assertEqual(llm["calls_missing_input_tokens"], 1)
            self.assertEqual(llm["output_tokens"], 3)
            self.assertEqual(snapshot.summary["turns"]["count"], 1)
            self.assertEqual(llm["model_counts"], [{"name": "a", "count": 1}, {"name": "b", "count": 1}])

    def test_no_calls_does_not_claim_measured_zero_tokens(self):
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page([])]), SELECTION)
            self.assertEqual(snapshot.summary["event_count"], 0)
            self.assertIsNone(snapshot.summary["llm"]["input_tokens"])
            self.assertIsNone(snapshot.summary["execution"]["gpu_execution_seconds"])
            self.assertEqual(snapshot.summary["observed_range"], {"start": None, "end": None})
            self.assertEqual(list(snapshot.records()), [])
            output = io.StringIO()
            snapshot.write_json(output)
            self.assertEqual(json.loads(output.getvalue())["records"], [])

    def test_latest_execution_version_prevents_cumulative_and_delayed_event_double_counting(self):
        def project(sequence, version, seconds, **kwargs):
            return record(
                sequence,
                "compute.project.snapshot",
                category="compute",
                plan_id="plan",
                project_id="project",
                attributes={"target_id": "target", "state": "running"},
                measurements={"state_version": version, "gpu_execution_seconds": seconds},
                **kwargs,
            )

        rows = [project(1, 1, 10), project(2, 3, 30), project(3, 2, 20)]
        other_target = project(4, 1, 4)
        other_target["event"]["attributes"]["target_id"] = "other-target"
        other_scope = project(5, 1, 5, scope={"user_id": "other-user", "workspace_id": "w"})
        rows.extend([other_target, other_scope])
        job = record(
            6,
            "compute.job.snapshot",
            category="compute",
            plan_id="plan",
            project_id="project",
            run_id="run",
            job_id="job",
            measurements={"state_version": 1},
            attributes={"target_id": "target", "state": "running"},
        )
        rows.append(job)
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page(rows)]), SELECTION)
            execution = snapshot.summary["execution"]
            self.assertEqual(execution["project_count"], 3)
            self.assertEqual(execution["job_count"], 1)
            self.assertEqual(execution["gpu_execution_seconds"], 39)
            self.assertEqual(
                {row["sequence"] for row in snapshot.latest_records("compute.project.snapshot")}, {2, 4, 5}
            )
            self.assertEqual(list(snapshot.latest_records("compute.job.snapshot")), [job])
            self.assertEqual(len(list(snapshot.records())), 6)

    def test_uncertain_project_accounting_stays_unavailable(self):
        row = record(
            1,
            "compute.project.snapshot",
            plan_id="p",
            project_id="p1",
            attributes={"target_id": "t", "accounting_uncertain": True},
            measurements={"state_version": 1, "gpu_execution_seconds": 10},
        )
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page([row])]), SELECTION)
            execution = snapshot.summary["execution"]
            self.assertIsNone(execution["gpu_execution_seconds"])
            self.assertEqual(execution["known_gpu_execution_seconds"], 10)
            self.assertEqual(execution["accounting_uncertain_projects"], 1)

    def test_raw_unversioned_execution_does_not_become_latest_state(self):
        row = record(
            1,
            "compute.project.snapshot",
            plan_id="p",
            project_id="p1",
            measurements={"gpu_execution_seconds": 12},
        )
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page([row])]), SELECTION)
            self.assertEqual(snapshot.summary["execution"]["project_count"], 0)
            self.assertEqual(list(snapshot.records()), [row])

    def test_fault_counts_distinguish_unknown_cancellation_and_failure(self):
        rows = [
            record(1, outcome="unknown"),
            record(2, outcome="cancelled"),
            record(3, outcome="failure"),
            record(4, outcome="success", attributes={"error_code": "some_code"}),
        ]
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page(rows)]), SELECTION)
            self.assertEqual(snapshot.summary["errors"], {"count": 2, "unknown_count": 1})

    def test_groups_are_bounded_but_raw_records_remain_complete(self):
        rows = [record(i + 1, category=f"category_{i}") for i in range(GROUP_LIMIT + 1)]
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page(rows)]), SELECTION)
            self.assertEqual(len(snapshot.summary["category_counts"]), GROUP_LIMIT)
            self.assertTrue(snapshot.summary["groups_truncated"])
            self.assertEqual(len(list(snapshot.records())), GROUP_LIMIT + 1)

    def test_filtered_iterators_and_newest_occurrence_order(self):
        early = record(3, "resource.summary", occurred_at="2026-10-01T00:00:00Z")
        rows = [record(1), record(2, "turn.completed"), early]
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page(rows)]), SELECTION)
            self.assertEqual([r["sequence"] for r in snapshot.records(newest=True, limit=2)], [2, 1])
            self.assertEqual(list(snapshot.records(event_names=("resource.summary",))), [early])
            self.assertEqual(list(snapshot.records(event_names=())), [])
            self.assertEqual(list(snapshot.records(limit=0)), [])
            with self.assertRaises(ValueError):
                list(snapshot.records(limit=-1))

    def test_invalid_pagination_discards_private_spool(self):
        for bad_second in (
            page([record(2)], highwater=4),
            page([record(1)], highwater=3),
            page([record(4)], highwater=3),
            page([record(2)], highwater=3, cursor=1),
            {**page([record(2)], highwater=3), "range": None},
        ):
            with self.subTest(second=bad_second):
                client = Client([page([record(1)], highwater=3, cursor=1), bad_second])
                with ReportSnapshot(self.directory) as snapshot:
                    with self.assertRaises(GatewayError) as caught:
                        snapshot.capture(client, SELECTION)
                    self.assertEqual(caught.exception.code, "invalid_response")
                    self.assertEqual(list(self.directory.iterdir()), [])

    def test_duplicate_event_identity_is_rejected_but_different_scope_is_preserved(self):
        row = record(1)
        duplicate = deepcopy(row)
        duplicate["sequence"] = 2
        with ReportSnapshot(self.directory) as snapshot:
            with self.assertRaises(GatewayError):
                snapshot.capture(Client([page([row, duplicate])]), SELECTION)
        duplicate["event"]["scope"]["workspace_id"] = "other-workspace"
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page([row, duplicate])]), SELECTION)
            self.assertEqual(snapshot.summary["event_count"], 2)

    def test_mid_capture_transport_error_discards_private_spool(self):
        client = Client([page([record(1)], highwater=2, cursor=1), GatewayError("offline", "Disconnected")])
        with ReportSnapshot(self.directory) as snapshot:
            with self.assertRaises(GatewayError) as caught:
                snapshot.capture(client, SELECTION)
            self.assertEqual(caught.exception.code, "offline")
            self.assertEqual(list(self.directory.iterdir()), [])

    def test_sqlite_creation_failure_has_safe_error_and_no_spool(self):
        with patch(
            "khai.apps.telemetry.snapshot.sqlite3.connect",
            side_effect=sqlite3.OperationalError("private-path"),
        ):
            with self.assertRaises(GatewayError) as caught, ReportSnapshot(self.directory):
                self.fail("Creation should fail")
        self.assertEqual(caught.exception.code, "telemetry_export_io")
        self.assertNotIn("private-path", str(caught.exception))
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_disk_full_during_capture_has_safe_error_and_removes_spool(self):
        with ReportSnapshot(self.directory) as snapshot:
            with patch.object(snapshot, "_add", side_effect=sqlite3.OperationalError("private-path")):
                with self.assertRaises(GatewayError) as caught:
                    snapshot.capture(Client([page([record(1)])]), SELECTION)
            self.assertEqual(caught.exception.code, "telemetry_export_io")
            self.assertNotIn("private-path", str(caught.exception))
            self.assertEqual(list(self.directory.iterdir()), [])

    def test_sqlite_failure_during_json_read_is_safe(self):
        with ReportSnapshot(self.directory) as snapshot:
            snapshot.capture(Client([page([record(1)])]), SELECTION)
            snapshot._connection().close()
            with self.assertRaises(GatewayError) as caught:
                snapshot.write_json(io.StringIO())
            self.assertEqual(caught.exception.code, "telemetry_export_io")
        self.assertEqual(list(self.directory.iterdir()), [])
