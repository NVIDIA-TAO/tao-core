# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Telemetry report delivery, offline rendering and filtered gateway export boundaries."""

import asyncio
from copy import deepcopy
from dataclasses import replace
from html.parser import HTMLParser
import io
import json
from unittest.mock import patch

import pytest

from khai.apps.bootstrap.factory import ApplicationFactory
from khai.apps.cli.client import GatewayError
from khai.apps.cli.main import main
from khai.apps.config.telemetry import TelemetrySettings
from khai.apps.gateway.app import create_app
from khai.apps.gateway.service import SessionService
from khai.apps.telemetry.html import PREVIEW_LIMIT
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.telemetry import TelemetryEvent
from apps_support import make_config
from test_cli import serve


RANGE = {
    "start": "2026-11-12T17:00:00.000000Z",
    "end_exclusive": "2026-11-13T17:00:00.000000Z",
    "timezone": "Asia/Ho_Chi_Minh",
}


def record(sequence, *, name="llm.call", **event_fields):
    return {
        "schema_version": 1,
        "sequence": sequence,
        "recorded_at": "2026-11-13T12:00:00Z",
        "event": {
            "schema_version": 1,
            "event_id": f"event-{sequence}",
            "occurred_at": "2026-11-13T00:00:00Z",
            "scope": {"schema_version": 1, "user_id": "user", "workspace_id": "workspace"},
            "source_id": "gateway",
            "component": "model_provider",
            "category": "llm",
            "event_name": name,
            "outcome": "success",
            "measurements": {"input_tokens": 11, "output_tokens": 4, "ttft_ms": None},
            "attributes": {"model": "configured-model"},
            **event_fields,
        },
    }


class PagedClient:
    def __init__(self, records, *, page_size=2, fault=None):
        self.records = records
        self.page_size = page_size
        self.calls = []
        self.fault = fault
        self.closed = False

    def close(self):
        self.closed = True

    def telemetry_events(self, **selection):
        self.calls.append(deepcopy(selection))
        if self.fault is not None:
            self.fault(self, selection)
        after = selection.get("after", 0)
        rows = [r for r in self.records if r["sequence"] > after][: self.page_size]
        highwater = self.records[-1]["sequence"] if self.records else 0
        return {
            "api_version": 1,
            "highwater": highwater,
            "range": RANGE,
            "records": deepcopy(rows),
            "next_cursor": rows[-1]["sequence"] if rows and rows[-1]["sequence"] < highwater else None,
        }


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=True)
        self.tags = []
        self.attributes = []
        self.text = []
        self.feed(source)

    def handle_starttag(self, tag, attributes):
        self.tags.append(tag)
        self.attributes.extend((tag, name, value) for name, value in attributes)

    def handle_data(self, data):
        self.text.append(data)


def export(client, destination, *, format="report", extra=()):
    out, err = io.StringIO(), io.StringIO()
    code = main(
        ["telemetry", "export", "--format", format, "--output", str(destination), *extra],
        environment={},
        client_factory=lambda settings: client,
        stdout=out,
        stderr=err,
    )
    return code, out.getvalue(), err.getvalue()


def test_bundle_uses_one_snapshot_and_preserves_complete_versioned_records(tmp_path):
    rows = [record(1), record(2, name="turn.completed"), record(3)]
    rows[0]["future_metadata"] = {"diagnostic": None}
    rows[0]["event"]["future_flag"] = True
    client = PagedClient(rows)
    destination = tmp_path / "report"
    code, _, error = export(
        client,
        destination,
        extra=(
            "--from",
            "2026-11-13",
            "--to",
            "2026-11-13",
            "--timezone",
            "Asia/Ho_Chi_Minh",
            "--plan-id",
            "plan-one",
        ),
    )
    assert code == 0, error
    assert {p.name for p in destination.iterdir()} == {"report.html", "report.json"}
    document = json.loads((destination / "report.json").read_text())
    assert document["schema_version"] == 1
    assert document["records"] == rows
    assert document["record_count"] == 3
    assert document["summary"]["llm"]["input_tokens"] == 22
    assert document["summary"]["turns"]["count"] == 1
    assert document["highwater"] == 3
    assert document["range"] == RANGE
    assert document["selection"]["filters"] == {"plan_id": "plan-one"}
    assert len(client.calls) == 2  # Both outputs share this fetch, not two independent exports.
    assert client.calls[0]["highwater"] is None
    assert client.calls[1]["highwater"] == 3
    assert client.calls[1]["after"] == 2
    for call in client.calls:
        assert call["timezone"] == "Asia/Ho_Chi_Minh"
        assert call["filters"] == {"plan_id": "plan-one"}
    source = (destination / "report.html").read_text()
    assert document["generated_at"] in source
    assert "snapshot 3" in source
    page = Page(source)
    assert ("a", "href", "report.json") in page.attributes
    assert document["generated_at"] in "".join(page.text)
    assert client.closed
    assert {p.name for p in tmp_path.iterdir()} == {"report"}


def test_html_escapes_dynamic_values_and_uses_no_network_or_scripts(tmp_path):
    dangerous = '</summary><script>alert("sample")</script><img src=x onerror="alert(1)">'
    rows = [
        record(1, source_id=dangerous, agent_id=dangerous, attributes={"model": dangerous}, outcome=dangerous)
    ]
    rows[0]["event"]["event_id"] = dangerous
    client = PagedClient(rows)
    destination = tmp_path / "safe"
    code, _, error = export(client, destination, extra=("--agent-id", dangerous))
    assert code == 0, error
    source = (destination / "report.html").read_text()
    page = Page(source)
    assert "script" not in page.tags
    assert "img" not in page.tags
    assert "iframe" not in page.tags
    assert not any(name.lower().startswith("on") for _, name, _ in page.attributes)
    assert all(
        value.startswith("#") or value == "report.json"
        for _, name, value in page.attributes
        if name in {"src", "href"}
    )
    assert dangerous in "".join(page.text)
    assert json.loads((destination / "report.json").read_text())["records"] == rows
    assert "Content-Security-Policy" in source


def test_empty_bundle_is_valid_and_does_not_invent_metrics(tmp_path):
    destination = tmp_path / "empty"
    code, _, error = export(PagedClient([]), destination)
    assert code == 0, error
    document = json.loads((destination / "report.json").read_text())
    assert document["records"] == []
    assert document["highwater"] == 0
    assert document["summary"]["llm"]["input_tokens"] is None
    assert document["summary"]["execution"]["gpu_execution_seconds"] is None
    text = "".join(Page((destination / "report.html").read_text()).text)
    assert "No events match the selection" in text
    assert "Unavailable" in text


def test_html_preview_is_bounded_but_json_has_all_selected_records(tmp_path):
    rows = [record(i, name="custom.observation") for i in range(1, PREVIEW_LIMIT + 6)]
    for row in rows:
        row["event"]["attributes"] = {"label": f"unique-observation-{row['sequence']:04d}"}
    destination = tmp_path / "long"
    code, _, error = export(PagedClient(rows, page_size=500), destination)
    assert code == 0, error
    assert json.loads((destination / "report.json").read_text())["records"] == rows
    text = "".join(Page((destination / "report.html").read_text()).text)
    assert "unique-observation-0001" not in text
    assert f"unique-observation-{len(rows):04d}" in text
    assert f"Up to {PREVIEW_LIMIT} rows shown" in text


@pytest.mark.parametrize("format", ["json", "html"])
def test_standalone_file_formats_can_be_exported(tmp_path, format):
    destination = tmp_path / ("export." + format)
    code, _, error = export(PagedClient([record(1)]), destination, format=format)
    assert code == 0, error
    assert {p.name for p in tmp_path.iterdir()} == {destination.name}
    if format == "json":
        assert json.loads(destination.read_text())["records"] == [record(1)]
    else:
        page = Page(destination.read_text())
        assert "html" in page.tags
        assert ("a", "href", "report.json") not in page.attributes


@pytest.mark.parametrize("format", ["json", "html", "jsonl", "csv"])
def test_existing_file_requires_force_and_force_replaces_only_after_success(tmp_path, format):
    destination = tmp_path / ("export." + format)
    destination.write_text("original")
    client = PagedClient([record(1)])
    code, _, error = export(client, destination, format=format)
    assert code == 1
    assert "export_exists" in error
    assert destination.read_text() == "original"
    assert not client.calls
    code, _, error = export(PagedClient([record(1)]), destination, format=format, extra=("--force",))
    assert code == 0, error
    assert destination.read_text() != "original"
    assert {p.name for p in tmp_path.iterdir()} == {destination.name}


@pytest.mark.parametrize("force", [False, True])
def test_existing_report_directory_is_never_replaced(tmp_path, force):
    destination = tmp_path / "report"
    destination.mkdir()
    retained = destination / "my-notes.txt"
    retained.write_text("preserve")
    client = PagedClient([record(1)])
    code, _, _ = export(client, destination, extra=("--force",) if force else ())
    assert code == 1
    assert retained.read_text() == "preserve"
    assert {p.name for p in destination.iterdir()} == {"my-notes.txt"}
    assert not client.calls
    assert {p.name for p in tmp_path.iterdir()} == {"report"}


@pytest.mark.parametrize("format", ["report", "json", "html"])
def test_second_page_failure_publishes_nothing_and_cleans_spool(tmp_path, format):
    def fail(client, selection):
        if selection.get("after"):
            raise GatewayError("gateway_unreachable", "Interrupted telemetry export")

    client = PagedClient([record(1), record(2), record(3)], fault=fail)
    destination = tmp_path / "result"
    code, _, error = export(client, destination, format=format)
    assert code == 1
    assert "gateway_unreachable" in error
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_bad_cursor_does_not_publish_report(tmp_path):
    class BrokenCursor(PagedClient):
        def telemetry_events(self, **selection):
            page = super().telemetry_events(**selection)
            page["next_cursor"] = selection.get("after", 0)
            return page

    code, _, error = export(BrokenCursor([record(1)]), tmp_path / "report")
    assert code == 1
    assert "invalid_response" in error
    assert list(tmp_path.iterdir()) == []


def test_late_file_creation_is_not_overwritten(tmp_path):
    destination = tmp_path / "result.json"

    def race(client, selection):
        destination.write_text("another exporter")

    code, _, _ = export(PagedClient([record(1)], fault=race), destination, format="json")
    assert code == 1
    assert destination.read_text() == "another exporter"
    assert {p.name for p in tmp_path.iterdir()} == {"result.json"}


def test_forced_file_keeps_original_when_capture_fails(tmp_path):
    destination = tmp_path / "result.json"
    destination.write_text("original")

    def fail(client, selection):
        raise GatewayError("gateway_unreachable", "Interrupted telemetry export")

    code, _, _ = export(PagedClient([record(1)], fault=fail), destination, format="json", extra=("--force",))
    assert code == 1
    assert destination.read_text() == "original"
    assert {p.name for p in tmp_path.iterdir()} == {"result.json"}


def test_bundle_filters_by_occurrence_date_and_gateway_scope_over_http(tmp_path):
    config = replace(make_config(tmp_path / "app"), telemetry=TelemetrySettings())
    application = asyncio.run(ApplicationFactory(config).open())
    try:
        scope = config.scope
        for event_id, occurred_at, owner in (
            ("before", "2026-11-12T16:59:59Z", scope),
            ("included", "2026-11-12T17:00:00Z", scope),
            ("after", "2026-11-13T17:00:00Z", scope),
            (
                "other-user",
                "2026-11-13T01:00:00Z",
                AccessScope(user_id="other-user", workspace_id=scope.workspace_id),
            ),
        ):
            asyncio.run(
                application.telemetry_store.append(
                    (
                        TelemetryEvent(
                            event_id=event_id,
                            occurred_at=occurred_at,
                            scope=owner,
                            source_id="test-worker",
                            component="worker",
                            category="compute",
                            event_name="job.completed",
                            outcome="success",
                            plan_id="selected-plan",
                            measurements={"duration_ms": 12, "ttft_ms": None},
                        ),
                    )
                )
            )
        app = create_app(
            SessionService(application.sessions),
            telemetry=application.telemetry_store,
            telemetry_scope=scope,
        )
        destination = tmp_path / "report"
        with serve(app) as port:
            out, err = io.StringIO(), io.StringIO()
            code = main(
                [
                    "telemetry",
                    "export",
                    "--format",
                    "report",
                    "--output",
                    str(destination),
                    "--from",
                    "2026-11-13",
                    "--to",
                    "2026-11-13",
                    "--timezone",
                    "Asia/Ho_Chi_Minh",
                    "--plan-id",
                    "selected-plan",
                ],
                environment={
                    "HOME": str(tmp_path),
                    "KHAI_GATEWAY_PORT": str(port),
                    "KHAI_ENV_FILE": str(tmp_path / "absent.env"),
                },
                stdout=out,
                stderr=err,
            )
        assert code == 0, err.getvalue()
        document = json.loads((destination / "report.json").read_text())
        assert [r["event"]["event_id"] for r in document["records"]] == ["included"]
        assert document["range"] == RANGE
        assert document["records"][0]["event"]["measurements"]["ttft_ms"] is None
        assert "other-user" not in (destination / "report.html").read_text()
        assert "selected-plan" in (destination / "report.html").read_text()
    finally:
        asyncio.run(application.close_resources())


@pytest.mark.parametrize("format", ["report", "html"])
def test_render_failure_leaves_no_output_or_scratch_files(tmp_path, format):
    def fail(snapshot, handle, **kwargs):
        handle.write("partial report")
        raise OSError("simulated full filesystem")

    with patch("khai.apps.telemetry.html.write_html", side_effect=fail):
        code, _, error = export(PagedClient([record(1)]), tmp_path / "report", format=format)
    assert code == 1
    assert "telemetry_export_io" in error
    assert list(tmp_path.iterdir()) == []


def test_failed_second_bundle_file_publication_rolls_back_first(tmp_path):
    import os

    replace_file = os.replace

    def fail_second(source, destination):
        if str(source).endswith("report.html"):
            raise OSError("simulated publication failure")
        return replace_file(source, destination)

    with patch("khai.apps.cli.telemetry.os.replace", side_effect=fail_second):
        code, _, error = export(PagedClient([record(1)]), tmp_path / "report")
    assert code == 1
    assert "telemetry_export_io" in error
    assert list(tmp_path.iterdir()) == []


def test_directory_created_during_capture_is_preserved(tmp_path):
    destination = tmp_path / "report"

    def race(client, selection):
        destination.mkdir()
        (destination / "notes.txt").write_text("another writer")

    code, _, error = export(PagedClient([record(1)], fault=race), destination)
    assert code == 1
    assert "export_exists" in error
    assert (destination / "notes.txt").read_text() == "another writer"
    assert {p.name for p in destination.iterdir()} == {"notes.txt"}
    assert {p.name for p in tmp_path.iterdir()} == {"report"}


def test_context_compaction_is_rendered_separately_even_outside_raw_preview(tmp_path):
    compaction_measurements = {"input_tokens_before": 4400, "input_tokens_after": 1400}
    committed_measurements = {"input_tokens_before": 4000, "input_tokens_after": 1200}
    rows = [
        record(
            1,
            name="context.compaction",
            category="context",
            component="context_builder",
            invocation_id="compacted-invocation",
            measurements=compaction_measurements,
            attributes={},
        ),
        record(
            2,
            name="context.summary_committed",
            category="context",
            component="context_builder",
            invocation_id="committed-invocation",
            measurements=committed_measurements,
            attributes={},
        ),
        *[
            record(i, name="custom.observation", measurements={}, attributes={})
            for i in range(3, PREVIEW_LIMIT + 5)
        ],
    ]
    destination = tmp_path / "context"
    code, _, error = export(PagedClient(rows, page_size=500), destination)
    assert code == 0, error
    source = (destination / "report.html").read_text()
    context = source.split("<summary>Context and compaction</summary>", 1)[1].split("</details>", 1)[0]
    context_text = "".join(Page(context).text)
    assert "context.compaction" in context_text
    assert "context.summary_committed" in context_text
    assert "compacted-invocation" in context_text
    assert "committed-invocation" in context_text
    assert '"input_tokens_before": 4400' in context_text
    assert '"input_tokens_after": 1400' in context_text
    assert '"input_tokens_before": 4000' in context_text
    assert '"input_tokens_after": 1200' in context_text
    assert "Input / output tokens" not in context_text
    # These two records are older than the raw-record preview. Their appearance above is
    # evidence of an actual context section, not merely incidental JSON text near the footer.
    raw_preview = source.split('<section id="records">', 1)[1]
    assert "compacted-invocation" not in raw_preview
    assert "committed-invocation" not in raw_preview
    models = source.split("<summary>Model and tool calls</summary>", 1)[1].split("</details>", 1)[0]
    assert "context.compaction" not in models
    document = json.loads((destination / "report.json").read_text())
    assert document["records"][0]["event"]["measurements"] == compaction_measurements
    assert document["records"][1]["event"]["measurements"] == committed_measurements
    assert document["summary"]["llm"]["input_tokens"] is None
    assert document["summary"]["llm"]["output_tokens"] is None


def test_partial_resource_window_shows_cpu_gpu_vram_and_filesystem_measurements(tmp_path):
    gib = 1024**3
    measurements = {
        "sample_count": 12,
        "project_count": 2,
        "failed_sample_count": 2,
        "monitoring_gap_count": 1,
        "cpu_utilization_peak_percent": 90.5,
        "cpu_utilization_p50_percent": 12.3,
        "system_ram_available_min_bytes": 2 * gib,
        "gpu_utilization_peak_percent": 100,
        "gpu_utilization_p50_percent": 35.5,
        "gpu_vram_idle_bytes": gib,
        "gpu_vram_peak_bytes": 3 * gib,
        "gpu_vram_peak_delta_bytes": 2 * gib,
        "disk_used_before_bytes": 10 * gib,
        "disk_used_after_bytes": 9 * gib,
        "disk_used_change_bytes": -gib,
    }
    rows = [
        record(
            1,
            name="resource.summary",
            source_id="execution-worker",
            category="resource",
            component="resource_monitoring",
            outcome="partial",
            measurements=measurements,
            attributes={
                "window_id": "activity-window",
                "window_started_at": "2026-11-13T00:00:00Z",
                "window_ended_at": "2026-11-13T00:01:00Z",
                "partial": True,
                "monitoring_gap": True,
                "unavailable_reason": "sample_timeout",
            },
        )
    ]
    destination = tmp_path / "resources"
    code, _, error = export(PagedClient(rows), destination)
    assert code == 0, error
    source = (destination / "report.html").read_text()
    section = source.split('<section id="resources">', 1)[1].split("</section>", 1)[0]
    text = "".join(Page(section).text)
    for value in (
        "execution-worker",
        "activity-window",
        "partial",
        "12 samples",
        "2 Projects",
        "CPU peak / P50",
        "90.5% / 12.3%",
        "Minimum available RAM",
        "2 GiB",
        "GPU utilization peak / P50",
        "100% / 35.5%",
        "GPU VRAM idle / peak / increase",
        "1 GiB / 3 GiB / 2 GiB",
        "Filesystem used before / after",
        "10 GiB / 9 GiB",
        "Filesystem used change",
        "-1 GiB",
        "Failed samples / observation gaps",
        "2 / 1",
        "sample_timeout",
        "Medians are not averaged across windows",
    ):
        assert value in text
    assert (
        json.loads((destination / "report.json").read_text())["records"][0]["event"]["measurements"]
        == measurements
    )
