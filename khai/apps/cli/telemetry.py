# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export stored gateway telemetry by date, and delete only an explicitly selected snapshot."""

import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, TextIO

from khai.apps.cli.client import GatewayClient, GatewayError

FILTER_FIELDS = (
    "component",
    "category",
    "event_name",
    "outcome",
    "source_id",
    "session_id",
    "request_id",
    "invocation_id",
    "plan_id",
    "project_id",
    "run_id",
    "job_id",
    "tool_call_id",
    "trace_id",
    "agent_id",
)
CSV_FIELDS = (
    "sequence",
    "recorded_at",
    "event_id",
    "occurred_at",
    "source_id",
    "component",
    "category",
    "event_name",
    "outcome",
    "user_id",
    "workspace_id",
    "session_id",
    "request_id",
    "invocation_id",
    "plan_id",
    "project_id",
    "run_id",
    "job_id",
    "tool_call_id",
    "trace_id",
    "agent_id",
    "schema_version",
    "measurements",
    "attributes",
)


def add_commands(groups: Any) -> None:
    commands = groups.add_parser(
        "telemetry", help="inspect, export or explicitly delete retained telemetry"
    ).add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="show collection health and stored data range")
    for name, description in (
        ("export", "export a stable snapshot from the gateway"),
        ("delete", "delete selected telemetry only"),
    ):
        parser = commands.add_parser(name, help=description)
        parser.add_argument("--from", dest="start", help="inclusive ISO date or timestamp with offset")
        parser.add_argument(
            "--to", dest="end", help="inclusive calendar date, or exclusive timestamp with offset"
        )
        parser.add_argument(
            "--timezone", default="UTC", help="IANA timezone for calendar dates (default UTC)"
        )
        for field in FILTER_FIELDS:
            parser.add_argument("--" + field.replace("_", "-"), dest=field, help="exact metadata match")
        if name == "export":
            parser.add_argument(
                "--format", choices=("jsonl", "csv", "json", "html", "report"), default="jsonl"
            )
            parser.add_argument(
                "--output",
                type=Path,
                required=True,
                help="local file, or a new directory for --format report",
            )
            parser.add_argument(
                "--force",
                action="store_true",
                help="replace an existing export file (report directories must be new)",
            )
        else:
            parser.add_argument("--all", action="store_true", help="explicitly select all retained telemetry")
            parser.add_argument(
                "--yes", action="store_true", help="confirm permanent deletion of the selected telemetry"
            )


def _selection(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "start": args.start,
        "end": args.end,
        "timezone": args.timezone,
        "filters": {name: getattr(args, name) for name in FILTER_FIELDS if getattr(args, name) is not None},
    }


def run(client: GatewayClient, args: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    """Use the running gateway's store; never accidentally open a new database on the CLI host."""
    if args.command == "status":
        print(json.dumps(client.telemetry_status(), indent=2, ensure_ascii=False), file=out)
        return 0
    selection = _selection(args)
    if args.command == "delete":
        if not args.yes:
            raise GatewayError(
                "telemetry_confirmation_required",
                "Repeat with --yes to permanently delete the selected telemetry",
            )
        if not args.all and not args.start and not args.end and not selection["filters"]:
            raise GatewayError("telemetry_selection_required", "Select dates/metadata, or use --all --yes")
        page = client.telemetry_events(**selection, limit=1)
        result = client.telemetry_delete(
            {**selection, "highwater": page["highwater"], "confirm": True, "all": args.all}
        )
        print(
            f"Deleted {result['deleted']} telemetry events. Execution state and artifacts are unchanged.",
            file=out,
        )
        return 0
    _export(client, args, selection, out)
    return 0


def _csv_value(value: Any) -> Any:
    # Export files are often opened in spreadsheets. Keep labels from becoming formulas.
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r", "\n")):
        return "'" + value
    return value


def _csv_row(record: dict[str, Any]) -> dict[str, Any]:
    event = record["event"]
    row = {
        **event,
        "user_id": event["scope"]["user_id"],
        "workspace_id": event["scope"]["workspace_id"],
        "sequence": record["sequence"],
        "recorded_at": record["recorded_at"],
    }
    for field in ("measurements", "attributes"):
        row[field] = json.dumps(event.get(field, {}), ensure_ascii=False, sort_keys=True, allow_nan=False)
    return {field: _csv_value(row.get(field)) for field in CSV_FIELDS}


def _export(client: GatewayClient, args: argparse.Namespace, selection: dict[str, Any], out: TextIO) -> None:
    if args.format in {"json", "html", "report"}:
        _export_report(client, args, selection, out)
        return
    destination = args.output.expanduser()
    if destination.exists() and not args.force:
        raise GatewayError("export_exists", "Export file exists; choose another path or use --force")
    temporary = None
    count = 0
    try:
        # Only completed exports receive their requested filename. Credentials never enter the file.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=".khai-telemetry-",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS) if args.format == "csv" else None
            if writer is not None:
                writer.writeheader()
            after, highwater = 0, None
            while True:
                page = client.telemetry_events(**selection, after=after, highwater=highwater, limit=500)
                highwater = page["highwater"]
                for record in page["records"]:
                    if writer is not None:
                        writer.writerow(_csv_row(record))
                    else:
                        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    count += 1
                cursor = page["next_cursor"]
                if cursor is None:
                    break
                if not isinstance(cursor, int) or cursor <= after:
                    raise GatewayError(
                        "invalid_response", "Gateway returned a non-advancing telemetry cursor"
                    )
                after = cursor
            handle.flush()
            os.fsync(handle.fileno())
        if args.force:
            os.replace(temporary, destination)
        else:
            # Atomic no-clobber publication, including a concurrent writer racing our initial check.
            os.link(temporary, destination)
            temporary.unlink()
        temporary = None
    except OSError:
        raise GatewayError(
            "telemetry_export_io", "Could not write the export; check destination, permissions and free space"
        ) from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Exported {count} events to {destination} (snapshot {highwater}).", file=out)


def _export_report(
    client: GatewayClient, args: argparse.Namespace, selection: dict[str, Any], out: TextIO
) -> None:
    """Capture once, render locally, and publish only complete report files."""
    from khai.apps.telemetry.html import write_html
    from khai.apps.telemetry.snapshot import ReportSnapshot

    destination = args.output.expanduser()
    bundle = args.format == "report"
    # Never replace a directory: it may contain unrelated files or a previous report being read.
    if os.path.lexists(destination) and (bundle or not args.force):
        raise GatewayError(
            "export_exists",
            "Choose a new report directory"
            if bundle
            else "Export file exists; choose another path or use --force",
        )
    temporary = None
    staging = None
    try:
        with ReportSnapshot(destination.parent) as snapshot:
            snapshot.capture(client, selection)
            if bundle:
                staging = Path(tempfile.mkdtemp(prefix=".khai-report-", dir=destination.parent))
                for name, render in (
                    ("report.json", snapshot.write_json),
                    ("report.html", lambda handle: write_html(snapshot, handle, json_link=True)),
                ):
                    path = staging / name
                    # Match the private export-file permissions used by NamedTemporaryFile.
                    with path.open("x", encoding="utf-8", newline="") as handle:
                        os.chmod(path, 0o600)
                        render(handle)
                        handle.flush()
                        os.fsync(handle.fileno())
                # Reserving the destination prevents another exporter from overwriting this bundle.
                # A directory appears only after rendering; move both completed files under it.
                destination.mkdir(mode=0o700)
                try:
                    for name in ("report.json", "report.html"):
                        os.replace(staging / name, destination / name)
                except BaseException:
                    for name in ("report.json", "report.html"):
                        (destination / name).unlink(missing_ok=True)
                    destination.rmdir()
                    raise
                staging.rmdir()
                staging = None
            else:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    newline="",
                    dir=destination.parent,
                    prefix=".khai-telemetry-",
                    delete=False,
                ) as handle:
                    temporary = Path(handle.name)
                    if args.format == "json":
                        snapshot.write_json(handle)
                    else:
                        write_html(snapshot, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                if args.force:
                    os.replace(temporary, destination)
                else:
                    os.link(temporary, destination)
                    temporary.unlink()
                temporary = None
            count, highwater = snapshot.metadata["record_count"], snapshot.metadata["highwater"]
    except FileExistsError:
        raise GatewayError("export_exists", "Export destination exists; choose another path") from None
    except OSError:
        raise GatewayError(
            "telemetry_export_io", "Could not write the export; check destination, permissions and free space"
        ) from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if staging is not None:
            shutil.rmtree(staging)
    files = " (report.json and report.html)" if bundle else ""
    print(f"Exported {count} events to {destination}{files} (snapshot {highwater}).", file=out)
