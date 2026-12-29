# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``khai worker list``: the GPU workers that the running gateway knows, which of them have to be upgraded, and
which ones can run the scripts of agents (SANDBOX).

``--json`` prints what the gateway answers (``GET /v1/workers``), for a script."""

import argparse
import json
from collections.abc import Mapping, Sequence
from typing import Any, TextIO

from khai.apps.cli.client import GatewayClient

_COLUMNS = ("WORKER", "GPUS", "VERSION", "STATE", "SANDBOX")


def add_commands(groups: argparse._SubParsersAction) -> None:
    """Add the commands of ``khai worker``."""
    commands = groups.add_parser("worker", help="the GPU workers of the gateway").add_subparsers(
        dest="command", required=True
    )
    listing = commands.add_parser(
        "list", help="show the registered GPU workers, their GPUs and versions, and which ones are outdated"
    )
    listing.add_argument("--json", action="store_true", help="print the answer of the gateway as JSON")


def run(client: GatewayClient, arguments: argparse.Namespace, out: TextIO, err: TextIO) -> int:
    """Run one ``khai worker`` command."""
    answer = client.list_workers()
    if arguments.json:
        print(json.dumps(answer, indent=2), file=out)
        return 0
    workers = answer["workers"]
    print(f"info: this gateway needs version {answer['service_version']} of the worker service", file=err)
    if not workers:
        print("no worker is registered with the gateway", file=err)
        return 0
    _print_table([_COLUMNS, *map(_row, workers)], out)
    for worker in workers:
        if worker["state"] != "ok":
            print(
                f"warning: KHAI cannot use the worker {worker['worker_id']}: it {worker['problem']}."
                f" {worker['advice']}.",
                file=err,
            )
        elif worker["sandbox_error"]:
            print(
                f"info: the worker {worker['worker_id']} runs no scripts of agents: {worker['sandbox_error']}",
                file=err,
            )
    return 0


def _row(worker: Mapping[str, Any]) -> tuple[str, ...]:
    counts: dict[str, int] = {}
    for gpu in worker["gpus"]:
        counts[gpu["name"]] = counts.get(gpu["name"], 0) + 1
    gpus = ", ".join(f"{count} x {name}" for name, count in counts.items())
    sandbox = "-" if worker["state"] != "ok" else "no" if worker["sandbox_error"] else "yes"
    return worker["worker_id"], gpus or "none", worker["version"] or "unknown", worker["state"], sandbox


def _print_table(rows: Sequence[Sequence[str]], out: TextIO) -> None:
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip(), file=out)
