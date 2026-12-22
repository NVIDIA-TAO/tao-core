# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local operator controls for target workers. No gateway or model can issue a decision."""

import argparse
import asyncio
import json
from collections.abc import Callable, Mapping
from contextlib import closing
from pathlib import Path
from typing import TextIO

from khai.apps.cli.client import GatewayClient
from khai.apps.config.execution import ExecutionSettings, worker_transport
from khai.core.errors import ValidationError
from khai.core.validation import digest


def add_parser(commands: argparse._SubParsersAction) -> None:
    """Register operator actions under `khai execution target`."""
    group = commands.add_parser("target", help="manage approved worker jobs and private artifacts")
    actions = group.add_subparsers(dest="target_action", required=True)
    probe = actions.add_parser("probe", help="inspect the named devices and their pinned images")
    probe.add_argument("--target", help="probe just this configured target ID")
    probe.add_argument("--environment", help="select an allowed image profile on --target")
    for name, help_text in (
        ("review", "show the exact private job manifest and digest"),
        ("approve", "authorize this exact manifest for one execution"),
        ("deny", "reject a pending job"),
    ):
        action = actions.add_parser(name, help=help_text, allow_abbrev=False)
        action.add_argument("approval_id", metavar="ID")
        if name == "approve":
            action.add_argument("--manifest-sha256", required=True, help="digest printed by review")
    history = actions.add_parser("history", help="show this owner's private job history, newest first")
    history.add_argument("owner", metavar="OWNER")
    history.add_argument("--limit", type=int, default=20, help="number of jobs (1 to 100)")
    put = actions.add_parser("put", help="publish a private input file for one owner")
    put.add_argument("owner", metavar="OWNER")
    put.add_argument("path", type=Path, metavar="PATH")
    get = actions.add_parser("get", help="copy one verified artifact to a new local file")
    get.add_argument("owner", metavar="OWNER")
    get.add_argument("artifact_id", metavar="ARTIFACT_ID")
    get.add_argument("destination", type=Path, metavar="DEST")
    reconcile = actions.add_parser(
        "reconcile", help="record externally confirmed worker termination", allow_abbrev=False,
    )
    reconcile.add_argument("owner", metavar="OWNER")
    reconcile.add_argument("job_id", metavar="JOB_ID")
    reconcile.add_argument(
        "--confirmed-stopped", action="store_true", required=True,
        help="I verified the job has stopped on the worker. This command cannot stop it.",
    )


def _local_file(path: Path, root: Path) -> Path:
    """Never transfer files in the private SSH configuration or execution store."""
    path = path.absolute()
    if path.is_relative_to(root) or ".." in path.parts:
        raise ValidationError("invalid_target_file", "Choose an ordinary file outside private target storage")
    return path


def _perform(
    args: argparse.Namespace, root: Path, probe_client: Callable[[], GatewayClient], *, mode: str,
    transport: str | None,
) -> dict | list:
    from khai.integrations.sandbox.targets import TargetExecution

    if mode == "openshell":
        from khai.integrations.sandbox.worker_inventory import load_inventory

        targets = TargetExecution(root, registered=True, inventory=load_inventory(root))
    else:
        targets = TargetExecution(root, registered=mode == "openshell-targets")
    if targets.registered and transport is not None and targets.trusted_ws != (transport == "ws"):
        raise ValidationError("invalid_config", "Target inventory conflicts with KHAI_WORKER_TRANSPORT")
    store = targets.store
    action = args.target_action
    if action == "probe":
        if targets.registered:
            with closing(probe_client()) as client:
                return client.probe_targets(targets.inventory_sha256, args.target, args.environment)
        return asyncio.run(targets.describe(
            "operator", target=args.target, environment=args.environment, refresh=True,
        ))
    if action == "review":
        record = store.inspect(args.approval_id)
        return {**record, "manifest_sha256": digest(record["manifest"])}
    if action in ("approve", "deny"):
        if action == "approve":
            record = store.inspect(args.approval_id)
            if args.manifest_sha256 != digest(record["manifest"]):
                raise ValidationError("manifest_mismatch", "Review the exact job and use its manifest SHA-256")
        store.decide(args.approval_id, action == "approve")
        return {"approval_id": args.approval_id, "state": "approved" if action == "approve" else "rejected"}
    if action == "history":
        return store.history(args.owner, args.limit)
    if action == "put":
        source = _local_file(args.path, root)
        return store.publish(args.owner, {source.name: source})[0]
    if action == "get":
        destination = _local_file(args.destination, root)
        size = store.retrieve(args.owner, args.artifact_id, destination)
        return {"artifact_id": args.artifact_id, "sha256": args.artifact_id, "size": size}
    if action == "reconcile" and args.confirmed_stopped:
        store.reconcile(args.owner, args.job_id)
        return {"job_id": args.job_id, "state": "reconciled"}
    raise ValidationError("invalid_target_action", "Choose an operator action")


def run(
    arguments: argparse.Namespace, environment: Mapping[str, str], out: TextIO,
    probe_client: Callable[[], GatewayClient],
) -> int:
    """Keep decisions and files local. Only registered probes need the gateway's worker channel."""
    mode = environment.get("KHAI_EXECUTION_MODE", "").strip().lower()
    key = "KHAI_EXECUTION_ROOT" if mode == "openshell" else "KHAI_EXECUTION_TARGET_ROOT"
    transport = None
    if mode in ("openshell", "openshell-targets"):
        # Operators may work from the private inventory without any gateway credentials.
        # An explicit transport or TLS configuration must agree with that inventory.
        transport = worker_transport(environment)
        path = environment.get(key, "").strip()
        root = Path(path) if path else None
    else:
        root = ExecutionSettings.from_environment(environment).target_root
    if root is None:
        raise ValidationError("invalid_config", f"Set {key} for operator commands")
    try:
        result = _perform(arguments, root, probe_client, mode=mode, transport=transport)
    except ValidationError:
        raise
    except (OSError, ValueError, RecursionError):
        raise ValidationError(
            "target_command_failed", "Check the job state, owner, IDs and private file permissions",
        ) from None
    print(json.dumps(result, ensure_ascii=True, sort_keys=True, allow_nan=False), file=out)
    return 0
