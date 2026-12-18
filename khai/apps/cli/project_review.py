# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trusted local terminal review of a session's immutable project patch."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from khai.apps.cli.client import GatewayClient, GatewayError

_FILE_LISTS = ("paths", "applied", "pending", "conflicts", "backups")


def _decision(root: Path, proposal: dict[str, Any], out: TextIO) -> bool:
    """Show the full, escaped review and accept only a digest-bound decision on the same terminal."""
    try:
        src, dst = sys.stdin.fileno(), out.fileno()
        terminal = os.isatty(src) and os.isatty(dst) and os.fstat(src).st_rdev == os.fstat(dst).st_rdev
    except (OSError, ValueError, AttributeError):
        terminal = False
    if not terminal:
        raise GatewayError("terminal_required", "Review requires input and output on the same terminal.")

    digest = proposal["patch_sha256"]
    lines = [
        f"Original project  {json.dumps(str(root))}",
        f"Session  {json.dumps(proposal['session_id'])}",
        f"Export  {json.dumps(proposal['record_id'])}",
        f"Patch SHA-256  {digest}",
    ]
    if proposal.get("recovery"):
        if proposal.get("state") == "cleanup_pending":
            action = "cleanup"
            lines.append("Remove remaining backups. Keep the installed project files.")
        else:
            action = "rollback"
            lines.append("Restore original files after an interrupted write. Skip files edited since.")
        lines.extend(f"{key.capitalize()}  {json.dumps(proposal.get(key, []))}" for key in _FILE_LISTS)
    else:
        action = "apply"
        code = proposal["verification_exit_code"]
        check = "not run"
        if code is not None:
            check = "passed (exit 0)" if code == 0 else f"FAILED (exit {code})"
        try:
            expires = datetime.fromtimestamp(proposal["expires_at"], tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            raise GatewayError("invalid_response", "Invalid review expiry.") from None
        lines.extend((
            f"Base SHA-256  {proposal['base_sha256']}",
            f"Proposed SHA-256  {proposal['workspace_sha256']}",
            f"Expires  {expires.isoformat()}",
            f"Verification  {check}",
            f"Paths  {json.dumps(proposal['paths'])}",
            "Full patch (JSON strings including line endings)",
        ))
        # Never emit raw repository text, control characters or Unicode direction overrides.
        lines.extend("  " + json.dumps(line) for line in proposal["patch"].splitlines(keepends=True))
        lines.append("Approval will change the original project. Any other response denies this export.")
    answer = f"{action} {digest[:12]}"
    lines.append(f"Type {answer} to confirm > ")
    review = "\n".join(lines)
    try:
        if out.write(review) != len(review):
            raise OSError
        out.flush()
        return sys.stdin.readline() == answer + "\n"
    except KeyboardInterrupt:
        raise GatewayError("review_cancelled", "Review cancelled before confirmation.") from None
    except (OSError, ValueError):
        raise GatewayError("terminal_error", "Could not complete the terminal review.") from None


def apply_project(
    client: GatewayClient, arguments: argparse.Namespace, session_id: str, out: TextIO, err: TextIO,
) -> int:
    """Fetch the patch through the read-only client and send the decision to the local writer."""
    from khai.apps.bootstrap.project_review import review_project

    root = arguments.project
    if not root.is_absolute():
        raise GatewayError("invalid_project", "Give the original absolute directory with --project.")
    options = {"recover": True} if arguments.recover else {}
    receipt = review_project(
        arguments.work, root, session_id, arguments.record_id,
        lambda: client.project_export(session_id, arguments.record_id),
        lambda proposal: _decision(root, proposal, out),
        status=arguments.status, **options,
    )
    state = receipt["state"]
    fields = ("state", "session_id", "record_id", "patch_sha256", *_FILE_LISTS)
    print(json.dumps({k: receipt[k] for k in fields if k in receipt}, indent=2), file=out)
    if state in ("interrupted", "partial", "cleanup_pending"):
        print("Use the full session ID with --status to inspect, or --recover to review recovery.", file=err)
    if arguments.status or state == "applied" or (arguments.recover and state == "rolled_back"):
        return 0
    return 1
