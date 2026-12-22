# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Submit one interactive, explicitly approved local copy to the current KHAI session."""

from pathlib import Path

from khai.apps.bootstrap.attachments import request_attachment
from khai.apps.cli.client import GatewayClient, GatewayError


def attach_path(client: GatewayClient, session_id: str, work: Path, path: Path, mode: str) -> dict:
    """Share only a one-use token over HTTP. Verify the receipt against the CLI copy."""
    with request_attachment(work, session_id, path, mode) as (token, review):
        result = client.attach_input(session_id, token)
    if result.get("session_id") == session_id:
        receipt = result.get("input")
        if isinstance(receipt, dict):
            if mode == "artifact" and receipt == review:
                return review
            if mode == "snapshot":
                index = receipt.get("input_index")
                if (
                    type(index) is int and 0 <= index < 8 and receipt.get("files") == review["files"]
                    and receipt.get("snapshot_id") == review["snapshot_id"]
                ):
                    return {**review, "input_index": index}
    raise GatewayError(
        "unconfirmed_input", "The gateway did not confirm the selected copy. Check the session before retrying.",
    )
