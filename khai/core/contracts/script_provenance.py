# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Content-free records of individual, session-scoped sandbox attempts."""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.contracts._wire import WireRecord
from khai.core.errors import ValidationError
from khai.core.validation import digest

MAX_PATCH_BYTES = 512 * 1024
# Version 2 binds review to the workspace at input approval, before any project copy.
PROJECT_POLICY_VERSION = 2
_PROJECT_HASHES = {"project_id", "work_id", "base_sha256", "workspace_sha256"}


def project_identity(path: str, device: int, inode: int) -> str:
    """Bind a project or workspace to its exact host path and pinned directory identity."""
    return digest([path, device, inode])


def valid_project_metadata(value: object) -> bool:
    """Check the private export envelope. The writer enforces policy and time at decision time."""
    fields = _PROJECT_HASHES | {"policy_version", "expires_at", "verification_exit_code"}
    if not isinstance(value, dict) or value.keys() != fields:
        return False
    code = value["verification_exit_code"]
    return (
        all(isinstance(value[k], str) and re.fullmatch("[0-9a-f]{64}", value[k]) for k in _PROJECT_HASHES)
        and type(value["policy_version"]) is int and value["policy_version"] > 0
        and type(value["expires_at"]) is int and value["expires_at"] > 0
        and (code is None or type(code) is int and -255 <= code <= 255)
    )


def patch_sha256(text: object) -> str | None:
    """Digest the exact UTF-8 patch bytes. Return None for invalid or oversized exports."""
    if not isinstance(text, str) or len(text) > MAX_PATCH_BYTES or "\x00" in text:
        return None
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return hashlib.sha256(data).hexdigest() if len(data) <= MAX_PATCH_BYTES else None


def valid_record_id(value: object) -> bool:
    """Check a time-ordered script identifier or an exclusive history cursor."""
    return isinstance(value, str) and re.fullmatch(r"[0-9]{20}-[0-9a-f]{32}", value) is not None


@dataclass(frozen=True, kw_only=True)
class ScriptRecord(WireRecord):
    """An immutable pre-launch request and its optional terminal observation.

    Pending means no durable outcome yet. It is never permission to repeat an effect.
    Only allowlisted metadata belongs here. Script source and streams stay in private invocations.
    """

    record_id: str
    state: str
    request: Mapping[str, Any]
    result: Mapping[str, Any] = field(default_factory=dict)

    def _validate(self) -> None:
        if not valid_record_id(self.record_id):
            raise ValidationError("invalid_record_id", "Invalid script record identifier")
        if self.state not in ("pending", "succeeded", "failed", "stopped", "rejected", "unknown"):
            raise ValidationError("invalid_script_state", "Invalid script record state")
        if self.state == "pending" and self.result:
            raise ValidationError("invalid_script_state", "A pending attempt cannot have a result")
