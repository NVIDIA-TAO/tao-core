# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Commit and verify the identity of an interrupted step's accepted invocation."""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from khai.core.cv.runs import RECEIPT_FILE
from khai.core.cv.validation import atomic_json


@dataclass(frozen=True)
class Invocation:
    request_digest: str
    binding: Any
    decision: Any

    @classmethod
    def for_step(cls, run: Mapping[str, Any], key: str) -> "Invocation":
        state = run["steps"][key]
        return cls(state["request_digest"], run["bindings"][key], state.get("decision"))

    def commit(self, workspace: Path, result: Mapping[str, Any]) -> None:
        atomic_json(workspace / RECEIPT_FILE, {**asdict(self), "result": result})

    def read(self, receipt: Path) -> dict[str, Any]:
        saved = json.loads(receipt.read_text())
        if (saved["request_digest"], saved["binding"], saved.get("decision")) != (
            self.request_digest,
            self.binding,
            self.decision,
        ):
            raise ValueError("Recovery receipt differs from the accepted invocation")
        return saved["result"]
