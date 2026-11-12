# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent identity shared by definitions and persisted invocation checkpoints."""

from dataclasses import dataclass

from khai.core.contracts._wire import WireRecord
from khai.core.validation import require_non_empty


@dataclass(frozen=True, kw_only=True)
class AgentRef(WireRecord):
    """Resolve this exact definition version before restoring agent execution."""

    name: str
    version: str

    def _validate(self) -> None:
        require_non_empty("name", self.name)
        require_non_empty("version", self.version)
