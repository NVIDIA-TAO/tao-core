# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent-visible access to operator-configured execution workers."""

import asyncio
from collections.abc import Callable, Mapping
from typing import Any, Protocol


class TargetExecutor(Protocol):
    """Only the operator can decide an approval or change a worker's settings."""

    @property
    def target_profiles(self) -> dict[str, tuple[str, ...]] | None:
        """Configured target IDs and their allowed environments, default first. None for v1."""
        ...

    async def describe(
        self, owner: str, *, target: str | None = None, environment: str | None = None,
        cursor: int | None = None, refresh: bool = False,
    ) -> dict[str, Any]:
        """Read named targets from inventory and cache, or probe on refresh. Legacy targets probe live."""
        ...

    async def request(
        self, owner: str, interpreter: str, arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Freeze an exact request for later human review."""
        ...

    async def review_status(self, owner: str, approval_id: str, manifest_sha256: str) -> str:
        """Read the operator decision for an exact session-owned manifest without consuming it."""
        ...

    async def resolve(self, owner: str, approval_id: str) -> tuple[str, dict[str, Any]]:
        """Recover an approved call without requiring the model to reproduce the exact source."""
        ...

    async def execute(
        self, owner: str, interpreter: str, arguments: Mapping[str, Any],
        progress: Callable[[dict[str, Any]], None], stop: asyncio.Event,
    ) -> dict[str, Any]:
        """Run one approved workload and return bounded results or a classified failure."""
        ...
