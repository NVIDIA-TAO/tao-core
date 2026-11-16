# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Persistent telemetry configuration; no expiration or automatic deletion."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from khai.core.errors import ValidationError


@dataclass(frozen=True, kw_only=True)
class TelemetrySettings:
    """Separate gateway SQLite collection; resource monitoring belongs to workers."""

    enabled: bool = True
    path: Path | None = None
    queue_capacity: int = 10000

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool or (self.path is not None and not isinstance(self.path, Path)):
            raise ValidationError("invalid_config", "Telemetry needs a boolean enabled flag and a Path")
        if type(self.queue_capacity) is not int or not 1 <= self.queue_capacity <= 100000:
            raise ValidationError("invalid_config", "Telemetry queue capacity must be between 1 and 100000")

    def database_path(self, state_path: Path) -> Path:
        """Default beside the configured state database, including container-mounted state."""
        return self.path if self.path is not None else state_path.with_name("telemetry.sqlite")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "TelemetrySettings":
        flag = environment.get("KHAI_TELEMETRY_ENABLED", "true").lower()
        if flag not in ("true", "false"):
            raise ValidationError("invalid_config", "KHAI_TELEMETRY_ENABLED must be true or false")
        path = environment.get("KHAI_TELEMETRY_PATH")
        try:
            capacity = int(environment.get("KHAI_TELEMETRY_QUEUE_CAPACITY", "10000"))
        except ValueError:
            raise ValidationError("invalid_config", "Telemetry queue capacity must be an integer") from None
        return cls(
            enabled=flag == "true",
            path=Path(path).expanduser() if path else None,
            queue_capacity=capacity,
        )
