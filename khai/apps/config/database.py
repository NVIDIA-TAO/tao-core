# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DatabaseConfig: where conversation state is stored and how long to wait on a locked database."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from khai.core.errors import ValidationError

DEFAULT_DATABASE_PATH = Path.home() / ".khai" / "khai.db"
DEFAULT_BUSY_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True, kw_only=True)
class DatabaseConfig:
    """SQLite file location and its lock-wait timeout (not a server or model timeout)."""

    path: Path = DEFAULT_DATABASE_PATH
    busy_timeout_seconds: float = DEFAULT_BUSY_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise ValidationError("invalid_config", "database path must be a pathlib.Path")
        timeout = self.busy_timeout_seconds
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValidationError("invalid_config", "busy_timeout_seconds must be finite and positive")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "DatabaseConfig":
        """Read KHAI_DATABASE_PATH; the lock timeout keeps its default."""
        path = environment.get("KHAI_DATABASE_PATH")
        return cls(path=Path(path).expanduser()) if path else cls()
