# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GpuSmokeConfig: where the gateway keeps the state of the on-demand GPU smoke test."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from khai.core.errors import ValidationError

DEFAULT_GPU_SMOKE_DIR = Path.home() / ".khai" / "gpu-smoke"


@dataclass(frozen=True, kw_only=True)
class GpuSmokeConfig:
    """``state_dir`` on this host holds the smoke test's Job/Project journals and downloaded images.

    The test itself, with its worker and S3 target, is requested per call through the gateway API.
    """

    state_dir: Path = field(default=DEFAULT_GPU_SMOKE_DIR)

    def __post_init__(self) -> None:
        if not isinstance(self.state_dir, Path) or not self.state_dir.is_absolute():
            raise ValidationError("invalid_config", "KHAI_GPU_SMOKE_DIR must be an absolute path")

    @property
    def journals(self) -> Path:
        """The folder of the journals of its Jobs and Projects."""
        return self.state_dir / "journal"

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "GpuSmokeConfig":
        """Read KHAI_GPU_SMOKE_DIR; ``~`` is expanded."""
        state_dir = environment.get("KHAI_GPU_SMOKE_DIR", "").strip()
        if not state_dir:
            return cls()
        return cls(state_dir=Path(state_dir).expanduser())
