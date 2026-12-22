# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Script execution policy, independent of the deployment and CV site."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from khai.core.contracts.jobs import ContainerSpec
from khai.core.errors import ValidationError


@dataclass(frozen=True, kw_only=True)
class ExecutionSettings:
    """Select the script policy and bound a standalone Intake turn, including skill loads."""

    mode: str = "auto"
    max_tool_calls: int = 8
    cgroup_parent: Path | None = None
    gpu_root: Path | None = None
    gpu_image: str | None = None

    def __post_init__(self) -> None:
        if self.gpu_root is not None or self.gpu_image is not None:
            if (self.mode != "scratch" or not isinstance(self.gpu_root, Path)
                    or self.gpu_root.anchor != "/" or len(self.gpu_root.parts) < 3
                    or ".." in self.gpu_root.parts or not self.gpu_image):
                raise ValidationError(
                    "invalid_config", "GPU execution requires scratch mode, KHAI_EXECUTION_GPU_ROOT "
                    "as a private absolute directory and KHAI_EXECUTION_GPU_IMAGE pinned by digest",
                )
            ContainerSpec(image=self.gpu_image, argv=("python3",))
        if self.mode not in ("auto", "scratch", "off"):
            raise ValidationError("invalid_config", "KHAI_EXECUTION_MODE must be auto, scratch or off")
        if type(self.max_tool_calls) is not int or self.max_tool_calls < 1:
            raise ValidationError("invalid_config", "KHAI_EXECUTION_MAX_TOOL_CALLS must be a positive integer")
        if self.cgroup_parent is not None and (
            not isinstance(self.cgroup_parent, Path) or not self.cgroup_parent.is_absolute()
            or ".." in self.cgroup_parent.parts
        ):
            raise ValidationError("invalid_config", "KHAI_EXECUTION_CGROUP_PARENT must be an absolute path")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "ExecutionSettings":
        """Read the script policy. Only an explicitly configured subtree enables cgroups."""
        parent = environment.get("KHAI_EXECUTION_CGROUP_PARENT", "").strip()
        gpu = environment.get("KHAI_EXECUTION_GPU_ROOT", "").strip()
        try:
            calls = int(environment.get("KHAI_EXECUTION_MAX_TOOL_CALLS", cls.max_tool_calls))
        except ValueError:
            raise ValidationError("invalid_config", "KHAI_EXECUTION_MAX_TOOL_CALLS must be an integer") from None
        return cls(
            mode=environment.get("KHAI_EXECUTION_MODE", "auto").strip().lower(),
            max_tool_calls=calls,
            cgroup_parent=Path(parent) if parent else None,
            gpu_root=Path(gpu) if gpu else None,
            gpu_image=environment.get("KHAI_EXECUTION_GPU_IMAGE", "").strip() or None,
        )
