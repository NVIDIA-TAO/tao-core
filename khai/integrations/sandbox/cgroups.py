# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in cgroup v2 limits in a subtree delegated to the gateway by the operator."""

import uuid
from dataclasses import dataclass
from pathlib import Path

from khai.integrations.sandbox import session_confine as confine


@dataclass(frozen=True)
class CgroupLimits:
    """One CPU's bandwidth, a memory ceiling and a task limit shared by a script's entire tree."""

    parent: Path
    memory_bytes: int
    max_processes: int

    def create(self) -> Path:
        """Fail before launch if the kernel cannot enforce any requested control."""
        if (
            not self.parent.is_relative_to("/sys/fs/cgroup")
            or self.parent.resolve(strict=True) != self.parent
            or not (self.parent / "cgroup.controllers").is_file()
        ):
            raise OSError("A delegated cgroup v2 directory is required")
        group = self.parent / f"khai-{uuid.uuid4().hex}"
        group.mkdir()
        try:
            controls = {
                "cpu.max": "100000 100000",
                "memory.max": str(self.memory_bytes),
                "pids.max": str(self.max_processes),
            }
            for name, value in controls.items():
                (group / name).write_text(value)
                if (group / name).read_text().strip() != value:
                    raise OSError("The cgroup limit was not applied")
            # Also check the ability to stop the group, before attaching anything to it.
            kill(group)
            if populated(group):
                raise OSError("New cgroup is not empty")
        except OSError:
            group.rmdir()
            raise
        return group

    def probe(self) -> None:
        """Exercise creation, limits, process migration, confinement and removal at startup."""
        group = self.create()
        try:
            confine.check_launcher(group)
        finally:
            group.rmdir()


def kill(group: Path) -> None:
    """Atomically stop members of this cgroup and all its descendants."""
    (group / "cgroup.kill").write_text("1")


def populated(group: Path) -> bool:
    """Only a kernel report of an empty tree counts as confirmation."""
    return "populated 0" not in (group / "cgroup.events").read_text().splitlines()
