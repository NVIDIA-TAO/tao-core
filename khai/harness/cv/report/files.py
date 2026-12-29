# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The files that KHAI puts into the delivery folder of a plan."""

import json
import shutil
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from khai.core.cv.validation import file_sha256
from khai.harness.workflow.objects import ObjectStore, bare


class DeliveryFiles:
    """The files in the delivery ``folder`` of a plan. Each one is written whole or not at all, so the same
    delivery can be made again, for example after a restart. ``objects``: what the steps have made."""

    def __init__(self, folder: Path, objects: ObjectStore) -> None:
        self.folder, self._objects = folder, objects

    def put(self, reference: Mapping[str, Any], name: str) -> str:
        """Copy a stored file into the folder as ``name``."""
        source = self._objects.path(bare(reference))

        def copy(target: Path) -> None:
            shutil.copyfile(source, target)
            if file_sha256(target) != reference["sha256"]:
                raise OSError(f"the copy of {source} for the delivery is not the same file")

        return self._place(name, copy)

    def save(self, name: str, text: str) -> str:
        """Write a text into the folder as ``name``."""
        return self._place(name, lambda target: target.write_text(text, encoding="utf-8"))

    def before(self, name: str) -> Mapping[str, Any]:
        """The JSON object in the file ``name``, as an earlier end of the plan has left it; empty without
        one that can be read."""
        try:
            found = json.loads((self.folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}

    def remove(self, names: Iterable[str]) -> None:
        """Remove files that an earlier end of the plan has left. Somebody can have changed the file that
        names them, so a name that leads out of the folder is left alone."""
        folder = self.folder.resolve()
        for name in names:
            path = (folder / name).resolve()
            if path.is_relative_to(folder) and path.is_file():
                path.unlink()

    def _place(self, name: str, write: Callable[[Path], Any]) -> str:
        """Have a file written beside its place, and put it there when it is whole."""
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(f"{path.name}.tmp")
        try:
            write(unfinished)
            unfinished.replace(path)
        finally:
            unfinished.unlink(missing_ok=True)
        return name


__all__ = ["DeliveryFiles"]
