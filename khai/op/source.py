# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine's ``read_source`` operation: an agent reads one module's source inside the image.

``code-read {image, module}`` routes the Job here (CPU, no inputs, every image). The module must
belong to ``khai`` or to an active stack plug-in's top-level package — the image's own code —
and its source is capped at ``MAX_SOURCE_BYTES``: a bigger module is refused, never truncated
(a partial source reads as a complete one).
"""

import importlib.util
import re
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from pathlib import Path, PurePosixPath
from typing import Any

from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.op import plugins

MAX_SOURCE_BYTES = 256 * 1024
_MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")


def _roots() -> frozenset:
    """The top-level packages an image reads: ``khai`` plus each active plug-in's (the top of its
    ``register``'s module and of every package it declares)."""
    roots = {"khai"}
    for plugin in plugins.active():
        module = getattr(plugin.register, "__module__", "")
        if module:
            roots.add(module.split(".")[0])
        for declared in (
            plugin.packs_package,
            plugin.config_package,
            plugin.tasks_package,
            plugin.scoring_package,
        ):
            if declared:
                roots.add(str(declared).split(".")[0])
    return frozenset(roots)


def _versions() -> dict[str, str]:
    """The image's version labels: its distribution versions plus khai's."""
    versions = dict(sorted(plugins.active_distributions().items()))
    try:
        versions["khai"] = distribution_version("khai")
    except PackageNotFoundError:
        pass  # an unpackaged checkout reports no distribution version
    return versions


def read_source(options: Mapping[str, Any]) -> dict[str, Any]:
    """The module ``options["module"]`` names: its ``source``, its ``path`` inside its top-level
    package and the image's ``versions``. ``invalid_arguments`` for a name that is not a dotted
    module of ``khai`` or an active stack, one that is not importable or whose source exceeds
    ``MAX_SOURCE_BYTES``."""
    module = options.get("module")
    if not isinstance(module, str) or not _MODULE.fullmatch(module):
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"module {module!r} is not a dotted module name"
        )
    top = module.split(".", 1)[0]
    if top not in _roots():
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"module {module}: an image reads only khai and its active stacks' packages",
            {"module": module},
        )
    spec = importlib.util.find_spec(module)
    origin = Path(spec.origin).resolve() if spec is not None and spec.origin else None
    if origin is None or not origin.is_file() or origin.suffix != ".py":
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"no importable module {module}", {"module": module}
        )
    data = origin.read_bytes()
    if len(data) > MAX_SOURCE_BYTES:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"module {module}'s source is {len(data)} bytes, over the {MAX_SOURCE_BYTES} cap",
            {"module": module, "size_bytes": len(data), "cap_bytes": MAX_SOURCE_BYTES},
        )
    root_spec = importlib.util.find_spec(top)
    locations = list(root_spec.submodule_search_locations or ()) if root_spec else []
    try:
        path = origin.relative_to(Path(locations[0]).resolve()).as_posix() if locations else origin.name
    except ValueError:
        path = origin.name
    return {
        "schema_version": 1,
        "module": module,
        "path": str(PurePosixPath(path)),
        "source": data.decode("utf-8"),
        "versions": _versions(),
    }


__all__ = ["MAX_SOURCE_BYTES", "read_source"]
