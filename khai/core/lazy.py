# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The lazy API table every ``api`` module shares: each public name imports its module on first
use (PEP 562), so importing one name loads only that name's module.
"""

import importlib
import sys
from collections.abc import Callable, Mapping
from typing import Any


def lazy_exports(module_name: str, names: Mapping[str, tuple[str, str]]) -> Callable[[str], Any]:
    """A ``__getattr__`` for ``module_name``: ``names`` maps a public name to ``(module, attribute)``;
    ``*module*`` names the module itself, and a missing attribute falls back to the submodule
    ``<module>.<attribute>`` (the API names a package)."""

    def __getattr__(name: str) -> Any:
        """The API name ``name``, imported from its module on first use (PEP 562)."""
        if name not in names:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        module, attribute = names[name]
        found = importlib.import_module(module)
        value = found if attribute == "*module*" else getattr(found, attribute, None)
        if value is None:  # a submodule the API names (``from khai.op import tasks``)
            value = importlib.import_module(f"{module}.{attribute}")
        sys.modules[module_name].__dict__[name] = value
        return value

    return __getattr__
