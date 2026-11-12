# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one lazy loader: plug-ins and declarations name code by a ``"package.module:attribute"``
reference string instead of importing it, and ``load`` resolves the reference when it is used.
``optional_module`` probes an optional library without making its presence an import-time
guarantee. Nothing else in the CV packages calls ``importlib`` for our code or optional
libraries.
"""

import importlib
from types import ModuleType
from typing import Any


def load(reference: str, *, package: str | None = None) -> Any:
    """Resolve ``reference`` — ``"package.module"`` or ``"package.module:attribute"`` — to the
    module or the named attribute. ``package`` anchors a relative module name (``".scripts.x"``),
    as ``importlib.import_module`` does. ``ImportError`` names the reference when it cannot be
    loaded.
    """
    module_name, _, attribute = reference.partition(":")
    try:
        module = importlib.import_module(module_name, package=package)
    except ImportError as error:
        message = f"cannot load {reference!r}: {error}"
        if isinstance(error, ModuleNotFoundError):
            raise ModuleNotFoundError(message, name=error.name, path=error.path) from error
        raise ImportError(message) from error
    if not attribute:
        return module
    try:
        return getattr(module, attribute)
    except AttributeError as error:
        raise ImportError(f"cannot load {reference!r}: module has no attribute {attribute!r}") from error


def optional_module(name: str) -> ModuleType | None:
    """``importlib.import_module(name)``, or ``None`` when the module is not installed. A module
    that exists but fails inside its own import still raises.
    """
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        missing = error.name or ""
        if name == missing or name.startswith(f"{missing}."):
            return None
        raise
