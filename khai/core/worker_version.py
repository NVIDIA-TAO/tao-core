# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The version of the worker service, which a worker tells the gateway when it registers.

The gateway uses only workers of its own version. Any other one is outdated: it gets no work until a
person upgrades it.

Raise the version when the source of the worker service changes: from ``v1.0`` to ``v1.1``, once for each
merge request. ``khai/AGENTS.md`` lists the files ("Worker service version"), and
``tests/integrations/unit/test_worker_version.py`` fails when one of them has changed. This module uses the
standard library only, because the installer of the worker reads it before any environment exists.
"""

import re

WORKER_SERVICE_VERSION = "v1.1"

MAX_VERSION_CHARS = 32
_VERSION = re.compile(r"v(\d{1,6})\.(\d{1,6})")


def is_newer(version: str | None, than: str = WORKER_SERVICE_VERSION) -> bool:
    """Whether ``version`` is a later one than ``than``; False when one of them is no version."""
    one, other = (_VERSION.fullmatch(text or "") for text in (version, than))
    if one is None or other is None:
        return False
    return tuple(map(int, one.groups())) > tuple(map(int, other.groups()))


__all__ = ["MAX_VERSION_CHARS", "WORKER_SERVICE_VERSION", "is_newer"]
