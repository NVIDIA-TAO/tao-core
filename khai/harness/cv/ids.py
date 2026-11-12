# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identifier helpers: ``<prefix>_<hex>`` ids whose prefix (``vocab.IdPrefix``) keeps run and command
identities distinct.
"""

import re
from uuid import uuid4

_HEX_DIGITS = 32  # a uuid4 in hex
_PREFIX = re.compile(r"[a-z][a-z0-9]*")


def new_id(prefix: str) -> str:
    """``<prefix>_<32 hex>`` from a random UUID (e.g. ``run_``, ``cmd_``); ``ValueError`` unless the
    prefix is lowercase letters and digits, starting with a letter.
    """
    if _PREFIX.fullmatch(prefix) is None:
        raise ValueError("An id prefix is lowercase letters and digits, starting with a letter")
    return f"{prefix}_{uuid4().hex}"


def id_pattern(prefix: str) -> str:
    """The regular expression matching the identifiers ``new_id(prefix)`` makes."""
    return rf"{re.escape(prefix)}_[0-9a-f]{{{_HEX_DIGITS}}}"
