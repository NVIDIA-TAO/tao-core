# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve administrator-supplied, read-only execution guides for CV-free gateways."""

import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from khai.core.errors import ValidationError
from khai.core.validation import schema_issues
from khai.harness.skills import SITE_SKILLS_SCHEMA

_MAX_SITE_BYTES = 1024 * 1024


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = dict(pairs)
    if len(pairs) != len(value):
        raise ValueError("Repeated key")
    return value


def site_skill_roots(environment: Mapping[str, str]) -> tuple[Path, ...]:
    """Read only the optional skills section of KHAI_WORK_DIR/site.json at configuration time."""
    raw = environment.get("KHAI_WORK_DIR", "").strip()
    if not raw:
        return ()
    work = Path(raw)
    if not work.is_absolute():
        raise ValidationError("invalid_config", "KHAI_WORK_DIR must be an absolute path")
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(work / "site.json", flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Expected a regular file")
            data = stream.read(_MAX_SITE_BYTES + 1)
            if len(data) > _MAX_SITE_BYTES:
                raise ValueError("Site file is too large")
        site = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    except FileNotFoundError:
        return ()
    except (OSError, ValueError, RecursionError):
        raise ValidationError(
            "invalid_config", "Expected site.json to be a regular UTF-8 JSON file up to 1 MiB with unique keys"
        ) from None

    if not isinstance(site, dict) or schema_issues(SITE_SKILLS_SCHEMA, site.get("skills", {})):
        raise ValidationError("invalid_config", "Expected site.json skills.extra to list skill folders")
    roots = []
    for name in site.get("skills", {}).get("extra", []):
        if name.strip() != name or work.is_relative_to(work / name) or "\\" in name:
            raise ValidationError("invalid_config", "Expected a dedicated folder in skills.extra")
        roots.append(work / name)
    return tuple(roots)
