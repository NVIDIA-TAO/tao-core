# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal .env file parsing; values are never logged and nothing is read at import time."""

import os
import re
from collections.abc import Mapping, MutableMapping
from pathlib import Path

from khai.core.errors import ValidationError

_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines; blank lines and ``#`` comments are ignored.

    Supports an optional ``export`` prefix and single or double quoted values. There is
    no variable interpolation or escape processing. Errors name the line number only,
    because a malformed line may contain a secret.
    """
    values: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or _KEY_PATTERN.fullmatch(key) is None:
            raise ValidationError(
                "invalid_env_file", "Expected KEY=VALUE on every non-comment line", {"line": number}
            )
        values[key] = _unquote(value.strip())
    return values


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    comment = value.find(" #")
    return value[:comment].rstrip() if comment != -1 else value


def load_dotenv_file(path: Path) -> dict[str, str]:
    """Read and parse an env file; a missing file is an error, so callers decide to skip it."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        raise ValidationError("env_file_unreadable", "The env file could not be read") from None
    return parse_dotenv(text)


def load_settings_file(environment: Mapping[str, str]) -> dict[str, str]:
    """The values of the settings file, ``KHAI_ENV_FILE`` or else ``.env`` in the current folder; none when
    there is no such file."""
    path = Path(environment.get("KHAI_ENV_FILE", ".env"))
    return load_dotenv_file(path) if path.is_file() else {}


def apply_dotenv(values: dict[str, str], environ: MutableMapping[str, str] = os.environ) -> None:
    """Add file values to the environment without overriding variables that are already set."""
    for key, value in values.items():
        environ.setdefault(key, value)
