# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LogSettings: how the gateway logs (KHAI_LOG_*), a child of AppConfig."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from khai.core.errors import ValidationError

DEFAULT_LOG_LEVEL = "INFO"


class LogFormat(str, Enum):
    """``text`` for reading in a terminal, ``json`` for one JSON object per line."""

    TEXT = "text"
    JSON = "json"


@dataclass(frozen=True, kw_only=True)
class LogSettings:
    """``KHAI_LOG_LEVEL``: the level of every logger; ``KHAI_LOG_FORMAT``: ``text`` or ``json``;
    ``KHAI_LOG_LEVELS``: per-logger levels, ``name=LEVEL`` pairs separated by commas (for example
    ``khai.harness.planning=DEBUG,uvicorn.access=WARNING``)."""

    level: str = DEFAULT_LOG_LEVEL
    format: LogFormat = LogFormat.TEXT
    levels: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "LogSettings":
        level = _level(environment.get("KHAI_LOG_LEVEL", "").strip() or DEFAULT_LOG_LEVEL)
        raw_format = environment.get("KHAI_LOG_FORMAT", "").strip().lower() or LogFormat.TEXT.value
        try:
            log_format = LogFormat(raw_format)
        except ValueError:
            raise ValidationError("invalid_log_setting", "KHAI_LOG_FORMAT must be text or json") from None
        levels = {}
        pairs = (item.strip() for item in environment.get("KHAI_LOG_LEVELS", "").split(","))
        for pair in filter(None, pairs):
            name, separator, value = (part.strip() for part in pair.partition("="))
            if not separator or not name:
                raise ValidationError("invalid_log_setting", "KHAI_LOG_LEVELS takes name=LEVEL pairs")
            levels[name] = _level(value)
        return cls(level=level, format=log_format, levels=levels)


def _level(name: str) -> str:
    level = name.upper()
    if not isinstance(logging.getLevelName(level), int):
        raise ValidationError("invalid_log_setting", f"Unknown log level: {name}", {"level": name})
    return level
