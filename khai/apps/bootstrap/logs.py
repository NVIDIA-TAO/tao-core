# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the gateway's logging: one stderr handler with the harness's correlation fields."""

import logging.config

from khai.harness.logs import CorrelationFilter, JsonFormatter, TextFormatter

from khai.apps.config.logs import LogFormat, LogSettings

_FORMATTERS = {LogFormat.TEXT: TextFormatter, LogFormat.JSON: JsonFormatter}


def configure_logging(settings: LogSettings) -> None:
    """Send every logger's records (uvicorn's too) to stderr, in the configured format, at the
    configured levels."""
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "filters": {"correlation": {"()": CorrelationFilter}},
            "formatters": {"khai": {"()": _FORMATTERS[settings.format]}},
            "handlers": {
                "stderr": {
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stderr",
                    "formatter": "khai",
                    "filters": ["correlation"],
                }
            },
            "root": {"level": settings.level, "handlers": ["stderr"]},
            "loggers": {name: {"level": level} for name, level in settings.levels.items()},
        }
    )
