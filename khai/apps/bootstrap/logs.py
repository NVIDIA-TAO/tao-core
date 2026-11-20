# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Install the gateway's logging: one stderr handler with the harness's correlation fields."""

import logging
import logging.config
import re

from khai.harness.logs import CorrelationFilter, JsonFormatter, TextFormatter

from khai.apps.config.logs import LogFormat, LogSettings

_FORMATTERS = {LogFormat.TEXT: TextFormatter, LogFormat.JSON: JsonFormatter}
ACCESS_LOGGER = "uvicorn.access"
# The routes an open chat polls every few seconds (khai.apps ``cli/main.py`` ``ChatView.watch``): its
# messages and its plans' live progress. A successful poll's access line is logged at DEBUG instead of
# INFO (``PollAccessFilter``).
POLLED_ROUTES = (re.compile(r"/v1/sessions/[^/?]+/messages"), re.compile(r"/v1/sessions/[^/?]+/progress"))
_ACCESS_ARGUMENTS = 5  # uvicorn's access line: client, method, path with query, HTTP version, status
_ERROR_STATUS = 400


class PollAccessFilter(logging.Filter):
    """Demote the access line of a successful poll (a ``GET`` of a ``POLLED_ROUTES`` route answered
    below 400) to DEBUG, so it is written only while ``uvicorn.access`` logs DEBUG
    (``KHAI_LOG_LEVELS=uvicorn.access=DEBUG``). Every other request, and a poll that failed, keeps
    its INFO line."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not _successful_poll(record):
            return True
        record.levelno, record.levelname = logging.DEBUG, logging.getLevelName(logging.DEBUG)
        return logging.getLogger(record.name).isEnabledFor(logging.DEBUG)


def _successful_poll(record: logging.LogRecord) -> bool:
    arguments = record.args
    if not isinstance(arguments, tuple) or len(arguments) != _ACCESS_ARGUMENTS:
        return False
    _, method, path, _, status = arguments
    if method != "GET" or not isinstance(path, str) or type(status) is not int:
        return False
    route = path.partition("?")[0]
    return status < _ERROR_STATUS and any(pattern.fullmatch(route) for pattern in POLLED_ROUTES)


def configure_logging(settings: LogSettings) -> None:
    """Send every logger's records (uvicorn's too) to stderr, in the configured format, at the
    configured levels; a successful poll's access line only at DEBUG (``PollAccessFilter``)."""
    loggers = {name: {"level": level} for name, level in settings.levels.items()}
    # uvicorn's access lines reach the stderr handler through the root logger, at the configured level.
    access_level = settings.levels.get(ACCESS_LOGGER, logging.getLevelName(logging.NOTSET))
    loggers[ACCESS_LOGGER] = {"level": access_level, "filters": ["polls"], "propagate": True}
    access = logging.getLogger(ACCESS_LOGGER)
    for installed in [item for item in access.filters if isinstance(item, PollAccessFilter)]:
        access.removeFilter(installed)  # dictConfig adds filters without removing earlier ones
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "filters": {"correlation": {"()": CorrelationFilter}, "polls": {"()": PollAccessFilter}},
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
            "loggers": loggers,
        }
    )
