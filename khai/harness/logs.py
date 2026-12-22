# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured log events with correlation fields.

Code binds the ids of the work it is doing for as long as it does it (``with bind(session_id=…,
plan_id=…)``); every log record emitted meanwhile carries them, through ``CorrelationFilter``.
``log_event`` writes one fact as a record whose message is a fixed event name (``turn.end``,
``tool.call``…) and whose fields are the facts. ``JsonFormatter`` and ``TextFormatter`` render
records with their fields; the application installs one of them at start.

Bound ids follow the work into ``asyncio`` tasks, ``asyncio.to_thread`` and
``asyncio.run_coroutine_threadsafe`` (the coroutine runs in a copy of the caller's context, so the
scheduler's automatic chat turn carries its plan's ids). A plan reaches the plan executor as data
through the scheduler's round, so the executor binds the plan's ids itself.

Records never carry prompts, tool arguments, tool results or keys. The CV service logs, with
secret-looking text masked: each drafted task (as given and as completed), why it refused a task,
plan or revision call (with the task or change it was given), an approved plan's record and each
Job's arguments (bounded).
"""

import json
import logging
import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Protocol

FIELDS_ATTRIBUTE = "khai_fields"
_EVENT_FIELDS_ATTRIBUTE = "khai_event_fields"
_BOUND: ContextVar[Mapping[str, Any]] = ContextVar("khai_log_fields", default=MappingProxyType({}))

_SECRET = re.compile(
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)[\"']?\s*[=:]\s*)(?:bearer\s+)?\S+|bearer\s+\S+"
    r"|sk-[\w-]{8,}|nvapi-[\w-]{8,}|hf_[A-Za-z0-9]{8,}"
)
_URL_QUERY = re.compile(r"(https?://[^\s?#\"'<>]+)\?[^\s\"'<>]*")


def mask_secrets(text: str) -> str:
    """Mask recognizable credentials and signed URL query strings in display text."""
    text = _URL_QUERY.sub(r"\1?[redacted]", text)
    return _SECRET.sub(lambda match: f"{match.group(1) or ''}[redacted]", text)


@contextmanager
def bind(**fields: Any) -> Iterator[None]:
    """Add ``fields`` (None values are skipped) to every record logged inside the block."""
    added = {name: value for name, value in fields.items() if value is not None}
    token = _BOUND.set(MappingProxyType({**_BOUND.get(), **added}))
    try:
        yield
    finally:
        _BOUND.reset(token)


def log_event(
    logger: logging.Logger, event: str, /, *, level: int = logging.INFO, **fields: Any
) -> None:
    """Log the fact ``event`` with its ``fields`` (None values are skipped)."""
    facts = {name: value for name, value in fields.items() if value is not None}
    logger.log(level, event, extra={_EVENT_FIELDS_ATTRIBUTE: facts})


class Notice(Protocol):
    """A fact to log that names its own event and level (``khai.core.llm.retry.RetryNotice``)."""

    @property
    def event(self) -> str: ...

    @property
    def level(self) -> int: ...

    @property
    def fields(self) -> Mapping[str, Any]: ...


def notice_logger(logger: logging.Logger, /, **fields: Any) -> Callable[[Notice], None]:
    """A callback that logs each notice it gets (``log_event`` with the notice's event, level and
    fields) together with ``fields``: for example ``with_retries``' ``on_retry``, which logs a
    model call's ``llm.retry`` and ``llm.retries_exhausted``."""

    def log(notice: Notice) -> None:
        log_event(logger, notice.event, level=notice.level, **fields, **notice.fields)

    return log


def elapsed_ms(started: float) -> int:
    """Milliseconds since ``started`` (a ``time.monotonic()`` value)."""
    return round((time.monotonic() - started) * 1000)


class CorrelationFilter(logging.Filter):
    """Attach the bound fields and the event's own fields to each record (``record.khai_fields``).

    Install it on the handlers: it runs in the thread that logs, where the bound fields are.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        setattr(
            record,
            FIELDS_ATTRIBUTE,
            {**_BOUND.get(), **getattr(record, _EVENT_FIELDS_ATTRIBUTE, {})},
        )
        return True


def _fields(record: logging.LogRecord) -> Mapping[str, Any]:
    return getattr(record, FIELDS_ATTRIBUTE, {})


class JsonFormatter(logging.Formatter):
    """One JSON object per record: time, level, logger, thread, message, the fields, and the
    exception's traceback if any."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "thread": record.threadName,
            "message": record.getMessage(),
            **_fields(record),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


class TextFormatter(logging.Formatter):
    """``time level logger [thread] message key=value …`` for reading in a terminal."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)s %(name)s [%(threadName)s] %(message)s")

    def formatMessage(self, record: logging.LogRecord) -> str:
        pairs = " ".join(f"{name}={_text(value)}" for name, value in _fields(record).items())
        line = super().formatMessage(record)
        return f"{line} {pairs}" if pairs else line


def _text(value: Any) -> str:
    if isinstance(value, str) and value and not any(char.isspace() or char == '"' for char in value):
        return value
    return json.dumps(value, default=str)
