# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text and JSON that may be shown or logged: secrets masked, long values cut.

A program's output, a request's arguments and an error's text can hold a key or a signed URL. Whatever KHAI
logs, saves with a plan or shows in the chat goes through these functions first.
"""

import json
import re
from collections.abc import Mapping
from typing import Any

# A failed Job's error ends with the last lines of its output (its traceback), bounded.
LOG_TAIL_LINES = 12
LOG_TAIL_CHARS = 1500
SECRET = re.compile(  # an ``Authorization: Bearer <token>`` header loses its token, not just "Bearer"
    r"(?i)((?:api[_-]?key|token|secret|password|authorization)[\"']?\s*[=:]\s*"
    r"|--(?:api[_-]?key|token|secret|password)\s+)"
    r"""(?:bearer\s+)?(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\S+)|bearer\s+\S+"""
    r"|sk-[\w-]{8,}|nvapi-[\w-]{8,}|hf_[A-Za-z0-9]{8,}"
)
# A URL's query: a signed download URL carries its credentials there (NGC's, Hugging Face's, S3's).
URL_QUERY = re.compile(r"(https?://[^\s?#\"'<>]+)\?[^\s\"'<>]*")
# A Job's arguments in its log line (``loggable``): a longer string is cut, a longer list keeps its first
# items and counts the rest, and a nested value still longer as JSON is replaced by its size. Most
# Jobs' arguments are a few kilobytes; a component Job's inline request can be megabytes.
LOGGED_STRING_CHARS = 500
LOGGED_LIST_ITEMS = 10
LOGGED_VALUE_CHARS = 8000


def mask_secrets(text: str) -> str:
    """``text`` with secret-looking values (``SECRET``) and every URL's query string masked."""
    text = URL_QUERY.sub(r"\1?[redacted]", text)
    return SECRET.sub(lambda match: f"{match.group(1) or ''}[redacted]", text)


def masked_json(value: Any) -> Any:
    """A JSON value with the secrets of each of its strings masked (``mask_secrets``)."""
    if isinstance(value, str):
        return mask_secrets(value)
    if isinstance(value, Mapping):
        return {key: masked_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [masked_json(item) for item in value]
    return value


def masked_tail(text: str) -> str:
    """The last non-empty lines of a Job's output joined by `` | ``, bounded, secrets masked
    (``mask_secrets``)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return mask_secrets(" | ".join(lines[-LOG_TAIL_LINES:])[-LOG_TAIL_CHARS:])


def loggable(value: Any) -> Any:
    """A Job's JSON arguments bounded for its log line, each string's secrets masked (``mask_secrets``):
    a string cut at ``LOGGED_STRING_CHARS``, a list cut to its first ``LOGGED_LIST_ITEMS`` items and a
    count of the rest, and a nested value still longer than ``LOGGED_VALUE_CHARS`` as JSON replaced by
    its size. A mapping at the top keeps every key. The Job's ``job.json`` keeps the whole value."""
    return _bounded(value, nested=False)


def _bounded(value: Any, nested: bool = True) -> Any:
    if isinstance(value, str):
        value = mask_secrets(value)
        if len(value) <= LOGGED_STRING_CHARS:
            return value
        return f"{value[:LOGGED_STRING_CHARS]}…<{len(value)} chars>"
    if isinstance(value, Mapping):
        bounded: Any = {str(key): _bounded(item) for key, item in value.items()}
    elif isinstance(value, (list, tuple)):
        bounded = [_bounded(item) for item in value[:LOGGED_LIST_ITEMS]]
        if len(value) > LOGGED_LIST_ITEMS:
            bounded.append(f"<{len(value) - LOGGED_LIST_ITEMS} more items>")
    else:
        return value
    size = len(json.dumps(bounded, default=str))
    return bounded if not nested or size <= LOGGED_VALUE_CHARS else f"<{size} chars>"


__all__ = [
    "LOGGED_LIST_ITEMS",
    "LOGGED_STRING_CHARS",
    "LOGGED_VALUE_CHARS",
    "SECRET",
    "URL_QUERY",
    "loggable",
    "mask_secrets",
    "masked_json",
    "masked_tail",
]
