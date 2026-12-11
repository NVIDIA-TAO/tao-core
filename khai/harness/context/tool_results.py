# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Older tool results are cleared from a run's requests, so a long tool chain stays small.

A run that writes code, runs scripts and reads logs would otherwise resend every result on every
model call. ``clear_old_tool_results`` keeps the newest results whole and replaces older ones with
a short stub. It changes only the request: the run's stored exchange (checkpoints, the invocation
record, compaction's source) stays complete.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from khai.core.contracts.llm import Message
from khai.core.contracts.tools import ToolCall, ToolResult
from khai.harness.skills import SKILL_LOAD

CLEARED = "Cleared to save context. Call the tool again if you need this result."
LONG_ARGUMENT_CHARS = 1000


def clear_old_tool_results(exchange: tuple[Message, ...], keep: int | None) -> tuple[Message, ...]:
    """``exchange`` as the model sees it: the newest ``keep`` tool results whole, older ones cleared.

    - A cleared result keeps its call id, so every call still has its result. A success becomes
      ``{"cleared": ...}``; a failure keeps its kind and message and loses its details.
    - The call of a cleared result loses its long string arguments (over ``LONG_ARGUMENT_CHARS``:
      generated code, scripts, file contents); its other arguments stay. Calls whose assistant
      message carries a provider continuation are left whole.
    - ``skill_load`` results are neither counted nor cleared, except that only the newest
      successful load of each skill file is kept: an older copy of it is cleared.

    ``keep=None`` returns the exchange unchanged.
    """
    if keep is None:
        return exchange
    calls = {call.call_id: call for message in exchange for call in message.tool_calls}
    kept: set[str] = set()
    loaded: set[tuple[Any, Any]] = set()
    for message in reversed(exchange):
        result = message.tool_result
        if result is None:
            continue
        call = calls.get(result.call_id)
        if call is not None and call.name == SKILL_LOAD:
            key = (call.arguments or {}).get("name"), (call.arguments or {}).get("file")
            if not result.ok or key not in loaded:
                kept.add(result.call_id)
            if result.ok:
                loaded.add(key)
        elif keep > 0:
            kept.add(result.call_id)
            keep -= 1
    cleared = {message.tool_result.call_id for message in exchange if message.tool_result is not None} - kept
    if not cleared:
        return exchange
    return tuple(_clear(message, cleared) for message in exchange)


def _clear(message: Message, cleared: set[str]) -> Message:
    result = message.tool_result
    if result is not None:
        if result.call_id not in cleared:
            return message
        if result.ok:
            return Message.from_tool_result(ToolResult.succeeded(result.call_id, {"cleared": CLEARED}))
        failure = replace(result.failure, details={})
        return Message.from_tool_result(ToolResult.failed(result.call_id, failure))
    if message.continuation is not None or not any(call.call_id in cleared for call in message.tool_calls):
        return message
    return replace(
        message,
        tool_calls=tuple(_shorten(call) if call.call_id in cleared else call for call in message.tool_calls),
    )


def _shorten(call: ToolCall) -> ToolCall:
    if call.arguments is None:  # unparsed arguments: sent back as their raw text
        if len(call.raw_arguments) <= LONG_ARGUMENT_CHARS:
            return call
        return replace(call, raw_arguments=_marker(call.raw_arguments))
    return replace(call, arguments=_shorten_value(call.arguments))


def _shorten_value(value: Any) -> Any:
    if isinstance(value, str):
        return value if len(value) <= LONG_ARGUMENT_CHARS else _marker(value)
    if isinstance(value, Mapping):
        return {key: _shorten_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_shorten_value(item) for item in value]
    return value


def _marker(text: str) -> str:
    return f"[cleared: {len(text)} characters]"
