# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Older tool results are cleared from a run's requests, so a long tool chain stays small.

A run that writes code, runs scripts and reads logs would otherwise resend every result on every
model call. ``request_exchange`` gives the exchange as the next request carries it: the newest
tool results whole, older ones replaced by a short stub, every skill the run loaded whole; once
compaction has summarized the run's earlier exchange, only its ``KEEP_SKILL_READS`` newest skill
reads. It changes only the request: the run's stored exchange (checkpoints, the invocation record,
compaction's source) stays complete.
"""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from khai.core.contracts.llm import Message, Role
from khai.core.contracts.tools import ToolCall, ToolResult
from khai.harness.skills import SKILL_LOAD

CLEARED = "Cleared to save context. Call the tool again if you need this result."
LONG_ARGUMENT_CHARS = 1000
KEEP_SKILL_READS = 2  # skill reads kept whole once compaction has summarized the earlier exchange


def request_exchange(exchange: tuple[Message, ...], summarized: int, keep: int | None) -> tuple[Message, ...]:
    """The run's ``exchange`` as its next request carries it, after its first ``summarized``
    messages were replaced by a summary (0: none).

    With no summary, every skill read stays whole (``clear_old_tool_results``). After one, only the
    ``KEEP_SKILL_READS`` newest skill reads do: one that was summarized comes back right after the
    summary, as an assistant message holding just its ``skill_load`` call, followed by its result.
    """
    if not summarized:
        return clear_old_tool_results(exchange, keep)
    tail = exchange[summarized:]
    carried = _skill_reads(exchange[:summarized], tail)
    return clear_old_tool_results((*carried, *tail), keep, KEEP_SKILL_READS)


def clear_old_tool_results(
    exchange: tuple[Message, ...], keep: int | None, keep_skills: int | None = None
) -> tuple[Message, ...]:
    """``exchange`` as the model sees it: the newest ``keep`` tool results whole, older ones cleared.

    - A cleared result keeps its call id, so every call still has its result. A success becomes
      ``{"cleared": ...}``; a failure keeps its kind and message and loses its details.
    - The call of a cleared result loses its long string arguments (over ``LONG_ARGUMENT_CHARS``:
      generated code, scripts, file contents); its other arguments stay. Calls whose assistant
      message carries a provider continuation are left whole.
    - ``skill_load`` results are not counted against ``keep``. Only the newest successful load of
      each skill file stays whole (an older copy of it is cleared), and with ``keep_skills`` only
      the newest ``keep_skills`` of those; a failed load stays.

    ``keep=None`` keeps every other result; with ``keep_skills=None`` too, the exchange is unchanged.
    """
    if keep is None and keep_skills is None:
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
            key = _skill_key(call)
            fresh = key not in loaded and (keep_skills is None or len(loaded) < keep_skills)
            if not result.ok or fresh:
                kept.add(result.call_id)
            if result.ok:
                loaded.add(key)
        elif keep is None or keep > 0:
            kept.add(result.call_id)
            keep = None if keep is None else keep - 1
    cleared = {message.tool_result.call_id for message in exchange if message.tool_result is not None} - kept
    if not cleared:
        return exchange
    return tuple(_clear(message, cleared) for message in exchange)


def _skill_reads(summarized: tuple[Message, ...], tail: tuple[Message, ...]) -> tuple[Message, ...]:
    """The successful skill reads in ``summarized`` that are among the run's ``KEEP_SKILL_READS``
    newest (a newer read of the same file in ``tail`` replaces one), oldest first, each as its call
    alone in an assistant message followed by its result."""
    calls = {call.call_id: call for message in (*summarized, *tail) for call in message.tool_calls}
    keys: list[tuple[Any, Any]] = []
    carried: list[Message] = []
    for in_summary, message in (
        *((False, message) for message in reversed(tail)),
        *((True, message) for message in reversed(summarized)),
    ):
        result = message.tool_result
        call = None if result is None or not result.ok else calls.get(result.call_id)
        if call is None or call.name != SKILL_LOAD or _skill_key(call) in keys:
            continue
        keys.append(_skill_key(call))
        if in_summary:
            carried[:0] = (Message(role=Role.ASSISTANT, tool_calls=(call,)), message)
        if len(keys) == KEEP_SKILL_READS:
            break
    return tuple(carried)


def _skill_key(call: ToolCall) -> tuple[Any, Any]:
    arguments = call.arguments or {}
    return arguments.get("name"), arguments.get("file")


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
