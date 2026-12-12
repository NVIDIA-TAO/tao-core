# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Older tool results are cleared from a run's requests, so a long tool chain stays small.

A run that writes code, runs scripts and reads logs would otherwise resend every result on every
model call. ``request_exchange`` gives the exchange as the next request carries it: once it passes
a size, every tool result but the newest few is replaced by a short stub, all at once, and every
skill the run loaded stays whole; once compaction has summarized the run's earlier exchange, only
its ``KEEP_SKILL_READS`` newest skill reads. Clearing in one go, only at that size, keeps the
requests between two clears on one prefix, which the provider's prompt cache serves. It changes
only the request: the run's stored exchange (checkpoints, the invocation record, compaction's
source) stays complete.
"""

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from khai.core.contracts.llm import Message, Role
from khai.core.contracts.tools import ToolCall, ToolResult
from khai.harness.skills import SKILL_LOAD

CLEARED = "Cleared to save context. Call the tool again if you need this result."
LONG_ARGUMENT_CHARS = 1000
KEEP_SKILL_READS = 2  # skill reads kept whole once compaction has summarized the earlier exchange


def request_exchange(
    exchange: tuple[Message, ...], summarized: int, keep: int | None, clear_at: int = 0
) -> tuple[Message, ...]:
    """The run's ``exchange`` as its next request carries it, after its first ``summarized``
    messages were replaced by a summary (0: none), clearing at ``clear_at`` tokens
    (``clear_old_tool_results``).

    With no summary, every skill read stays whole. After one, only the ``KEEP_SKILL_READS`` newest
    skill reads do: one that was summarized comes back right after the summary, as an assistant
    message holding just its ``skill_load`` call, followed by its result.
    """
    if not summarized:
        return clear_old_tool_results(exchange, keep, clear_at=clear_at)
    tail = exchange[summarized:]
    carried = _skill_reads(exchange[:summarized], tail)
    return clear_old_tool_results((*carried, *tail), keep, KEEP_SKILL_READS, clear_at)


def clear_old_tool_results(
    exchange: tuple[Message, ...], keep: int | None, keep_skills: int | None = None, clear_at: int = 0
) -> tuple[Message, ...]:
    """``exchange`` as the model sees it, its older tool results cleared in batches.

    - Each request the run made (before each assistant message) and the next one (at the end)
      carries the exchange so far. When that passes ``clear_at`` tokens (``_tokens``, a rough
      count) and at least ``keep`` results came since the last clear, every tool result in it but
      the newest ``keep`` is cleared at once, and stays cleared in every later request. So each
      clear removes at least ``keep`` results, and the requests between two clears share their
      prefix. With ``clear_at=0`` every request clears: only the newest ``keep`` stay whole.
    - A cleared result keeps its call id, so every call still has its result. A success becomes
      ``{"cleared": ...}``; a failure keeps its kind and message and loses its details.
    - The call of a cleared result loses its long string arguments (over ``LONG_ARGUMENT_CHARS``:
      generated code, scripts, file contents); its other arguments stay. Calls whose assistant
      message carries a provider continuation are left whole.
    - ``skill_load`` results are not counted against ``keep`` and never cleared by size. Only the
      newest successful load of each skill file stays whole (an older copy of it is cleared), and
      with ``keep_skills`` only the newest ``keep_skills`` of those; a failed load stays.

    ``keep=None`` keeps every other result; with ``keep_skills=None`` too, the exchange is unchanged.
    """
    if keep is None and keep_skills is None:
        return exchange
    calls = {call.call_id: call for message in exchange for call in message.tool_calls}
    skills: set[str] = set()
    kept: set[str] = set()
    loaded: set[tuple[Any, Any]] = set()
    for message in reversed(exchange):
        result = message.tool_result
        call = None if result is None else calls.get(result.call_id)
        if call is None or call.name != SKILL_LOAD:
            continue
        skills.add(result.call_id)
        key = _skill_key(call)
        if not result.ok or (key not in loaded and (keep_skills is None or len(loaded) < keep_skills)):
            kept.add(result.call_id)
        if result.ok:
            loaded.add(key)
    cleared = skills - kept
    if keep is not None:
        cleared = _cleared_by_size(exchange, skills, cleared, keep, clear_at)
    if not cleared:
        return exchange
    return tuple(_clear(message, cleared) for message in exchange)


def _cleared_by_size(
    exchange: tuple[Message, ...], skills: set[str], cleared: set[str], keep: int, clear_at: int
) -> set[str]:
    """``cleared`` and the results the run's requests cleared by size, replayed from the start:
    the same exchange always gives the same clears."""
    cleared = set(cleared)
    results: list[str] = []  # the non-skill results so far, oldest first
    fresh = size = 0  # results since the last clear; tokens of the exchange so far, as carried
    for index in range(len(exchange) + 1):
        at_request = index == len(exchange) or exchange[index].role is Role.ASSISTANT
        if at_request and size > clear_at and len(results) > keep and (fresh >= keep or clear_at == 0):
            cleared.update(results[: len(results) - keep])
            fresh, size = 0, sum(_tokens(_clear(message, cleared)) for message in exchange[:index])
        if index < len(exchange):
            message = exchange[index]
            size += _tokens(_clear(message, cleared))
            if message.tool_result is not None and message.tool_result.call_id not in skills:
                results.append(message.tool_result.call_id)
                fresh += 1
    return cleared


def _tokens(message: Message) -> int:
    """A rough count of the tokens ``message`` adds to a request: a quarter of its characters."""
    return len(json.dumps(message.to_dict(), default=str)) // 4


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
