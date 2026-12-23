# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The guards an Intake reply passes before it is delivered: a turn that ended unusable, the one
forced re-run with ``cv_agent`` when Intake asked its own clarification before the service saw the
request, and the appends that deliver what the turn's own tools asked or refused — the
clarification's asks first, the refusal's dropped facts last (``guard_reply``).
"""


import logging
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from khai.core.contracts.llm import FinishReason, LLMTurn
from khai.core.errors import KhaiError, ProviderError
from khai.harness.agents.task_agent import empty_reply
from khai.harness.logs import log_event
from khai.harness.tools.loop import ToolLoopResult
from khai.harness.tools.registry import ToolContext

_LOGGER = logging.getLogger(__name__)

_ASK_DRAFT = "task_draft"
_PROPOSE = "plan_propose"
_CV_AGENT_TOOL = "cv_agent"
_FORCE_CV_AGENT: Mapping[str, Any] = {
    "type": "function",
    "function": {"name": _CV_AGENT_TOOL},
}


def guard_reply(text: str, agent_runs: tuple[Any, ...]) -> str:
    """The reply, the dropped asks and refusal facts of the turn's own tools appended: the
    clarification's asks first, the refusal's dropped facts last."""
    return _with_refusal(_with_clarification(text, agent_runs), agent_runs)


def unusable_reply(
    turn: LLMTurn, agent: str = "agent", max_output_tokens: int = 0
) -> KhaiError | None:
    """A turn the model must answer again: it asked for tools this agent does not offer, or
    returned no text."""
    if turn.tool_calls or turn.finish_reason is FinishReason.TOOL_USE:
        return ProviderError(
            "unexpected_tool_calls", "The model asked for tools, which this agent does not offer"
        )
    if not turn.text.strip():
        return empty_reply(agent, turn, max_output_tokens)
    return None


async def needs_cv_agent(
    session_id: str,
    answer: ToolLoopResult,
    context: ToolContext,
    allowed_tools: Any,
    proposal_pending: Callable[[str], Awaitable[bool]] | None,
) -> bool:
    """True when Intake wrote its own clarification before the service saw the request: the
    turn called no tool, created no plan, the session has no proposal waiting and the reply
    asks the user something. The turn is then re-run once with ``cv_agent`` forced, so the
    service's own ``ask_user`` is what the user gets asked."""
    if answer.exchange or context.created_plan_id is not None:
        return False
    if "?" not in (answer.turn.text or ""):
        return False
    if _CV_AGENT_TOOL not in {tool.name for tool in allowed_tools}:
        return False
    return proposal_pending is None or not await proposal_pending(session_id)


async def answer_with_cv_agent(
    reply: Callable[..., Awaitable[ToolLoopResult]],
    answer: ToolLoopResult,
    context: ToolContext,
    history: Any,
    text: str,
    window: int | None,
    summary: Any,
    session_id: str,
) -> ToolLoopResult:
    """The turn's second and only retry, its first model call forced to the ``cv_agent``
    tool — the original answer when the forced call fails or still ends unusable."""
    try:
        forced = await reply(
            context, history, text, window, summary=summary, tool_choice=_FORCE_CV_AGENT
        )
    except KhaiError as error:
        _LOGGER.warning(
            "turn %s: forcing %s failed, delivering the original reply: %s (%s)",
            session_id,
            _CV_AGENT_TOOL,
            error.info.message,
            error.info.code,
        )
        return answer
    if unusable_reply(forced.turn) is not None:
        _LOGGER.warning(
            "turn %s: the forced %s call answered unusable, delivering the original reply",
            session_id,
            _CV_AGENT_TOOL,
        )
        return answer
    log_event(_LOGGER, "turn.cv_agent_forced", session_id=session_id)
    return forced


def _with_clarification(text: str, agent_runs: tuple[Any, ...]) -> str:
    """A draft that still needed answers ends the turn with every one of them asked: when the
    turn's last ``task_draft`` result carried ``ask_user`` and no proposal was recorded after it,
    the reply must name every item — the model may rephrase, but an item it left out is appended
    as the draft's own ``ask_user`` message (a blank line before it)."""
    ask = _last_ask_user(agent_runs)
    if ask is None:
        return text
    if all(label in text for label in _ask_labels(ask)):
        return text
    return f"{text}\n\n{ask}"


def _last_ask_user(agent_runs: tuple[Any, ...]) -> str | None:
    """The ``ask_user`` of the turn's last ``task_draft`` result, unless a ``plan_propose``
    succeeded after it."""
    found: tuple[int, int, str] | None = None
    results = []
    for run_index, run in enumerate(agent_runs):
        names = {
            call.call_id: call.name
            for message in run.messages
            for call in (message.tool_calls or ())
        }
        for msg_index, message in enumerate(run.messages):
            result = message.tool_result
            if result is None:
                continue
            name = names.get(result.call_id)
            if name == _ASK_DRAFT:
                ask = _ask_user_of(result)
                if ask:
                    found = (run_index, msg_index, ask)
            results.append((run_index, msg_index, name, result.ok))
    if found is None:
        return None
    if any(
        name == _PROPOSE and ok and (run_index, msg_index) > found[:2]
        for run_index, msg_index, name, ok in results
    ):
        return None
    return found[2]


def _ask_user_of(result: Any) -> str | None:
    """The draft result's ``ask_user``, whichever of its success output or refusal details
    carries it."""
    seen = [result.output, result.failure.details if result.failure else None]
    while seen:
        node = seen.pop()
        if isinstance(node, Mapping):
            ask = node.get("ask_user")
            if isinstance(ask, str) and ask.strip():
                return ask
            seen.extend(node.values())
    return None


def _ask_labels(ask: str) -> tuple[str, ...]:
    """Each item's label in an ``ask_user`` message: the field of a ``- field: detail`` line, the
    issue's message otherwise."""
    labels = []
    for line in ask.splitlines():
        if not line.startswith("- "):
            continue
        body = line[2:]
        field, separator, _ = body.partition(":")
        if separator and re.fullmatch(r"[A-Za-z0-9_.-]+", field):
            labels.append(field)
        else:
            labels.append(body.split(" (fields:")[0].rstrip())
    return tuple(labels)


def _with_refusal(text: str, agent_runs: tuple[Any, ...]) -> str:
    """A refused draft or proposal ends the turn with every issue's facts delivered: when the
    turn's last ``task_draft``/``plan_propose`` result was a refusal, the reply must carry each
    issue's key facts — the counts, the example ids or file names, the paths, the options. The
    refusal's own message for an issue it dropped is appended (a blank line before them)."""
    messages = _last_refusal_messages(agent_runs)
    dropped = [message for message in messages if _facts_dropped(message, text)]
    if not dropped:
        return text
    return f"{text}\n\n" + "\n".join(f"- {message}" for message in dropped)


def _last_refusal_messages(agent_runs: tuple[Any, ...]) -> tuple[str, ...]:
    """The issue messages of the turn's last ``task_draft``/``plan_propose`` result when it was a
    refusal; none when it succeeded or a later one did — the reply is about that one then."""
    last: Any = None
    for run in agent_runs:
        names = {
            call.call_id: call.name
            for message in run.messages
            for call in (message.tool_calls or ())
        }
        for message in run.messages:
            result = message.tool_result
            if result is not None and names.get(result.call_id) in (_ASK_DRAFT, _PROPOSE):
                last = result
    if last is None or last.ok or last.failure is None:
        return ()
    return tuple(_issue_messages(last.failure.details))


def _issue_messages(details: Any) -> list[str]:
    """The refusal issues' messages, wherever the failure's details nest them: each issue's
    ``message`` (the issue itself when it is a line already)."""
    seen = [details]
    while seen:
        node = seen.pop()
        if isinstance(node, Mapping):
            issues = node.get("issues")
            if isinstance(issues, (list, tuple)):
                return [
                    issue["message"] if isinstance(issue, Mapping) else str(issue)
                    for issue in issues
                    if (isinstance(issue, Mapping) and issue.get("message"))
                    or isinstance(issue, str)
                ]
            seen.extend(node.values())
    return []


_QUOTED_FACT = re.compile(r"'([^'\n]+)'")
_FACT_WORD = re.compile(r"[A-Za-z0-9][\w./+*-]*")


def _facts_dropped(message: str, text: str) -> bool:
    """Whether the reply leaves out a key fact of the issue's message."""
    facts = _key_facts(message)
    return bool(facts) and not all(_present(fact, text.lower()) for fact in facts)


def _key_facts(message: str) -> tuple[str, ...]:
    """The values a refusal message carries the user must still see: quoted names, and tokens
    holding a number, id/file-name punctuation or an upper-case word — a count, a sample id, a
    path, a device, an option."""
    facts = list(_QUOTED_FACT.findall(message))
    for token in _FACT_WORD.findall(message):
        token = token.strip(".+-")
        if not token or token in facts:
            continue
        if (
            re.search(r"\d", token)
            or "_" in token
            or "/" in token
            or "-" in token
            or "." in token
            or sum(char.isupper() for char in token) > 1
        ):
            facts.append(token)
    return tuple(facts)


def _present(fact: str, lowered_text: str) -> bool:
    """Whether ``fact`` shows in the (already lowered) reply: word-delimited for a word fact,
    a substring otherwise."""
    word = fact.lower()
    if re.fullmatch(r"\w+", word):
        return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", lowered_text) is not None
    return word in lowered_text
