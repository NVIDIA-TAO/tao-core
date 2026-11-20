# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent tasks: a component asks an agent for one typed result and gets it back, like a function call.

A gear session (``cv/data_gear.py``) uses them for the decisions its run parks on, and a workflow step
can use them for work that needs language understanding. The caller keeps control: it sends the
task's request and the JSON Schema of the result, and always gets a result back, from the agent or
the task's ``default`` when the agent is not configured, fails, times out or keeps answering outside
the schema. ``answered_by`` says which one answered.

``AgentTasks`` is the port; ``DefaultAnswers`` answers every task with its default (the scripted
flow), and ``LlmAgentTasks`` asks a model for a structured answer: as the request's response schema
(``LLMRequest.response_schema``) when the model declares structured output, else as one JSON object
the task message asks for; either way the answer is checked against the schema.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from jsonschema import Draft202012Validator

from khai.core.contracts.llm import AgentModelConfig, LLMRequest, Message, Role
from khai.core.errors import KhaiError
from khai.core.interfaces.llm import LLMPort
from khai.core.llm.retry import RetryPolicy, with_retries
from khai.core.telemetry import TelemetryRecorder, observe
from khai.harness.agents.instructions import GEAR_AGENT, agent_instructions
from khai.harness.logs import elapsed_ms, log_event, notice_logger

_LOGGER = logging.getLogger(__name__)
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_ATTEMPTS = 2
# The answer format a model without structured output gets in the task message.
ANSWER_FORMAT = "\n\nAnswer with only one JSON object, no other text, valid under this JSON Schema:\n{schema}"


class AnsweredBy(str, Enum):
    AGENT = "agent"
    DEFAULT = "default"


@dataclass(frozen=True)
class AgentTask:
    """One task: its ``name`` (e.g. ``decide.routing``), what the agent works from (``request``),
    the JSON Schema of the result and the result to use when the agent does not answer.
    """

    name: str
    request: Mapping[str, Any]
    result_schema: Mapping[str, Any]
    default: Mapping[str, Any]


@dataclass(frozen=True)
class AgentTaskResult:
    """The result (valid under the task's schema), who answered it and, for the agent, its usage."""

    result: dict[str, Any]
    answered_by: AnsweredBy
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None


class AgentTasks(Protocol):
    """Runs agent tasks. Blocking: call it from a worker thread, never from an event loop."""

    def run(self, task: AgentTask) -> AgentTaskResult: ...


class DefaultAnswers:
    """Every task answered with its default: the scripted flow."""

    def run(self, task: AgentTask) -> AgentTaskResult:
        return AgentTaskResult(dict(task.default), AnsweredBy.DEFAULT)


@dataclass(frozen=True)
class LlmAgentTasks:
    """Agent tasks answered by ``llm`` with ``model``: the ``instructions`` as the system message, the
    task as JSON, and the result schema as the response schema, or, for a model without structured
    output (``ModelCapabilities.supports_structured_output``), inside the task message. An answer
    outside the schema is sent back with the errors, up to ``attempts`` calls; then, or on a model
    error or ``timeout_seconds``, the default answers. A rate-limited model call is retried as
    ``retries`` says (``khai.core.llm.retry``) within ``timeout_seconds``; when its retries are
    exhausted, that is logged and the default answers.
    """

    llm: LLMPort
    model: AgentModelConfig
    instructions: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    attempts: int = DEFAULT_ATTEMPTS
    telemetry: TelemetryRecorder | None = None
    retries: RetryPolicy = field(default_factory=RetryPolicy)

    def run(self, task: AgentTask) -> AgentTaskResult:
        with observe(
            self.telemetry,
            "agent.decision",
            component="decision_agent",
            category="agent",
            attributes={"task_name": task.name, "purpose": "gear"},
        ) as observation:
            started = time.monotonic()
            try:
                outcome = asyncio.run(asyncio.wait_for(self._ask(task), self.timeout_seconds))
            except (KhaiError, asyncio.TimeoutError, OSError) as error:
                outcome = AgentTaskResult(
                    dict(task.default),
                    AnsweredBy.DEFAULT,
                    error=getattr(error, "code", type(error).__name__),
                )
            observation.attributes.update(answered_by=outcome.answered_by.value, error_code=outcome.error)
            observation.outcome = "fallback" if outcome.answered_by is AnsweredBy.DEFAULT else "success"
            log_event(
                _LOGGER,
                "agent_task.end",
                task=task.name,
                answered_by=outcome.answered_by.value,
                duration_ms=elapsed_ms(started),
                input_tokens=outcome.input_tokens,
                output_tokens=outcome.output_tokens,
                error_code=outcome.error,
            )
            return outcome

    async def _ask(self, task: AgentTask) -> AgentTaskResult:
        structured = self.llm.capabilities(self.model.model).supports_structured_output
        content = json.dumps({"task": task.name, "request": task.request})
        if not structured:
            content += ANSWER_FORMAT.format(schema=json.dumps(task.result_schema))
        messages = [
            Message(role=Role.SYSTEM, content=self.instructions),
            Message(role=Role.USER, content=content),
        ]
        input_tokens = output_tokens = 0
        for _ in range(self.attempts):
            request = LLMRequest(
                request_id=uuid.uuid4().hex,
                model=self.model,
                messages=tuple(messages),
                response_schema=task.result_schema if structured else None,
            )
            turn = await with_retries(
                lambda request=request: self.llm.generate(request),
                self.retries,
                on_retry=notice_logger(_LOGGER, model=self.model.model.name, task=task.name),
            )
            input_tokens += turn.usage.input_tokens or 0
            output_tokens += turn.usage.output_tokens or 0
            text = turn.text if structured else _unfenced(turn.text)
            problems = _problems(text, task.result_schema)
            if problems:
                messages += [
                    Message(role=Role.ASSISTANT, content=turn.text or "(empty)"),
                    Message(role=Role.USER, content=f"Not valid: {'; '.join(problems)}. Answer again."),
                ]
                continue
            result = json.loads(text)
            return AgentTaskResult(result, AnsweredBy.AGENT, input_tokens, output_tokens)
        return AgentTaskResult(
            dict(task.default), AnsweredBy.DEFAULT, input_tokens, output_tokens, "invalid_answer"
        )


def _unfenced(text: str | None) -> str:
    """``text`` without a surrounding Markdown code fence (```` ```json ... ``` ````)."""
    text = (text or "").strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3]
        text = text[4:] if text.startswith("json") else text
    return text.strip()


def _problems(text: str, schema: Mapping[str, Any]) -> list[str]:
    """Why ``text`` is not a JSON value valid under ``schema`` (``<path>: <reason>``); empty when it
    is.
    """
    try:
        value = json.loads(text)
    except ValueError:
        return ["the answer is not JSON"]
    errors = sorted(Draft202012Validator(schema).iter_errors(value), key=lambda error: list(error.path))
    return [f"{'/'.join(map(str, error.path)) or '<root>'}: {error.message}" for error in errors]


def gear_agent_tasks(
    llm: LLMPort,
    model: AgentModelConfig,
    timeout_seconds: float,
    telemetry: TelemetryRecorder | None = None,
    retries: RetryPolicy | None = None,
) -> LlmAgentTasks:
    """The gear agent: agent tasks answered by ``llm`` with the gear agent's instructions, its
    rate-limited model calls retried as ``retries`` says (default ``RetryPolicy()``)."""
    return LlmAgentTasks(
        llm,
        model,
        agent_instructions(GEAR_AGENT),
        timeout_seconds,
        telemetry=telemetry,
        retries=retries if retries is not None else RetryPolicy(),
    )
