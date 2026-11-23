# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent tasks: a typed result from the model, checked against its schema, else the default."""

import asyncio
import logging
from dataclasses import replace

from khai.core.contracts.llm import (
    AgentModelConfig,
    FinishReason,
    LLMTurn,
    ModelCapabilities,
    ModelRef,
    TokenUsage,
)
from khai.core.errors import CapabilityError, ProviderError
from khai.core.llm.retry import RetryPolicy
from khai.harness.agents.agent_tasks import (
    AgentTask,
    AnsweredBy,
    DefaultAnswers,
    LlmAgentTasks,
)

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["routes"],
    "properties": {"routes": {"type": "object", "additionalProperties": {"enum": ["mine", "augment"]}}},
}
TASK = AgentTask(
    name="decide.routing",
    request={"question": "Route occlusion?", "recommendation": {"routes": {"occlusion": "mine"}}},
    result_schema=SCHEMA,
    default={"routes": {"occlusion": "mine"}},
)


class FakeLlm:
    """Answers each request with the next reply (text, or an exception to raise)."""

    def __init__(self, *replies, structured=True):
        self.replies, self.requests, self.structured = list(replies), [], structured

    def capabilities(self, model):
        return ModelCapabilities(
            max_context_tokens=8192, max_output_tokens=256, supports_structured_output=self.structured
        )

    async def generate(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, float):
            await asyncio.sleep(reply)
            reply = "{}"
        return LLMTurn(
            text=reply,
            finish_reason=FinishReason.END_TURN,
            usage=TokenUsage(input_tokens=10, output_tokens=3),
        )


def _tasks(llm, timeout_seconds=5.0):
    model = AgentModelConfig(model=ModelRef(provider="fake", name="fake-model"), max_output_tokens=256)
    return LlmAgentTasks(llm, model, "Answer the decision.", timeout_seconds=timeout_seconds)


def test_a_valid_answer_is_the_agents_with_the_schema_sent_as_the_response_schema():
    llm = FakeLlm('{"routes": {"occlusion": "augment"}}')

    outcome = _tasks(llm).run(TASK)

    assert (outcome.result, outcome.answered_by) == (
        {"routes": {"occlusion": "augment"}},
        AnsweredBy.AGENT,
    )
    assert (outcome.input_tokens, outcome.output_tokens) == (10, 3)
    [request] = llm.requests
    assert request.to_dict()["response_schema"] == SCHEMA
    assert '"decide.routing"' in request.messages[-1].content


def test_without_structured_output_the_schema_is_in_the_task_and_the_answer_still_checked():
    llm = FakeLlm('```json\n{"routes": {"occlusion": "augment"}}\n```', structured=False)

    outcome = _tasks(llm).run(TASK)

    assert (outcome.result, outcome.answered_by) == (
        {"routes": {"occlusion": "augment"}},
        AnsweredBy.AGENT,
    )
    [request] = llm.requests
    assert request.response_schema is None
    assert '"enum": ["mine", "augment"]' in request.messages[-1].content

    wrong = FakeLlm('{"routes": {"occlusion": "teleport"}}', "nope", structured=False)
    assert _tasks(wrong).run(TASK).answered_by is AnsweredBy.DEFAULT


def test_an_answer_outside_the_schema_is_sent_back_once_then_the_default_answers():
    llm = FakeLlm('{"routes": {"occlusion": "teleport"}}', '{"routes": {"occlusion": "augment"}}')
    assert _tasks(llm).run(TASK).result == {"routes": {"occlusion": "augment"}}
    assert "routes/occlusion: 'teleport' is not one of" in llm.requests[1].messages[-1].content

    llm = FakeLlm("not json", '{"routes": 3}')
    outcome = _tasks(llm).run(TASK)
    assert (outcome.result, outcome.answered_by, outcome.error) == (
        TASK.default,
        AnsweredBy.DEFAULT,
        "invalid_answer",
    )


def test_a_model_error_or_a_timeout_falls_back_to_the_default():
    failed = _tasks(FakeLlm(ProviderError("provider_http_error", "500"))).run(TASK)
    assert (failed.answered_by, failed.error) == (AnsweredBy.DEFAULT, "provider_http_error")

    slow = _tasks(FakeLlm(1.0), timeout_seconds=0.05).run(TASK)
    assert (slow.result, slow.answered_by, slow.error) == (
        TASK.default,
        AnsweredBy.DEFAULT,
        "TimeoutError",
    )


def _rate_limited():
    return ProviderError("provider_http_error", "429", {"status_code": 429}, retryable=True)


FAST = RetryPolicy(max_retries=2, base_seconds=0.001, max_backoff_seconds=0.002)


def test_a_rate_limited_call_is_retried_before_the_agent_answers(caplog):
    llm = FakeLlm(_rate_limited(), '{"routes": {"occlusion": "augment"}}')
    with caplog.at_level(logging.WARNING, logger="khai.harness.agents.agent_tasks"):
        outcome = replace(_tasks(llm), retries=FAST).run(TASK)
    assert (outcome.result, outcome.answered_by) == ({"routes": {"occlusion": "augment"}}, AnsweredBy.AGENT)
    assert len(llm.requests) == 2
    (retry,) = [record for record in caplog.records if record.getMessage() == "llm.retry"]
    assert retry.khai_event_fields["task"] == "decide.routing"


def test_a_call_still_rate_limited_after_its_retries_is_logged_and_the_default_answers(caplog):
    llm = FakeLlm(*(_rate_limited() for _ in range(3)))
    with caplog.at_level(logging.WARNING, logger="khai.harness.agents.agent_tasks"):
        outcome = replace(_tasks(llm), retries=FAST).run(TASK)
    assert (outcome.result, outcome.answered_by, outcome.error) == (
        TASK.default,
        AnsweredBy.DEFAULT,
        "provider_http_error",
    )
    exhausted = [record for record in caplog.records if record.getMessage() == "llm.retries_exhausted"]
    assert len(exhausted) == 1 and exhausted[0].levelno == logging.ERROR


def test_the_scripted_flow_answers_every_task_with_its_default():
    assert DefaultAnswers().run(TASK).result == TASK.default
    assert DefaultAnswers().run(TASK).answered_by is AnsweredBy.DEFAULT


def test_untrusted_provider_detail_never_reaches_fallback_provenance():
    error = ProviderError(
        "PRIVATE_CODE",
        "PRIVATE_MESSAGE",
        {
            "provider_code": "PRIVATE_CODE",
            "provider_type": "PRIVATE_TYPE",
            "provider_parameter": "PRIVATE_PARAM",
            "status_code": "PRIVATE_STATUS",
            "phase": "PRIVATE_PHASE",
            "message": "PRIVATE_MESSAGE",
        },
    )
    outcome = _tasks(FakeLlm(error)).run(TASK)
    assert outcome.error == "model_error"
    assert outcome.provenance["reason"] == {"code": "model_error", "retryable": False}
    assert "PRIVATE_" not in repr(outcome)


def test_unsupported_model_configuration_is_disclosed_without_substitution():
    llm = FakeLlm(
        CapabilityError(
            "unsupported_model_setting",
            "PRIVATE_MODEL_ERROR",
            {
                "phase": "before_dispatch",
                "outcome": "not_started",
            },
        )
    )
    outcome = _tasks(llm).run(TASK)
    assert len(llm.requests) == 1 and outcome.answered_by is AnsweredBy.DEFAULT
    assert outcome.provenance["reason"] == {
        "code": "unsupported_model_setting",
        "phase": "before_dispatch",
        "outcome": "not_started",
        "retryable": False,
    }
    assert "PRIVATE_" not in repr(outcome)
