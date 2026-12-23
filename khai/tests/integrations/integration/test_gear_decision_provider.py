# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real adapter and gear task regressions, using an in-process HTTP transport only."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from khai.core.contracts.llm import AgentModelConfig, ModelCapabilities, ModelRef
from khai.core.contracts.scope import AccessScope
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.agent_tasks import AgentTask, AnsweredBy, LlmAgentTasks
from khai.integrations.llm.openai import (
    OpenAICompatibleConfig,
    OpenAICompatibleProvider,
    OutputTokenParameter,
)

TASK = AgentTask(
    "decide.routing",
    {"question": "PRIVATE_PROMPT"},
    {"type": "object", "required": ["route"], "properties": {"route": {"enum": ["mine", "augment"]}}},
    {"route": "mine"},
)


@pytest.mark.parametrize("case", ["success", "rejected", "timeout", "invalid_answer"])
@pytest.mark.parametrize("structured", [False, True])
def test_real_adapter_decisions_preserve_configured_model_and_disclose_fallback(
    monkeypatch, case, structured
):
    monkeypatch.setenv("KHAI_TEST_KEY", "PRIVATE_CREDENTIAL")
    requests, events = [], []
    recorder = TelemetryRecorder(
        SimpleNamespace(emit=events.append), AccessScope(user_id="u", workspace_id="w")
    )
    model = ModelRef(provider="configured-provider", name="configured-model")
    config = OpenAICompatibleConfig(
        model=model,
        capabilities=ModelCapabilities(
            max_context_tokens=8192, max_output_tokens=256, supports_structured_output=structured
        ),
        base_url="https://model.invalid/v1",
        api_key_env_var="KHAI_TEST_KEY",
        timeout_seconds=1,
        max_response_bytes=65536,
        output_token_parameter=OutputTokenParameter.MAX_COMPLETION_TOKENS,
    )

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        # Reproduce the endpoint that rejects the old redundant n=1 request.
        if "n" in payload or case == "rejected":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "unsupported_parameter",
                        "type": "invalid_request_error",
                        "param": "n",
                        "message": "PRIVATE_ERROR PRIVATE_PROMPT PRIVATE_CREDENTIAL",
                    }
                },
            )
        if case == "timeout":
            raise httpx.ReadTimeout("PRIVATE_ERROR PRIVATE_CREDENTIAL")
        return httpx.Response(
            200,
            json={
                "model": model.name,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "not JSON" if case == "invalid_answer" else '{"route":"augment"}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    try:
        task_runner = LlmAgentTasks(
            OpenAICompatibleProvider(config, client, telemetry=recorder),
            AgentModelConfig(model=model, max_output_tokens=256),
            "Answer the decision.",
            telemetry=recorder,
        )
        outcome = task_runner.run(TASK)
    finally:
        asyncio.run(client.aclose())

    assert recorder.failed_events == 0
    assert all(
        request["model"] == model.name and "n" not in request and "tools" not in request
        for request in requests
    )
    assert all(("response_format" in request) == structured for request in requests)
    assert outcome.provenance["requested_model"] == {"provider": model.provider, "name": model.name}
    assert outcome.provenance["fallback_policy"] == "use_default"
    if case == "success":
        assert outcome.answered_by is AnsweredBy.AGENT and outcome.result == {"route": "augment"}
        assert outcome.provenance["source"] == "llm" and "reason" not in outcome.provenance
        assert outcome.provenance["effective_model"] == outcome.provenance["requested_model"]
    else:
        assert outcome.answered_by is AnsweredBy.DEFAULT and outcome.result == TASK.default
        assert outcome.provenance["source"] == "default"
        assert (
            outcome.provenance["reason"]["code"]
            == {
                "rejected": "provider_http_error",
                "timeout": "provider_timeout",
                "invalid_answer": "invalid_answer",
            }[case]
        )
        if case == "rejected":
            assert outcome.provenance["reason"] == {
                "code": "provider_http_error",
                "status_code": 400,
                "provider_code": "unsupported_parameter",
                "provider_type": "invalid_request_error",
                "provider_parameter": "n",
                "retryable": False,
                "phase": "response_headers",
                "outcome": "rejected",
            }
        assert len(requests) == (2 if case == "invalid_answer" else 1)
    assert "PRIVATE_" not in repr(outcome.provenance) + repr(events)
