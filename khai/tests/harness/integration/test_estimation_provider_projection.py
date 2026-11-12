# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Estimate the text our concrete adapter exposes, without importing it in the harness."""

import pytest

from khai.core.contracts.llm import AgentModelConfig, LLMRequest, Message, ModelRef, Role
from khai.core.contracts.tools import ToolCall, ToolFailure, ToolFailureKind, ToolResult
from khai.harness.context.estimation import _model_input

adapter = pytest.importorskip("khai.integrations.llm.openai")


@pytest.mark.parametrize("malformed", [False, True])
def test_projection_preserves_actual_adapter_tool_strings(malformed):
    raw = '{"query": "Tiếng Việt và 中文"' + ("" if malformed else "}")
    call = ToolCall.from_raw_arguments("lookup-1", "lookup", raw)
    result = (
        ToolResult.failed(
            call.call_id,
            ToolFailure(kind=ToolFailureKind.INVALID_ARGUMENTS, message="Invalid arguments"),
        )
        if malformed
        else ToolResult.succeeded(call.call_id, {"answer": "Tiếng Việt và 中文", "metrics": [0.1, 0.9]})
    )
    request = LLMRequest(
        request_id="not-model-content",
        model=AgentModelConfig(model=ModelRef(provider="test", name="test"), max_output_tokens=100),
        messages=(
            Message(role=Role.USER, content="Find evidence"),
            Message(role=Role.ASSISTANT, tool_calls=(call,)),
            Message.from_tool_result(result),
        ),
    )
    payload = adapter._request_payload(request, adapter.OutputTokenParameter.MAX_COMPLETION_TOKENS)
    pieces, _ = _model_input(request)
    assert payload["messages"][1]["tool_calls"][0]["function"]["arguments"] in pieces
    assert payload["messages"][2]["content"] in pieces
    assert "not-model-content" not in pieces
