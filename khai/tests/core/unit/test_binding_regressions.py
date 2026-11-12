# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Binding and empty-argument regressions from the second contract review."""

from dataclasses import replace

import pytest

from khai.core.contracts import tools
from khai.core.contracts.llm import FinishReason, LLMRequest, LLMTurn, ProviderContinuation
from khai.core.errors import CapabilityError


def test_resolved_model_metadata_does_not_change_replay_binding(model):
    continuation = ProviderContinuation(model=model.model, payload={"opaque": "test"})
    effective = replace(model.model, name="resolved-snapshot", endpoint_ref=None)
    turn = LLMTurn(
        text="ok", finish_reason=FinishReason.END_TURN, continuation=continuation, effective_model=effective
    )
    request = LLMRequest(request_id="request", model=model, messages=(turn.as_message(),))
    assert request.messages[0].continuation.model == model.model
    assert turn.effective_model == effective
    with pytest.raises(CapabilityError):
        replace(request, model=replace(model, model=effective))


@pytest.mark.parametrize("raw", ["", "  "])
def test_only_provider_confirmed_empty_input_becomes_an_empty_object(raw):
    completed = tools.ProviderToolInput(
        call_id="call", name="inspect", raw_arguments=raw, status=tools.ToolInputStatus.EMPTY
    )
    assert tools.ToolCall.from_provider_input(completed).arguments == {}
    assert tools.ToolCall.from_raw_arguments("call", "inspect", raw).arguments is None
    interrupted = replace(completed, status=tools.ToolInputStatus.INTERRUPTED)
    call = tools.ToolCall.from_provider_input(interrupted)
    assert call.arguments is None
    assert call.parse_error == "incomplete_arguments"
