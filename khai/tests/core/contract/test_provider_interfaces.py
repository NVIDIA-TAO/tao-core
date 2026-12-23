# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structural boundaries; these tests do not qualify any real provider."""

import asyncio
import inspect

import pytest

from khai.core.contracts.llm import FinishReason, LLMTurn, ModelCapabilities
from khai.core.interfaces.llm import LLMPort
from khai.core.interfaces.session import SessionStore


class ScriptedModel:
    def capabilities(self, model):
        return ModelCapabilities(max_context_tokens=1024, max_output_tokens=128)

    async def generate(self, request):
        request.require_supported_by(self.capabilities(request.model.model))
        return LLMTurn(text="Complete", finish_reason=FinishReason.END_TURN)


def test_model_port_supports_controlled_provider(model, user_message):
    from khai.core.contracts.llm import LLMRequest

    provider = ScriptedModel()
    assert isinstance(provider, LLMPort)
    request = LLMRequest(request_id="request", model=model, messages=(user_message,))
    result = asyncio.run(provider.generate(request))
    assert result.text == "Complete"
    assert result.effective_model is None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (None, None)


def test_provider_cancellation_is_not_a_completed_turn(model, user_message):
    from khai.core.contracts.llm import LLMRequest

    class CancelledModel(ScriptedModel):
        async def generate(self, request):
            raise asyncio.CancelledError()

    request = LLMRequest(request_id="request", model=model, messages=(user_message,))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(CancelledModel().generate(request))


def test_persistence_operations_are_async_and_require_scoped_keys():
    expected = {
        "load": ("self", "key"),
        "save": ("self", "state", "expected_version"),
        "list": ("self", "query"),
        "delete": ("self", "key", "expected_version"),
    }
    for name, parameters in expected.items():
        method = getattr(SessionStore, name)
        assert inspect.iscoroutinefunction(method)
        assert tuple(inspect.signature(method).parameters) == parameters
