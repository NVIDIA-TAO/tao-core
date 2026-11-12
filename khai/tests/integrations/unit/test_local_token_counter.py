# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local-only tokenizer wiring with exact deterministic token-ID fixtures."""

import builtins
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from jinja2 import Environment

from khai.core.contracts.llm import (
    AgentModelConfig,
    LLMRequest,
    Message,
    ModelRef,
    ProviderContinuation,
    Role,
)
from khai.core.contracts.tools import ToolCall, ToolDefinition, ToolFailure, ToolFailureKind, ToolResult
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.core.llm.context import TokenCounter
from khai.integrations.llm.token_counter import HuggingFaceTokenCounter, LocalTokenizerConfig

TEMPLATE = (
    "{% for message in messages %}{{message|tojson}}{% endfor %}"
    "{{tools|default([])|tojson}}{{response_format|default({})|tojson}}<assistant>"
)


@pytest.fixture
def configured(tmp_path, monkeypatch):
    directory = tmp_path / "tokenizer"
    directory.mkdir()
    template = tmp_path / "template.jinja"
    template.write_text(TEMPLATE)
    calls = []
    loaded = []

    class Tokenizer:
        def apply_chat_template(self, messages, **options):
            calls.append((messages, options))
            rendered = (
                Environment().from_string(options["chat_template"]).render(messages=messages, **options)
            )
            return list(rendered.encode("utf-8"))

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **options):
            loaded.append((path, options))
            return Tokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=AutoTokenizer))
    config = LocalTokenizerConfig(
        model=ModelRef(provider="explicit", name="model", endpoint_ref="endpoint"),
        tokenizer_path=directory,
        chat_template_path=template,
    )
    return config, calls, loaded


def request(config):
    return LLMRequest(
        request_id="model-call",
        model=AgentModelConfig(model=config.model, max_output_tokens=50),
        messages=(
            Message(role=Role.SYSTEM, content="Trusted instructions"),
            Message(role=Role.USER, content="Hello"),
        ),
    )


def test_load_is_local_only_with_explicit_template_and_model_binding(configured):
    config, calls, loaded = configured
    counter = HuggingFaceTokenCounter.load(config)
    assert isinstance(counter, TokenCounter)
    assert loaded == [
        (str(config.tokenizer_path), {"local_files_only": True, "trust_remote_code": False})
    ]
    tokens = counter.count(request(config))
    messages, options = calls[0]
    assert options == {
        "chat_template": TEMPLATE,
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": False,
    }
    expected = Environment().from_string(TEMPLATE).render(messages=messages)
    assert tokens == len(expected.encode("utf-8"))
    assert [message["role"] for message in messages] == ["system", "user"]
    with pytest.raises(CapabilityError):
        counter.count(
            replace(
                request(config),
                model=replace(request(config).model, model=replace(config.model, name="other")),
            )
        )


def test_tools_schema_and_exact_structured_tool_result_reach_template(configured):
    config, calls, _ = configured
    call = ToolCall(call_id="call", name="lookup", arguments={})
    result = ToolResult.failed("call", ToolFailure(kind=ToolFailureKind.NOT_ALLOWED, message="Denied"))
    model_request = replace(
        request(config),
        messages=(
            *request(config).messages,
            Message(role=Role.ASSISTANT, tool_calls=(call,)),
            Message.from_tool_result(result),
        ),
        tools=(
            ToolDefinition(
                name="lookup",
                version="1",
                description="Lookup",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            ),
        ),
        response_schema={"type": "object", "properties": {"answer": {"type": "string"}}},
    )
    count = HuggingFaceTokenCounter.load(config).count(model_request)
    messages, options = calls[0]
    assert (
        options["tools"][0]["function"]["parameters"]
        == model_request.to_dict()["tools"][0]["input_schema"]
    )
    assert options["response_format"]["json_schema"]["schema"] == model_request.response_schema
    assert '"ok":false' in messages[-1]["content"]
    expected = Environment().from_string(TEMPLATE).render(messages=messages, **options)
    assert count == len(expected.encode("utf-8"))


@pytest.mark.parametrize("field", ["tools", "response_schema"])
def test_template_that_omits_request_schemas_is_rejected(configured, field):
    config, calls, _ = configured
    config.chat_template_path.write_text("{{messages|tojson}}")
    counter = HuggingFaceTokenCounter.load(config)
    options = {
        field: (
            ToolDefinition(
                name="lookup", version="1", description="Lookup", input_schema={"type": "object"}
            ),
        )
        if field == "tools"
        else {"type": "object"}
    }
    with pytest.raises(CapabilityError) as error:
        counter.count(replace(request(config), **options))
    assert error.value.code == "unsupported_tokenizer_template"
    assert calls == []


def test_provider_replay_cannot_be_silently_dropped(configured):
    config, calls, _ = configured
    prior = Message(
        role=Role.ASSISTANT,
        content="Prior",
        continuation=ProviderContinuation(model=config.model, payload={"opaque": "private"}),
    )
    with pytest.raises(CapabilityError):
        HuggingFaceTokenCounter.load(config).count(
            replace(request(config), messages=(*request(config).messages, prior))
        )
    assert calls == []


def test_missing_files_and_template_variables_do_not_fall_back(configured):
    config, _, _ = configured
    config.chat_template_path.write_text("No framing")
    with pytest.raises(ProviderError) as error:
        HuggingFaceTokenCounter.load(config)
    assert error.value.__context__ is None
    config.chat_template_path.unlink()
    with pytest.raises(ProviderError):
        HuggingFaceTokenCounter.load(config)
    with pytest.raises(ValidationError):
        replace(config, tokenizer_path="hub/model")


def test_missing_optional_dependency_is_safe_and_does_not_download(configured, monkeypatch):
    config, _, _ = configured
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "transformers":
            raise ImportError("private path")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    with pytest.raises(ProviderError) as error:
        HuggingFaceTokenCounter.load(config)
    assert error.value.code == "tokenizer_dependency_unavailable"
    assert error.value.__context__ is None


def test_tokenizer_failure_does_not_retain_private_input_exception(configured, monkeypatch):
    config, _, _ = configured
    counter = HuggingFaceTokenCounter.load(config)

    def fail(*args, **kwargs):
        raise ValueError("private prompt")

    monkeypatch.setattr(counter._tokenizer, "apply_chat_template", fail)
    with pytest.raises(ProviderError) as error:
        counter.count(request(config))
    assert error.value.__context__ is None
    assert "private prompt" not in str(error.value)
