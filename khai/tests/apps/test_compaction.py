# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compaction configuration (on by default) and estimated counting without tokenizer dependencies."""

import asyncio
import builtins
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from khai.core.contracts.agents import AgentRef
from khai.core.contracts.llm import ModelRef
from khai.core.errors import ValidationError
from khai.harness.agents.cv_agent import DELEGATE_TOOL
from khai.harness.agents.tool_support import KhaiCvToolSettings
from khai.harness.context import EstimatedTokenCounter
from khai.harness.context.retrieval import RetrievalPorts

from khai.apps.bootstrap.factory import (
    ApplicationFactory,
    _AgentSettings,
    _build_agents,
)
from khai.apps.config.compaction import CompactionSettings
from khai.apps.config.llm import LLMSettings
from apps_support import made_up_plans, make_config

LLM_ENV = {
    "KHAI_LLM_MODEL": "configured-model",
    "KHAI_LLM_MAX_CONTEXT_TOKENS": "16000",
    "KHAI_LLM_MAX_OUTPUT_TOKENS": "2048",
    "KHAI_LLM_BASE_URL": "https://models.example/v1",
}
COMPACTION_ENV = {"KHAI_CONTEXT_COMPACTION": "true"}


def settings(**overrides):
    return LLMSettings.from_environment({**LLM_ENV, **COMPACTION_ENV, **overrides})


def test_compaction_turned_off_does_not_create_estimator():
    configured = LLMSettings.from_environment({**LLM_ENV, "KHAI_CONTEXT_COMPACTION": "false"})
    assert configured.compaction is None
    with patch(
        "khai.apps.bootstrap.factory.EstimatedTokenCounter", side_effect=AssertionError("must not create")
    ):
        agents = _build_agents(
            _AgentSettings(llm=configured, cv=None, gateway=AgentRef(name="intake", version="1")),
            RetrievalPorts(),
        )
    assert agents.intake.definition.compaction is None
    assert agents.intake._builder._packer is None


def test_compaction_is_on_by_default_with_the_default_policy():
    configured = LLMSettings.from_environment(LLM_ENV).compaction
    assert configured == settings().compaction == CompactionSettings()
    policy = configured.policy()
    assert (policy.trigger_ratio, policy.target_ratio, policy.keep_recent_exchanges) == (0.8, 0.6, 2)
    assert (policy.max_output_tokens, policy.timeout_seconds, policy.max_summary_calls) == (4096, 120, 4)
    assert policy.max_source_tokens == 65536


@pytest.mark.parametrize("output_limit, expected", [(None, 4096), (16384, 4096), (2048, 2048), (512, 512)])
def test_default_summary_output_is_lowered_to_the_model_output_limit(output_limit, expected):
    assert CompactionSettings().policy(output_limit).max_output_tokens == expected


def test_a_model_output_limit_below_the_default_summary_output_still_starts():
    configured = settings(KHAI_LLM_MAX_OUTPUT_TOKENS="1024")
    assert configured.compaction.max_output_tokens is None
    assert configured.compaction.policy(configured.max_output_tokens).max_output_tokens == 1024


def test_compaction_environment_configures_all_policy_limits():
    configured = settings(
        KHAI_CONTEXT_TRIGGER_RATIO="0.9",
        KHAI_CONTEXT_TARGET_RATIO="0.5",
        KHAI_CONTEXT_KEEP_RECENT_EXCHANGES="3",
        KHAI_CONTEXT_SUMMARY_MAX_OUTPUT_TOKENS="512",
        KHAI_CONTEXT_SUMMARY_TIMEOUT_SECONDS="7.5",
        KHAI_CONTEXT_MAX_SUMMARY_CALLS="2",
        KHAI_CONTEXT_SUMMARY_MAX_SOURCE_TOKENS="32000",
    ).compaction
    policy = configured.policy()
    assert (policy.trigger_ratio, policy.target_ratio, policy.keep_recent_exchanges) == (0.9, 0.5, 3)
    assert (policy.max_output_tokens, policy.timeout_seconds, policy.max_summary_calls) == (512, 7.5, 2)
    assert policy.max_source_tokens == 32000


@pytest.mark.parametrize(
    "overrides",
    [
        {"KHAI_CONTEXT_COMPACTION": "tru"},
        {"KHAI_CONTEXT_TRIGGER_RATIO": "nan"},
        {"KHAI_CONTEXT_TARGET_RATIO": "0.99"},
        {"KHAI_CONTEXT_KEEP_RECENT_EXCHANGES": "0"},
        {"KHAI_CONTEXT_SUMMARY_MAX_OUTPUT_TOKENS": "2049"},
        {"KHAI_CONTEXT_SUMMARY_TIMEOUT_SECONDS": "inf"},
        {"KHAI_CONTEXT_MAX_SUMMARY_CALLS": "0"},
        {"KHAI_CONTEXT_MAX_SUMMARY_CALLS": "abc"},
        {"KHAI_CONTEXT_SUMMARY_MAX_SOURCE_TOKENS": "0"},
        {"KHAI_CONTEXT_SUMMARY_MAX_SOURCE_TOKENS": "1.5"},
        {"KHAI_LLM_MODEL": ""},
    ],
)
def test_invalid_compaction_configuration_fails_before_provider_setup(overrides):
    with pytest.raises(ValidationError):
        settings(**overrides)


def test_without_a_model_default_compaction_is_off_and_only_an_explicit_one_fails():
    assert LLMSettings.from_environment({}) is None
    assert LLMSettings.from_environment({"KHAI_CONTEXT_COMPACTION": "false"}) is None
    with pytest.raises(ValidationError) as caught:
        LLMSettings.from_environment({"KHAI_CONTEXT_COMPACTION": "true"})
    assert caught.value.code == "missing_llm_setting"


@pytest.mark.parametrize("with_cv", [False, True])
def test_composition_uses_estimator_for_configured_model_and_all_shared_loop_agents(with_cv):
    configured = settings(KHAI_DEFT_MODEL="plan", KHAI_DEFT_BASE_URL="https://plan.example/v1")
    cv = KhaiCvToolSettings(config_path=Path("/configured/cv.json")) if with_cv else None
    agents = _build_agents(
        _AgentSettings(
            llm=configured,
            cv=cv,
            gateway=AgentRef(name="intake", version="1"),
            plans=made_up_plans() if with_cv else None,
        ),
        RetrievalPorts(),
    )
    assert agents.intake.definition.model.model == ModelRef(
        provider="openai-compatible", name="configured-model"
    )
    policy = configured.compaction.policy(configured.max_output_tokens)
    assert agents.intake.definition.compaction == policy
    counter = agents.intake._builder._packer._counter
    assert isinstance(counter, EstimatedTokenCounter)
    if with_cv:
        assert agents.supervisor._agent.definition.compaction == policy
        assert agents.supervisor._agent._builder._packer._counter is counter
        binding = agents.intake._builder.dispatcher.registry.resolve(DELEGATE_TOOL)
        assert binding.handler._agent._agent.definition.compaction == policy
        assert binding.handler._agent._agent._builder._packer._counter is counter


@pytest.mark.parametrize("enabled", [False, True])
def test_startup_needs_no_tokenizer_files_or_optional_imports(tmp_path, enabled):
    original_import = builtins.__import__
    blocked = (
        "khai.integrations.llm.token_counter",
        "transformers",
        "tokenizers",
        "huggingface_hub",
        "jinja2",
    )

    def without_tokenizers(name, *args, **kwargs):
        assert not any(name == prefix or name.startswith(prefix + ".") for prefix in blocked)
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=without_tokenizers):
        configured = settings(KHAI_CONTEXT_COMPACTION=str(enabled).lower())
        config = replace(make_config(tmp_path), llm=configured)
        application = asyncio.run(ApplicationFactory(config).open())
        try:
            agent = application.chat._agent
            assert agent.definition.model.model.name == "configured-model"
            assert (agent.definition.compaction is not None) == enabled
            if enabled:
                assert isinstance(agent._builder._packer._counter, EstimatedTokenCounter)
            else:
                assert agent._builder._packer is None
        finally:
            asyncio.run(application.close_resources())
