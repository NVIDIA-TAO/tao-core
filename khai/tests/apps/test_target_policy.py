# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target configuration never silently enables a local provider."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from khai.apps.bootstrap import factory
from khai.apps.config.app import AppConfig
from khai.apps.config.execution import ExecutionSettings
from khai.apps.config.llm import LLMSettings
from khai.core.errors import ValidationError
from khai.harness.context.retrieval import RetrievalPorts


@pytest.mark.parametrize(
    "env",
    [
        {"KHAI_EXECUTION_MODE": "targets"},
        {"KHAI_EXECUTION_MODE": "targets", "KHAI_EXECUTION_TARGET_ROOT": "relative"},
        {"KHAI_EXECUTION_MODE": "targets", "KHAI_EXECUTION_TARGET_ROOT": "/tmp/x/../other"},
        {"KHAI_EXECUTION_MODE": "auto", "KHAI_EXECUTION_TARGET_ROOT": "/srv/workers"},
        {"KHAI_EXECUTION_MODE": "off", "KHAI_EXECUTION_TARGET_ROOT": "/srv/workers"},
        {
            "KHAI_EXECUTION_MODE": "scratch",
            "KHAI_EXECUTION_TARGET_ROOT": "/srv/workers",
            "KHAI_EXECUTION_GPU_ROOT": "/srv/workers/local",
            "KHAI_EXECUTION_GPU_IMAGE": "image@sha256:" + "f" * 64,
        },
    ],
)
def test_no_accidental_targets(env):
    with pytest.raises(ValidationError):
        ExecutionSettings.from_environment(env)


def test_target_credentials_are_protected_from_input_grants(tmp_path):
    root = tmp_path / "targets"
    config = AppConfig.from_environment(
        {
            "KHAI_EXECUTION_MODE": "targets",
            "KHAI_EXECUTION_TARGET_ROOT": str(root),
        }
    )
    assert root in factory._private_stores(config)
    assert factory._code_sandbox(config) is None
    assert factory._code_sandbox(replace(config, exec_in_place=True)) is None


def test_mixed_configuration_preserves_local_tools_and_disable_gate(tmp_path):
    config = AppConfig.from_environment({})
    settings = factory._AgentSettings(
        llm=LLMSettings(
            model_name="chat",
            base_url="https://example.test",
            max_context_tokens=8192,
            max_output_tokens=1024,
        ),
        cv=None,
        gateway=config.gateway_agent,
        sandbox=SimpleNamespace(writable=(), run_process=AsyncMock()),
        execution=ExecutionSettings(mode="scratch", target_root=tmp_path / "workers"),
        targets=Mock(),
        provenance=Mock(),
        gpu=Mock(),
    )

    def names(agent_settings):
        intake = factory._build_agents(agent_settings, RetrievalPorts()).intake
        return {r.name for r in intake.definition.allowed_tools}

    legacy = names(replace(settings, targets=None))
    assert legacy == {
        "skill_load", "exec_python", "exec_bash", "execution_environments", "list_files", "read_file", "search_files",
    }
    assert names(settings) == legacy
    assert not names(replace(settings, execution=ExecutionSettings(mode="off")))
    assert not names(replace(settings, llm=replace(settings.llm, supports_tools=False)))
