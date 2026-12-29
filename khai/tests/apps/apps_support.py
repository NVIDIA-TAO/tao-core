# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures: real SQLite-backed gateway composition on a temporary database."""

import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.scope import AccessScope
from khai.harness.skills import SKILLS_ROOT
from khai.harness.cv.plan.gateway import CvPlans

from khai.apps.bootstrap.factory import Application, ApplicationFactory
from khai.apps.config.app import DUMMY_USER_ID, AppConfig
from khai.apps.config.database import DatabaseConfig
from khai.apps.config.telemetry import TelemetrySettings


def make_config(directory: Path) -> AppConfig:
    return AppConfig(
        scope=AccessScope(user_id=DUMMY_USER_ID, workspace_id="ws"),
        gateway_agent=AgentRef(name="intake", version="1"),
        database=DatabaseConfig(path=directory / "khai.db"),
        telemetry=TelemetrySettings(enabled=False),
    )


def open_application(config: AppConfig) -> Application:
    return asyncio.run(ApplicationFactory(config).open())


class TemporaryDirectoryMixin:
    """Provide self.directory, removed after each test."""

    def setUp(self) -> None:
        super().setUp()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.directory = Path(holder.name)


def made_up_plans() -> CvPlans:
    """The plans of a site, for agents that are made and that call none of its tools."""
    skills = SimpleNamespace(root=SKILLS_ROOT, folders=SimpleNamespace(roots=(SKILLS_ROOT,)))
    return mock.Mock(spec=CvPlans, skills=skills, pipelines={}, backend=object(), driver=object())


# ---- chat fixtures -------------------------------------------------------------------------

import asyncio as _asyncio  # noqa: E402

from khai.core.contracts.llm import (  # noqa: E402
    AgentModelConfig,
    FinishReason,
    LLMTurn,
    ModelCapabilities,
    ModelRef,
)

from khai.harness.agents.definitions import ExecutionLimits  # noqa: E402
from khai.harness.agents.intake import IntakeAgent, intake_definition  # noqa: E402
from khai.harness.context.builder import ContextBuilder  # noqa: E402
from khai.harness.tools.dispatcher import ToolDispatcher  # noqa: E402
from khai.harness.tools.registry import ToolRegistry  # noqa: E402
from khai.harness.runtime.engine import ChatService  # noqa: E402

FAKE_MODEL = ModelRef(provider="fake", name="fake-model")


class ScriptedLLM:
    """Controllable LLMPort: records requests, echoes the last user text unless told otherwise."""

    def __init__(self, *, failures=(), turns=(), gate=None):
        self.requests = []
        self._failures = list(failures)
        self._turns = list(turns)
        self.gate = gate

    def capabilities(self, model):
        return ModelCapabilities(max_context_tokens=1000, max_output_tokens=100)

    async def generate(self, request):
        self.requests.append(request)
        if self.gate is not None:
            await self.gate.wait()
        if self._failures:
            failure = self._failures.pop(0)
            if failure is not None:
                raise failure
        if self._turns:
            return self._turns.pop(0)
        last_user = [m for m in request.messages if m.role.value == "user"][-1].content
        return LLMTurn(text=f"echo: {last_user}", finish_reason=FinishReason.END_TURN)


def make_chat_service(application, llm, *, history_messages=40):
    limits = ExecutionLimits(
        max_model_turns=1,
        max_tool_calls=0,
        max_handoffs=0,
        max_context_tokens=1000,
        context_reserve_tokens=0,
        model_timeout_seconds=30,
        tool_timeout_seconds=30,
        invocation_timeout_seconds=30,
    )
    definition = intake_definition(
        application.config.gateway_agent,
        AgentModelConfig(model=FAKE_MODEL, max_output_tokens=100),
        limits,
        history_messages,
    )
    builder = ContextBuilder(
        ToolDispatcher(ToolRegistry(())), llm.capabilities(FAKE_MODEL)
    )
    agent = IntakeAgent(definition, llm, builder)
    return ChatService(application.sessions, application.store.coordinator, agent)


def sent_texts(request):
    """Texts of a model request after its system message, which is asserted separately."""
    assert request.messages[0].role.value == "system"
    return [m.content for m in request.messages[1:]]


async def drain(handle):
    """Collect every event of a turn as (name, data) pairs."""
    return [(event.name, event.data) async for event in handle.events()]


def make_event_loop_gate():
    return _asyncio.Event()
