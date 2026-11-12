# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic shared contract fixtures; no network, credentials or GPU."""

from dataclasses import dataclass

import pytest

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.exchanges import AgentTask
from khai.core.contracts.invocations import AgentCheckpoint, AgentPhase, InvocationState, UserTurnContext
from khai.core.contracts.llm import AgentModelConfig, Message, ModelRef, Role
from khai.core.contracts.requests import UserRequest
from khai.core.contracts.scope import AccessScope, InvocationKey, SessionKey
from khai.core.contracts.sessions import ConversationMessage, SessionState
from khai.core.contracts.tools import ToolDefinition


@pytest.fixture
def scope():
    return AccessScope(user_id="user-1", workspace_id="workspace-1")


@pytest.fixture
def session_key(scope):
    return SessionKey(session_id="session-1", scope=scope)


@pytest.fixture
def model():
    return AgentModelConfig(model=ModelRef(provider="test", name="reasoner"), max_output_tokens=128)


@pytest.fixture
def user_message():
    return Message(role=Role.USER, content="Evaluate the selected model")


@pytest.fixture
def tool():
    return ToolDefinition(
        name="inspect_dataset",
        version="1",
        description="Inspect dataset metadata",
        input_schema={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    )


@pytest.fixture
def artifact():
    return ArtifactRef(
        artifact_id="artifact-1",
        storage_binding="shared",
        uri="object://dataset/image",
        sha256="a" * 64,
        size_bytes=100,
        kind="image",
        producer="job-1",
        object_version="v1",
    )


@dataclass(frozen=True)
class HarnessValues:
    model: AgentModelConfig
    message: Message
    tool: ToolDefinition


@pytest.fixture
def harness_values(model, user_message, tool):
    return HarnessValues(model, user_message, tool)


@pytest.fixture
def gateway_agent():
    return AgentRef(name="intake", version="1")


@pytest.fixture
def session_state(session_key, gateway_agent):
    return SessionState(key=session_key, gateway_agent=gateway_agent)


@pytest.fixture
def public_message():
    return ConversationMessage(
        task_id="task-1",
        message_id="message-1",
        request_id="request-1",
        role=Role.USER,
        content="Evaluate the selected model",
    )


@pytest.fixture
def invocation_state(session_state, model):
    return InvocationState(
        task_id="task-1",
        key=InvocationKey(session=session_state.key, invocation_id="intake-1"),
        request_id="request-1",
        task=AgentTask(name="intake"),
        model=model,
        checkpoint=AgentCheckpoint(active_agent=session_state.gateway_agent, phase=AgentPhase.READY),
    )


@pytest.fixture
def turn_for():
    def make_context(invocation):
        return UserTurnContext(
            invocation=invocation,
            request=UserRequest(
                task_id=invocation.task_id,
                request_id=invocation.request_id,
                session=invocation.key.session,
                text="User submission",
            ),
        )

    return make_context
