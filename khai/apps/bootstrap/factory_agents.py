# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The agent-composition inputs ``ApplicationFactory.open`` composes: the ``_Agents`` bundle and
its ``_AgentSettings``, and the CV catalog's knowledge ingest (``_catalog_knowledge``)."""

import logging
from dataclasses import dataclass

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.scope import AccessScope
from khai.core.errors import KhaiError
from khai.core.interfaces.knowledge import KnowledgePort
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.agent_tasks import AgentTasks
from khai.harness.agents.intake import IntakeAgent
from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings
from khai.harness.agents.plan_supervisor import (
    PlanSupervisor,
)
from khai.harness.agents.retrieval import RetrievalPolicy
from khai.harness.cv.knowledge import catalog_policy, ingest_catalog
from khai.harness.cv.loop.session import model_catalog

from khai.apps.config.knowledge import KnowledgeSettings
from khai.apps.config.llm import LLMSettings

_LOGGER = logging.getLogger(__name__)

PROVIDER_NAME = "openai-compatible"

@dataclass(frozen=True)
class _Agents:
    intake: IntakeAgent
    supervisor: PlanSupervisor | None = None
    gear: AgentTasks | None = None



@dataclass(frozen=True, kw_only=True)
class _AgentSettings:
    llm: LLMSettings
    cv: KhaiCvToolSettings | None
    gateway: AgentRef
    knowledge: RetrievalPolicy | None = None
    restart_command: str = ""
    rag: KnowledgeSettings | None = None
    telemetry: TelemetryRecorder | None = None


async def _catalog_knowledge(
    cv: KhaiCvToolSettings, knowledge: KnowledgePort, scope: AccessScope
) -> RetrievalPolicy | None:
    """Ingest the configured CV catalog into the structured knowledge store and return the policy
    that retrieves it; None (logged) when the catalog cannot be read (e.g. the production catalog
    is not implemented yet)."""
    try:
        snapshot = await ingest_catalog(
            knowledge, model_catalog(cv.config_path, cv.work_dir, cv.llm_endpoint, cv.vlm_endpoint), scope
        )
    except KhaiError as error:
        _LOGGER.warning("CV catalog knowledge not available: %s", error.info.message)
        return None
    return catalog_policy(snapshot)
