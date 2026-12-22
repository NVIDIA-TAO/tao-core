# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AppConfig: the global application configuration, composed of focused child configs.

The gateway has no authentication yet. Every request acts as one placeholder user
(DUMMY_USER_ID); real identity is added later behind the same scope labels.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from khai.core.contracts.agents import AgentRef
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ValidationError
from khai.harness.agents.intake import INTAKE_AGENT
from khai.harness.agents.tool_support import KhaiCvToolSettings

from khai.apps.config.cv import (
    PlanRuntimeSettings,
    cv_knowledge_enabled,
    cv_tool_settings,
    plan_runtime_settings,
)
from khai.apps.config.database import DatabaseConfig
from khai.apps.config.execution import ExecutionSettings
from khai.apps.config.knowledge import KnowledgeSettings
from khai.apps.config.llm import LLMSettings
from khai.apps.config.logs import LogSettings
from khai.apps.config.server import ServerConfig
from khai.apps.config.skills import site_skill_roots
from khai.apps.config.telemetry import TelemetrySettings
from khai.apps.config.worker_listener import WorkerListenerConfig

DUMMY_USER_ID = "dummy-user"
DEFAULT_WORKSPACE_ID = "default"
DEFAULT_EXEC_IMAGE = "python:3.12-slim-bookworm"  # bash and python3, a WORKDIR the sandbox user can use

# Settings this application no longer reads, with what replaced them. A leftover one is refused
# rather than ignored, so an old .env cannot silently change meaning.
RETIRED_SETTINGS = {
    "KHAI_WORKER_LISTENER_HOST": "it was renamed to KHAI_WORKER_LISTENER_ADDRESS",
    "KHAI_GPU_SMOKE_TEST": "run the GPU smoke test with `khai smoke-test gpu` instead",
    "KHAI_GPU_SMOKE_DIR": "the GPU smoke test keeps its files with the plans, in state/gpu-smoke of KHAI_WORK_DIR",
    "KHAI_GPU_SMOKE_WORKER_DATA_ROOT": "the worker now uses its own data directory (data_dir in its worker.json)",
    "KHAI_GATEWAY_AGENT_NAME": "the gateway agent is Intake (khai.harness agents/intake.py, INTAKE_AGENT)",
    "KHAI_GATEWAY_AGENT_VERSION": "the gateway agent is Intake (khai.harness agents/intake.py, INTAKE_AGENT)",
    "KHAI_CHAT_SYSTEM_PROMPT": "Intake's base prompt is in its code (khai.harness agents/intake.py, INTAKE_BASE_PROMPT)",
    "KHAI_CV_CONFIG": (
        "KHAI's CV settings are built in; set KHAI_WORK_DIR to the gateway's working folder, and write what is"
        " different on this machine into site.json in that folder"
    ),
}


@dataclass(frozen=True, kw_only=True)
class AppConfig:
    """Explicit application settings: identity, plus server, database, logging and optional model children."""

    scope: AccessScope
    gateway_agent: AgentRef
    server: ServerConfig = field(default_factory=ServerConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    llm: LLMSettings | None = None
    worker_listener: WorkerListenerConfig | None = None
    cv: KhaiCvToolSettings | None = None
    cv_knowledge: bool = True
    plans: PlanRuntimeSettings = field(default_factory=PlanRuntimeSettings)
    logging: LogSettings = field(default_factory=LogSettings)
    knowledge: KnowledgeSettings | None = None
    telemetry: TelemetrySettings = field(default_factory=TelemetrySettings)
    # The image of the OpenShell sandboxes agents run their scripts in, for a gateway on the host with the
    # OpenShell SDK (the extra ``sandbox``); None: no such sandbox.
    exec_image: str | None = None
    # The gateway runs in OpenShell. Its scratch provider may run confined scripts in place.
    exec_in_place: bool = False
    execution: ExecutionSettings = field(default_factory=ExecutionSettings)
    skill_roots: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.skill_roots, tuple)
            or any(
                not isinstance(path, Path) or path.anchor != "/" or path == Path("/")
                or ".." in path.parts or not str(path).isprintable()
                for path in self.skill_roots
            )
            or len(set(self.skill_roots)) != len(self.skill_roots)
        ):
            raise ValidationError("invalid_config", "Expected distinct, absolute skills.extra directories")
        if not isinstance(self.execution, ExecutionSettings):
            raise ValidationError("invalid_config", "execution must be typed settings")
        if self.worker_listener is not None and not isinstance(
            self.worker_listener, WorkerListenerConfig
        ):
            raise ValidationError(
                "invalid_config", "worker_listener must be a typed configuration"
            )
        if self.worker_listener and self.worker_listener.certificate and (
            self.execution.unified or self.execution.gpu or self.execution.cpu or self.execution.targets
        ):
            raise ValidationError(
                "invalid_config", "Use only the enrolled worker transport settings for OpenShell workers"
            )
        if self.execution.gpu and self.cv is not None:
            raise ValidationError(
                "invalid_config", "Use openshell with a workflow worker for CV or set KHAI_CV_ENABLED=false"
            )
        if self.execution.unified is not None and (
            self.exec_in_place is not True or self.exec_image is not None or self.worker_listener is None
        ):
            raise ValidationError(
                "invalid_config", "Unified execution requires an OpenShell gateway and enabled worker listener"
            )
        if (self.execution.cpu is not None or self.execution.targets is not None) and (
            self.exec_in_place is not True or self.exec_image is not None
            or self.worker_listener is None or self.cv is not None
        ):
            raise ValidationError(
                "invalid_config", f"{self.execution.mode} requires an OpenShell gateway, enabled worker listener "
                "and KHAI_CV_ENABLED=false"
            )
        if self.execution.gpu is not None and (
            self.exec_in_place is not True or self.exec_image is not None or self.worker_listener is None
            or (self.execution.gpu_root is None and self.cv is None)
        ):
            raise ValidationError(
                "invalid_config", "openshell-gpu requires an OpenShell gateway, worker listener and CV or GPU scripts"
            )
        if self.execution.gpu is None and self.execution.unified is None and self.execution.gpu_root and (
            self.exec_in_place or self.exec_image is None or self.worker_listener is None
            or self.worker_listener.host not in ("127.0.0.1", "::1")
        ):
            raise ValidationError(
                "invalid_config", "GPU scripts require a host gateway and a loopback worker listener",
            )
        if not isinstance(self.scope, AccessScope) or not isinstance(
            self.gateway_agent, AgentRef
        ):
            raise ValidationError(
                "invalid_config", "scope and gateway_agent must be typed identities"
            )
        if not isinstance(self.server, ServerConfig) or not isinstance(
            self.database, DatabaseConfig
        ):
            raise ValidationError(
                "invalid_config", "server and database must be typed configurations"
            )
        if self.knowledge is not None and not isinstance(
            self.knowledge, KnowledgeSettings
        ):
            raise ValidationError(
                "invalid_config", "knowledge must be typed RAG configuration"
            )
        if self.knowledge is not None and self.knowledge.path == self.database.path:
            raise ValidationError(
                "invalid_config", "RAG and conversation databases must be separate"
            )
        if not isinstance(self.telemetry, TelemetrySettings):
            raise ValidationError("invalid_config", "telemetry must be a typed configuration")
        if self.telemetry.enabled:
            telemetry_path = self.telemetry.database_path(self.database.path).resolve()
            other_paths = [self.database.path]
            if self.knowledge is not None:
                other_paths.append(self.knowledge.path)
            if any(telemetry_path == path.resolve() for path in other_paths):
                raise ValidationError("invalid_config", "Telemetry must have a separate database")

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "AppConfig":
        """Build configuration from KHAI_* variables; the gateway agent is Intake (``INTAKE_AGENT``)."""
        _refuse_retired_settings(environment)
        cv = cv_tool_settings(environment)
        return cls(
            scope=AccessScope(
                user_id=DUMMY_USER_ID,
                workspace_id=environment.get("KHAI_WORKSPACE_ID", DEFAULT_WORKSPACE_ID),
            ),
            gateway_agent=INTAKE_AGENT,
            server=ServerConfig.from_environment(environment),
            database=DatabaseConfig.from_environment(environment),
            llm=LLMSettings.from_environment(environment),
            worker_listener=WorkerListenerConfig.from_environment(environment),
            cv=cv,
            cv_knowledge=cv_knowledge_enabled(environment),
            plans=plan_runtime_settings(environment),
            logging=LogSettings.from_environment(environment),
            knowledge=KnowledgeSettings.from_environment(environment),
            telemetry=TelemetrySettings.from_environment(environment),
            exec_image=exec_image(environment),
            exec_in_place=exec_in_place(environment),
            execution=ExecutionSettings.from_environment(environment),
            skill_roots=site_skill_roots(environment) if cv is None else (),
        )


def exec_image(environment: Mapping[str, str]) -> str | None:
    """The image of agents' code sandboxes, ``KHAI_EXEC_IMAGE`` (default ``DEFAULT_EXEC_IMAGE``), for a
    gateway on the host (``KHAI_DEPLOY_MODE`` unset or ``host``): it creates them with the OpenShell
    SDK, when that is installed (the extra ``sandbox``). None in a container or an OpenShell sandbox (see
    ``exec_in_place``)."""
    if (environment.get("KHAI_DEPLOY_MODE") or "host") != "host":
        return None
    return environment.get("KHAI_EXEC_IMAGE", "").strip() or DEFAULT_EXEC_IMAGE


def exec_in_place(environment: Mapping[str, str]) -> bool:
    """Whether agents run their scripts in place, each narrowed first: for a gateway in an OpenShell
    sandbox (``KHAI_DEPLOY_MODE=openshell``), which may not create sandboxes of its own. A gateway in
    a container runs none."""
    return environment.get("KHAI_DEPLOY_MODE") == "openshell"


def _refuse_retired_settings(environment: Mapping[str, str]) -> None:
    for name, replacement in RETIRED_SETTINGS.items():
        if name in environment:
            raise ValidationError(
                "retired_setting", f"{name} is no longer read: {replacement}"
            )
