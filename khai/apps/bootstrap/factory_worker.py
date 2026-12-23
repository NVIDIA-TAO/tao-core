# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The worker-facing builders the factory composes: the host's worker listener with its object-URL
signer and Job credentials, and the khai-cv config's gear execution a compute backend hangs off."""

from pathlib import Path
from typing import Any

from khai.harness.cv.loop.session import SessionConfig
from khai.integrations.compute.connections import HostWorkerListener
from khai.integrations.compute.object_urls import ObjectUrlSigner
from khai.integrations.storage.s3_endpoints import S3EndpointRegistry
from khai.integrations.telemetry.store import SQLiteTelemetryStore

from khai.apps.config.llm import LLMSettings
from khai.apps.config.worker_listener import WorkerListenerConfig


def _build_worker_listener(
    settings: WorkerListenerConfig,
    endpoints: S3EndpointRegistry,
    telemetry_store: SQLiteTelemetryStore | None = None,
    llm: LLMSettings | None = None,
) -> "HostWorkerListener":
    """Create the worker listener with open enrollment; constructing it opens no socket.

    It signs object URLs for worker transfers. Inference jobs can request the DEFT credential
    through ``ContainerSpec.credentials`` when the plan endpoint requires authentication.
    """
    signer = ObjectUrlSigner(endpoints, expires_seconds=settings.object_url_expiry_seconds)
    return HostWorkerListener(
        settings.host,
        settings.port,
        object_urls=signer,
        telemetry_store=telemetry_store,
        credentials=tuple(_job_credentials(llm)) if llm is not None else (),
    )




def _job_credentials(llm: LLMSettings) -> dict[str, str]:
    """Workers may resolve only the plan credential, scoped to its inference URL."""
    profile = llm.deft
    return {profile.api_key_env_var: profile.base_url} if profile and profile.api_key_set else {}




def _gear_execution(cv: Any) -> Any:
    """The khai-cv config's ``gears.data.execution`` (``GearExecution``); None without one."""
    if cv is None or not Path(cv.config_path).is_file():
        return None
    return SessionConfig.load(Path(cv.config_path), cv.work_dir).gear_execution
