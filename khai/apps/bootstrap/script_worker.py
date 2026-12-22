# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Foreground worker for an isolated development gateway on a trusted, single-user machine."""

import asyncio
from collections.abc import Mapping
from pathlib import Path

from khai.apps.bootstrap.host_inputs import worker_input_roots
from khai.apps.config.app import DEFAULT_WORKSPACE_ID, DUMMY_USER_ID
from khai.core.contracts.scope import AccessScope
from khai.integrations.compute.workers import bootstrap
from khai.integrations.compute.workers.settings import DEFAULT_DOCKER_ENDPOINT
from khai.integrations.storage.script_artifacts import ScriptStorage


def serve_worker(root: Path, port: int, inputs: tuple[Path, ...], environment: Mapping[str, str]) -> int:
    """Use the normal worker service with private state and no system installation or transfers."""
    allowed = worker_input_roots(root, inputs)
    worker = bootstrap.WorkerConfiguration(
        scope=AccessScope(user_id=DUMMY_USER_ID, workspace_id=environment.get("KHAI_WORKSPACE_ID", DEFAULT_WORKSPACE_ID)),
        target_id="local-gpu", worker_id="local-gpu", state_dir=root / "worker",
        docker_endpoint=DEFAULT_DOCKER_ENDPOINT, host="127.0.0.1", host_port=port,
        allowed_mount_roots=(root / "scratch", root / "commands", *allowed),
        forward_job_output=False, max_active_projects=1,
    )
    ScriptStorage(root)  # Require the same private root and ownership as the gateway.
    bootstrap.configure_logging()
    try:
        asyncio.run(bootstrap.run_service(worker))
    except KeyboardInterrupt:
        return 130
    return 0
