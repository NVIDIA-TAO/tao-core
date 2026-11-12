# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task, model and workflow registries: the source of truth the CV catalog (``catalog``) is a view of,
with the site's bindings (``bindings``).

Built from the khai.core CV catalog (task profiles, model manifests, predefined workflow configs), so
the host planner and runner read them without importing pack code.
"""

from khai.harness.cv.registries.models import (
    BindingRequest,
    ModelBinding,
    ModelRegistry,
    ModelSpec,
    catalog_specs,
    source_digest,
)
from khai.harness.cv.registries.tasks import TaskRegistry, default_tasks
from khai.harness.cv.registries.workflows import (
    Workflow,
    WorkflowRegistry,
    default_workflows,
    load_workflow,
    resolve_workflow,
)

__all__ = [
    "BindingRequest",
    "ModelBinding",
    "ModelRegistry",
    "ModelSpec",
    "catalog_specs",
    "source_digest",
    "TaskRegistry",
    "default_tasks",
    "Workflow",
    "WorkflowRegistry",
    "default_workflows",
    "load_workflow",
    "resolve_workflow",
]
