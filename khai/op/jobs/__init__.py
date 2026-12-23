# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The runtime's generic Job machinery: artifacts, context, component resolution, invocation.

The model pack's runtime (``ModelSpec``, ``PackBinding``, ``PackModelSpec``, the task adapter,
``ModelOperation`` and ``bind``) moved to the model stack's own ops package with the stack that
owns it.
"""

from khai.op.jobs.jobs import JobArtifacts, JobContext, component, invoke
from khai.op.jobs.operations import SEED_SCOPE, Coverage, Invocation, configured_seeds

__all__ = ["Coverage", "Invocation", "JobArtifacts", "JobContext", "SEED_SCOPE", "component",
           "configured_seeds", "invoke"]
