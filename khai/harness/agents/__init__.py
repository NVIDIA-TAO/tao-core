# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KHAI agents.

``intake`` (Intake), ``cv_agent`` (the CV agent and its ``cv_agent`` tool), ``plan_supervisor``
(the plan supervisor), ``task_agent`` (the run the CV agent and the plan supervisor share) and
``khai_cv_tool`` (the khai.cv actions as registry bindings, one per action, and each role's
allowlist) define the KHAI agent roles. ``plan_tools`` has their tools for plans that run as
workflows. The tool registry, dispatcher and tool loop they run on are in ``khai.harness.tools``.
"""

from khai.harness.agents.definitions import AgentCatalog as AgentCatalog
from khai.harness.agents.definitions import AgentDefinition as AgentDefinition
from khai.harness.agents.definitions import ExecutionLimits as ExecutionLimits
from khai.harness.agents.definitions import ToolRef as ToolRef
