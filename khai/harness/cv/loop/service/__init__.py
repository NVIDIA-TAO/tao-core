# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KHAI CV service: every action the agents run, and the loop rules behind them.

``CvService`` (``service``) holds the actions, which delegate their work to the parts: ``plans``
(plans and their revisions), ``stages`` (the stage lifecycle), ``next_stage`` (the next stage of
an attempt), ``delivery`` (finishing a plan and delivering its model), ``reporting`` (plan
commands and what the user is told), ``views`` (the status views) and ``diagnosis`` (the
read-only evidence reads). The parts share ``state``,
and the constants and action schemas are in ``schemas``. The loop rules are described in
``khai/harness/cv/README.md`` (The CV service).
"""

from khai.harness.cv.loop.service.diagnosis import DEFAULT_LOG_LINES, MAX_LOG_LINES
from khai.harness.cv.loop.service.reporting import _overdue_summary
from khai.harness.cv.loop.service.schemas import (
    DECISION_OVERDUE_SECONDS,
    LEASE_SECONDS,
    MAX_AUTO_RESUMES,
    MAX_FACTS_PLANS,
    PLAN_IDS_SCHEMA,
    RATE_LIMIT_RESUME_SECONDS,
    REPORT_EVENTS,
    REVISION_SCHEMA,
    WORKER_STOPPED_RESUME_SECONDS,
)
from khai.harness.cv.loop.service.service import CvService
from khai.harness.cv.loop.service.state import ServicePorts

__all__ = [
    "DECISION_OVERDUE_SECONDS",
    "DEFAULT_LOG_LINES",
    "MAX_LOG_LINES",
    "LEASE_SECONDS",
    "MAX_AUTO_RESUMES",
    "MAX_FACTS_PLANS",
    "PLAN_IDS_SCHEMA",
    "RATE_LIMIT_RESUME_SECONDS",
    "REPORT_EVENTS",
    "REVISION_SCHEMA",
    "WORKER_STOPPED_RESUME_SECONDS",
    "CvService",
    "ServicePorts",
    "_overdue_summary",
]
