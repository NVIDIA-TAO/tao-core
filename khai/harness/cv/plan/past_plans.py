# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plans that run as workflows, as the search over past plans reads them
(``khai.harness.cv.report.plan_index``)."""

from typing import Any

from khai.harness.cv.report.plan_index import PastPlan
from khai.harness.workflow.plans.store import PlanStore


class WorkflowPlans:
    """The plans in ``store`` (``plan_index.PlanSource``)."""

    def __init__(self, store: PlanStore) -> None:
        self._store = store

    def plan_heads(self) -> list[tuple[Any, ...]]:
        """What tells whether a plan has changed."""
        return self._store.heads()

    def past_plan(self, plan_id: str) -> PastPlan:
        """One plan."""
        plan = self._store.plan(plan_id)
        return PastPlan(
            plan_id=plan.plan_id,
            owner=plan.owner,
            status=plan.status.value,
            reason=plan.reason,
            spec=plan.spec,
            parent_plan_id=plan.parent_plan_id,
            created_at=plan.created_at,
            started_at=plan.started_at,
            ended_at=plan.ended_at,
            continues=plan.continues,
        )


__all__ = ["WorkflowPlans"]
