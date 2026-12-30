# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plans of a gateway, as the search over past plans reads them
(``khai.harness.cv.report.plan_index``)."""

from collections.abc import Mapping
from typing import Any

from khai.harness.cv.report.plan_index import PastPlan
from khai.harness.workflow.plans.store import PlanStore


class SitePlans:
    """The plans in ``store`` and those that the site ran before (``old``, by their
    ids): a ``plan_index.PlanSource``."""

    def __init__(self, store: PlanStore, old: Mapping[str, PastPlan]) -> None:
        self._store, self._old = store, old

    def plan_heads(self) -> list[tuple[Any, ...]]:
        """What tells whether a plan has changed. An old one never does, but its files may be gone."""
        old = self._old.values()
        heads = [(one.plan_id, one.status, one.reason, one.started_at, one.ended_at) for one in old]
        return [*heads, *self._store.heads()]

    def past_plan(self, plan_id: str) -> PastPlan:
        """One plan."""
        if plan_id in self._old:
            return self._old[plan_id]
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


__all__ = ["SitePlans"]
