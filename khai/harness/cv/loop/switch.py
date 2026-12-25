# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gateway runs its plans one way at a time: as segments, or as workflows (``CvConfig.plans``).

The plans of each way are in a database of their own, and only that way can go on with them. So a gateway that
is switched while a plan has not ended would leave the plan where it is, and nobody would hear of it.
"""

from khai.core.errors import ConflictError
from khai.core.workflow.names import PlanStatus
from khai.harness.cv.loop.records import LoopStatus
from khai.harness.cv.loop.store import LoopStore
from khai.harness.cv.plan.gateway import DATABASE
from khai.harness.cv.site import SEGMENTS, WORKFLOWS, CvConfig
from khai.harness.workflow.plans.store import PlanStore
from khai.harness.workflow.store import WorkflowStore


def refuse_unfinished(config: CvConfig) -> None:
    """``ConflictError`` (``unfinished_plans``) while plans of the way that ``config`` does not choose have
    not ended. A plan that has failed counts when KHAI would have resumed it by itself."""
    if config.plans == WORKFLOWS:
        other, left = SEGMENTS, _segments(config)
    else:
        other, left = WORKFLOWS, _workflows(config)
    if left:
        raise ConflictError(
            "unfinished_plans",
            f"Plans are set to run as {config.plans}, but these run as {other} and have not ended:"
            f' {", ".join(left)}. Write "plans": "{other}" in {config.site}, start the gateway again, and let'
            " them end or stop them. After that you can change it",
            {"path": str(config.site), "plans": left},
        )


def _segments(config: CvConfig) -> list[str]:
    if not config.db.is_file():
        return []
    store = LoopStore(config.db)
    try:
        return [
            plan.plan_id
            for plan in store.plans()
            if not plan.status.terminal
            or (
                plan.status is LoopStatus.FAILED
                and plan.auto_resume_at is not None
                and store.replaced_by(plan.plan_id) is None
            )
        ]
    finally:
        store.close()


def _workflows(config: CvConfig) -> list[str]:
    database = config.db.with_name(DATABASE)
    if not database.is_file():
        return []
    store = WorkflowStore(database)
    try:
        open_ones = [status for status in PlanStatus if not status.ended]
        return [plan.plan_id for plan in PlanStore(store).plans(statuses=open_ones)]
    finally:
        store.close()


__all__ = ["refuse_unfinished"]
