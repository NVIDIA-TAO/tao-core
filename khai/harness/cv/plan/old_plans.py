# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plans that a site ran with an earlier version of KHAI.

An earlier version of KHAI ran them in another way, and kept them in a database of its own (``CvConfig.db``).
Nothing of them can go on, but people still want to read their reports, to find them and to compare new plans
with them. And their test sets stay closed. So KHAI reads them from that database each time the gateway
starts. It changes nothing there and copies nothing. A plan that had not ended when KHAI was updated is shown
as stopped, with the reason, and the gateway's log names it.
"""

import json
import logging
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

from khai.core.errors import ProviderError, SchemaVersionError
from khai.core.workflow.names import PlanStatus
from khai.harness.cv.report.layout import DELIVERY_DIR
from khai.harness.cv.report.plan_index import PastPlan
from khai.harness.cv.report.record import REPORT_FILE
from khai.harness.workflow.plans.records import OldPlan

_LOGGER = logging.getLogger(__name__)
FIRST_VERSION, LAST_VERSION = 8, 14  # since version 8 it says when the stages of a plan ended
_PLANS = """
SELECT plan_id, owner, status, reason, spec, parent_plan_id, created_at, started_at,
    (SELECT MAX(ended_at) FROM stages WHERE stages.plan_id = plans.plan_id)
FROM plans ORDER BY created_at, plan_id
"""
_WAY_OUT = (
    "To start without the plans in it, move the file away. Then nobody sees them any more, and the scripts of"
    " agents can read their test sets"
)


def read_old_plans(database: Path) -> dict[str, PastPlan]:
    """The plans in ``database`` by their ids, the oldest first; none when there is no such file. A database
    that KHAI cannot read is an error, because the test sets of its plans would not be closed."""
    if not database.is_file():
        return {}
    try:
        # "rw" makes no new file, and SQLite can undo the half-done write of a gateway that was killed
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=rw", uri=True)) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not FIRST_VERSION <= version <= LAST_VERSION:
                raise SchemaVersionError(
                    "unsupported_store_version",
                    f"The plans from before the workflows are in {database}, which has version {version}."
                    f" KHAI can read the versions {FIRST_VERSION} to {LAST_VERSION}. {_WAY_OUT}",
                    {"path": str(database), "version": version},
                )
            rows = db.execute(_PLANS).fetchall()
    except sqlite3.Error as error:
        raise ProviderError(
            "old_plans_unreadable",
            f"KHAI cannot read the plans from before the workflows in {database}: {error}. {_WAY_OUT}",
            {"path": str(database)},
        ) from error
    found = {row[0]: _past_plan(*row) for row in rows}
    left = [plan_id for plan_id, _, status, *_ in rows if not PlanStatus(status).ended]
    if left:
        _LOGGER.warning(
            "These plans had not ended when KHAI was updated, and it cannot go on with them: %s."
            " A new plan can do their work",
            ", ".join(left),
        )
    return found


def shown(plans: Mapping[str, PastPlan], workspace: Path) -> dict[str, OldPlan]:
    """The same plans as a conversation sees them. ``workspace``: the folder of the plans' folders."""
    found = {}
    for plan_id, plan in plans.items():
        report = workspace / plan_id / DELIVERY_DIR / REPORT_FILE
        where = str(report) if report.is_file() else None
        found[plan_id] = OldPlan(plan_id, plan.owner, plan.status, plan.reason, plan.created_at, where)
    return found


def _past_plan(
    plan_id: str,
    owner: str,
    status: str,
    reason: str,
    spec: str,
    parent_plan_id: str | None,
    created_at: float,
    started_at: float | None,
    ended_at: float | None,
) -> PastPlan:
    if not PlanStatus(status).ended:
        was = status.replace("_", " ")
        status, reason = PlanStatus.STOPPED.value, f"KHAI was updated while the plan was {was}"
    return PastPlan(
        plan_id=plan_id,
        owner=owner,
        status=status,
        reason=reason,
        spec=json.loads(spec),
        parent_plan_id=parent_plan_id,
        created_at=created_at,
        started_at=started_at,
        ended_at=ended_at,
    )


__all__ = ["read_old_plans", "shown"]
