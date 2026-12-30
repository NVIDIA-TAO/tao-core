# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an earlier version of KHAI left on a site: three plans.

``old_site/`` is a copy of what that version wrote (its database as SQL, and the files of the plans that
later versions read), with ``SITE_FOLDER`` where the folder of the site was. That version is gone, so these
files are the only sample of what a site can still have.
"""

import sqlite3
from collections.abc import Iterable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from khai.core.errors import NotFoundError
from khai.harness.cv.plan.old_plans import read_old_plans
from khai.harness.cv.report.plan_index import PastPlan, PastPlans

SAMPLE = Path(__file__).resolve().parent / "old_site"
# Two plans that have ended, and one that was running when KHAI was updated. The second's data is no folder
ANNAS, BENS, CARLS = "plan-1", "plan-2", "plan-3"
OWNERS = {ANNAS: "anna-session", BENS: "ben-session", CARLS: "carl-session"}  # in the sample


def leave_old_plans(site: Path, owners: dict[str, str] | None = None) -> Path:
    """Write the three plans into the folder of a site, as the earlier version left them. ``owners`` gives
    plans to other conversations. Returns the database."""
    state = site / "state"
    for one in SAMPLE.rglob("*"):
        if one.is_file():
            target = state / one.relative_to(SAMPLE)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(one.read_text().replace("SITE_FOLDER", str(site)))
    script, database = state / "loop.sql", state / "loop.sqlite"
    with closing(sqlite3.connect(database)) as db:
        db.executescript(script.read_text())
        for plan_id, owner in (owners or {}).items():
            db.execute("UPDATE plans SET owner = ? WHERE plan_id = ?", (owner, plan_id))
        db.commit()
    script.unlink()
    return database


class History:
    """Plans for the index of past plans (``PlanSource``), and the search over them. ``without``: plans that
    it leaves out."""

    def __init__(self, site: Path, without: Iterable[str] = ()) -> None:
        database = leave_old_plans(site)
        self.workspace, self.index = site / "state" / "work", site / "state" / "plans.index"
        self.plans = {name: plan for name, plan in read_old_plans(database).items() if name not in without}
        self.search = PastPlans(self, self.workspace, self.index)

    def plan_heads(self) -> Sequence[Sequence[Any]]:
        """What tells whether a plan has changed."""
        return [(one.plan_id, one.status, one.ended_at) for one in self.plans.values()]

    def past_plan(self, plan_id: str) -> PastPlan:
        """One plan."""
        if plan_id not in self.plans:
            raise NotFoundError("unknown_plan", f"There is no plan {plan_id}")
        return self.plans[plan_id]
