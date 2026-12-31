# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a field of work plugs into the plans.

``PlanService`` keeps the plans and enforces the rules that hold for any work. ``PlanRequests`` says what a
request for a plan looks like, and what a change of one costs. ``PlanDomain`` says which gear a plan may run
next, how good a result is and what the user gets. The ones for CV are in ``khai.harness.cv.plan``.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from khai.core.workflow.names import PlanStatus
from khai.harness.workflow.compile import Approved, Kit
from khai.harness.workflow.plans.records import Plan, PlanLimits, Proposal
from khai.harness.workflow.store import RoundRecord, RunRecord

DELIVERY = "delivery"  # the folder in a plan's folder with what the user gets


@dataclass(frozen=True)
class Header:
    """What KHAI adds to a new plan: its id, when it was made (as text), the user's requests that it came from
    (``trace``) and, for a changed plan, the one that it replaces (``plan_id``, ``reason``)."""

    plan_id: str
    created_at: str
    trace: Mapping[str, Any]
    replaces: Mapping[str, str] | None = None


@dataclass(frozen=True)
class NewPlan:
    """A checked request as a plan. ``spec``: what was approved; it has the request itself (``source_task``)
    with its digest (``task_digest``) and what KHAI added to it (``defaults_applied``). ``resolved``: what the
    plan leaves to the site, as it is now; it is kept in the plan's record. ``servers``: see ``Plan``."""

    spec: Mapping[str, Any]
    limits: PlanLimits
    resolved: Mapping[str, Any] = field(default_factory=dict)
    servers: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlanFacts:
    """A plan with its ``runs``, one for each gear that has a workflow, in the order they started, and its
    ``folder``."""

    plan: Plan
    runs: tuple[RunRecord, ...]
    folder: Path

    @property
    def last(self) -> RunRecord | None:
        """The run of the newest gear."""
        return self.runs[-1] if self.runs else None

    @property
    def delivery(self) -> Path:
        """The folder with what the user gets."""
        return self.folder / DELIVERY


@dataclass(frozen=True)
class GearChoice:
    """A gear that may run next. ``gear``: its name in the workflow file; ``data-2`` is the second run of the
    gear ``data``. ``skill``: the skill that says how it works. ``start_from``: the ready file in the folder
    of that skill; empty: there is none, and the supervisor writes the whole file. ``leave_out``: the steps of
    the file that this plan has no use for. ``change``: what else to change in the file, each change in one
    sentence. ``why``: when to choose this gear."""

    gear: str
    skill: str
    start_from: str
    leave_out: tuple[str, ...] = ()
    change: tuple[str, ...] = ()
    why: str = ""


@dataclass(frozen=True)
class Verdict:
    """How the results of a plan stand. ``status``: what the plan would be if it ended now, and ``reason``
    why, in words. ``run_id``: the run whose result is the best, which is delivered; None: nothing can be
    delivered yet. ``result``: that result for people and agents. ``to_score``: whether the test set is scored
    with it at the end; not when the run has made nothing that the test set could judge."""

    status: PlanStatus
    reason: str
    run_id: str | None = None
    result: Mapping[str, Any] = field(default_factory=dict)
    to_score: bool = True


class PlanRequests(Protocol):
    """The requests for plans, on the site as it is configured now."""

    def draft(self, task: Any, before: PlanFacts | None = None) -> dict[str, Any]:
        """The request, complete and checked: ``task``, its ``digest``, and what the user is shown
        (``summary``, with its ``warnings``). ``before``: the plan that the new one goes on from, or whose
        place it takes."""
        ...

    def stale(self, draft: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """Why a draft cannot be approved any more, because the site has changed: ``code``, ``message`` and
        ``details``."""
        ...

    def create(self, proposal: Proposal, header: Header) -> NewPlan:
        """The plan of a proposal, exactly as it was shown."""
        ...

    def changed(self, draft: Mapping[str, Any], change: Mapping[str, Any]) -> Any:
        """The request of ``draft`` with the user's change in it. ``draft`` has the complete request
        (``task``) and says what of it KHAI had added (``defaults_applied``)."""
        ...

    def costs_more(self, spec: Mapping[str, Any], draft: Mapping[str, Any]) -> list[str]:
        """Why the user has to approve the changed plan ``draft``: what it can cost more, or does that the
        approved one does not. Empty: it only does less."""
        ...

    def continued(
        self, before: PlanFacts, draft: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]:
        """What the user has to know about a new plan ``draft`` that goes on from ``before``, which has ended:
        how far that one came and what is different now, and the warnings (``code``, ``message``,
        ``details``), such as that the new plan would stop at the same place. Never the score of the test
        set."""
        ...

    def kept_settings(self, before: Plan, draft: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
        """The settings of single steps that the user has agreed to in the plan ``before`` and that also hold
        for the new plan ``draft``, which takes its place or goes on from it. What the new request says itself
        comes first."""
        ...

    def terms(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """What the user has to know about how a new plan is run (``PlanDomain.terms``)."""
        ...


class PlanDomain(Protocol):
    """The work of a plan that exists, on the site with the servers that the plan was approved with."""

    def terms(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        """What the user has to know about how the plan is run, wherever the plan is shown."""
        ...

    # ---- while the plan runs -----------------------------------------------------------------------------
    def choices(self, facts: PlanFacts) -> Sequence[GearChoice]:
        """The gears that may run next; none: the plan is done."""
        ...

    def prepare(self, facts: PlanFacts, report: Callable[[str], None]) -> Mapping[str, Any]:
        """Get what the gears that may run next need on this site, such as the files of a model. What it
        returns is kept as the plan's ``prepared``, in the place of what was there. It is called before each
        gear, and again after a restart, so it has to skip what is there already.

        It can take long: ``report`` tells people how far it is, in a few words, and raises when the work has
        to stop. A ``ProviderError`` is a problem outside KHAI, so KHAI tries again later. With any other
        ``KhaiError`` the plan has failed, until the user resumes it."""
        ...

    def approved(self, facts: PlanFacts, gear: str) -> tuple[Approved, Kit]:
        """What the plan allows the workflow file of a gear. ``KhaiError`` when this site cannot run the gear
        now, whatever the file says."""
        ...

    def plan_values(self, facts: PlanFacts, gear: str) -> Mapping[str, Any]:
        """The values that the workflow file of a gear can use (``${plan.…}``), for the plan's status. So they
        are also there for a gear that the site cannot run now."""
        ...

    def verdict(self, facts: PlanFacts) -> Verdict:
        """How the results stand, from what the runs have handed on. Never from the score of the test set."""
        ...

    def view(self, facts: PlanFacts) -> dict[str, Any]:
        """What the plan's status shows besides its state, for people and agents."""
        ...

    def report(self, facts: PlanFacts) -> None:
        """Write the report of a plan that goes on, as things stand."""
        ...

    # ---- the end -----------------------------------------------------------------------------------------
    def deliver(self, facts: PlanFacts, verdict: Verdict) -> dict[str, Any]:
        """Put what the user gets into the delivery folder, with the final report, and say what is there. The
        plan already has the status it ends with. The same again gives the same."""
        ...

    # ---- words for the user ------------------------------------------------------------------------------
    def started_text(self, facts: PlanFacts) -> str:
        """What the user should know when the plan starts. Empty: nothing more."""
        ...

    def progress_text(self, facts: PlanFacts, run: RunRecord, round: RoundRecord | None) -> str:
        """What a round that has ended has brought, or for None the whole gear, in one sentence without its
        full stop. Empty: there is nothing to say about it."""
        ...

    def ended_text(self, facts: PlanFacts) -> str:
        """The result of a plan that has ended: the numbers, and where the files are."""
        ...


__all__ = [
    "DELIVERY",
    "GearChoice",
    "Header",
    "NewPlan",
    "PlanDomain",
    "PlanFacts",
    "PlanRequests",
    "Verdict",
]
