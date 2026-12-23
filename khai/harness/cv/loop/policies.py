# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loop policies of the KHAI CV service: what a plan's ``loop`` (``Request.loop``) allows after
a stage ends.

``OptimizePolicy`` is the DEFT loop: an ended stage's verdict decides which gear runs next
(``next_stage``), whether the supervisor proposes another model (``propose``) or ends the plan
(``finish``); follow-ups and close do not apply. ``TaskPolicy`` is a task plan: its stage ends and
the plan waits idle for a follow-up (``follow_up``) or a ``close``; it has no supervisor decisions.

``Allowed`` maps each command (``next_stage``, ``propose``, ``finish``, ``follow_up``, ``close``)
to ``{"allowed": bool, "code", "reason", "details", "gears"}`` — ``code``/``details`` are the
refusal the service raises when the command is not allowed (``raise_refusal`` picks the error
kind), ``gears`` the per-gear entries of ``next_stage``. ``after_stage`` reads a ``PolicyView``
(``NextStage.policy_view`` builds one) and never raises.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from khai.core.errors import ConflictError, ValidationError
from khai.harness.cv.loop.records import LoopStatus, Plan, Stage, StageStatus
from khai.harness.cv.loop.service.state import checkpoint
from khai.harness.cv.targets import concerns, unmet_text

# Every command a policy's ``allowed`` reports.
COMMANDS = ("next_stage", "propose", "finish", "follow_up", "close")


# Which error kind each refusal code raises (the same kinds the guards had in ``next_stage.py``).
_VALIDATION = {
    "nothing_unmet_for_gear",
    "gear_not_offered",
    "gear_does_not_address",
    "missing_datasets",
}


@dataclass(frozen=True)
class PolicyView:
    """What a policy sees of a plan: its status, its latest stage with what it left unmet, the
    stages of that stage's attempt, the site's offered gears, the dataset roles the plan binds
    (``datasets``) and each gear's declared workflow's required dataset roles
    (``workflow_roles``)."""

    plan_id: str
    status: LoopStatus
    latest: Stage | None
    attempt_stages: tuple[Stage, ...]
    verdict: Mapping[str, Any] | None
    offered: Mapping[str, Mapping[str, Any]]
    datasets: tuple[str, ...] = ()
    workflow_roles: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


Allowed = dict[str, Mapping[str, Any]]


def _entry(
    allowed: bool,
    code: str | None = None,
    reason: str | None = None,
    details: Mapping[str, Any] | None = None,
    gears: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """One ``Allowed`` entry; ``code``/``details`` are the refusal when ``allowed`` is False (or a
    per-gear entry is)."""
    entry = {"allowed": allowed}
    if code is not None:
        entry["code"] = code
    if reason is not None:
        entry["reason"] = reason
    if details:
        entry["details"] = dict(details)
    if gears is not None:
        entry["gears"] = dict(gears)
    return entry


def raise_refusal(entry: Mapping[str, Any]) -> None:
    """Raise the refusal a disallowed ``Allowed`` entry describes."""
    code, details = entry.get("code") or "command_not_allowed", dict(entry.get("details") or {})
    kind = ValidationError if code in _VALIDATION else ConflictError
    raise kind(code, entry.get("reason") or "The command is not allowed now", details)


def require(allowed: Allowed, command: str) -> Mapping[str, Any]:
    """``command``'s ``Allowed`` entry, or its refusal raised (``raise_refusal``)."""
    entry = allowed.get(command) or {}
    if not entry.get("allowed"):
        raise_refusal(entry)
    return entry


class LoopPolicy(Protocol):
    """A plan's policy: what each command may do once its stage ends (``after_stage``) and the
    status the plan takes when a stage ends (``outcome``)."""

    id: str

    def after_stage(self, view: PolicyView) -> Allowed: ...

    def outcome(self, view: PolicyView) -> LoopStatus: ...


class OptimizePolicy:
    """The DEFT loop's guards: the gates ``next_stage`` had, unchanged — the latest stage must have
    succeeded and given a checkpoint (``stage_not_ready``), something must be unmet
    (``nothing_unmet_for_gear``), the gear must be offered (``gear_not_offered``, applied by the
    caller for a gear not in ``gears``), must address what is unmet (``gear_does_not_address``),
    must not have run in this attempt (``gear_already_ran``) and its workflow must not need
    dataset roles the plan does not bind (``missing_datasets``)."""

    id = "optimize"

    def after_stage(self, view: PolicyView) -> Allowed:
        allowed: Allowed = {}
        deciding = view.status is LoopStatus.AWAITING_DECISION
        allowed["propose"] = (
            _entry(True)
            if deciding
            else _entry(False, "loop_not_awaiting_decision", f"The loop is {view.status.value}",
                        {"status": view.status.value})
        )
        allowed["finish"] = dict(allowed["propose"])
        allowed["next_stage"] = self._next_stage(view, deciding)
        # A follow-up between the loop's stages is an engine code stage only (``follow_up``
        # resolves and checks the change): it runs an extra Job without changing the plan shape.
        allowed["follow_up"] = dict(allowed["propose"])
        allowed["close"] = _entry(
            False, "not_a_task_plan",
            f"Plan {view.plan_id} is an optimize plan: it has no close",
            {"loop": self.id},
        )
        return allowed

    def _next_stage(self, view: PolicyView, deciding: bool) -> dict[str, Any]:
        latest = view.latest
        if not deciding or latest is None:
            return _entry(
                False, "loop_not_awaiting_decision", f"The loop is {view.status.value}",
                {"status": view.status.value},
            )
        if latest.status is not StageStatus.SUCCEEDED or not checkpoint(latest):
            return _entry(
                False, "stage_not_ready",
                "A next stage starts from the checkpoint of the attempt's latest stage, which must"
                " have succeeded and given one",
                {"attempt": latest.attempt, "stage": latest.gear, "status": latest.status.value},
            )
        found = view.verdict or {}
        missing = concerns(found)
        if not missing:
            why = "; ".join(found.get("reasons", []))
            return _entry(
                False, "nothing_unmet_for_gear",
                "The latest stage left nothing unmet for a gear to work on"
                f"{': ' + why if why else ''}",
                {"verdict": found},
            )
        gears = {
            name: self._gear(view, name, gear, missing, found)
            for name, gear in sorted(view.offered.items())
        }
        return _entry(True, gears=gears)

    def _gear(
        self,
        view: PolicyView,
        name: str,
        gear: Mapping[str, Any],
        missing: set[str],
        found: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Whether a stage of ``name`` may run next and why not: its declared ``addresses`` must
        intersect the concerns the latest stage left unmet."""
        addresses = set(gear.get("addresses", []))
        if not addresses & missing:
            return _entry(
                False, "gear_does_not_address",
                f"{name} addresses {', '.join(sorted(addresses)) or 'nothing'}; the latest stage"
                f" left {', '.join(sorted(missing))} unmet ({unmet_text(found)})",
                {
                    "gear": name,
                    "addresses": sorted(addresses),
                    "unmet": sorted(missing),
                    "verdict": found,
                },
            )
        if any(stage.gear == name for stage in view.attempt_stages):
            return _entry(
                False, "gear_already_ran",
                f"Attempt {view.latest.attempt} already ran a {name} stage; a gear runs once in an attempt",
                {"attempt": view.latest.attempt, "gear": name},
            )
        missing_roles = sorted(set(view.workflow_roles.get(name, ())) - set(view.datasets))
        if missing_roles:
            return _entry(
                False, "missing_datasets",
                f"{name}'s workflow needs dataset roles {', '.join(missing_roles)},"
                " which the plan does not bind",
                {"gear": name, "missing_datasets": missing_roles},
            )
        return _entry(True)

    def outcome(self, view: PolicyView) -> LoopStatus:
        return LoopStatus.AWAITING_DECISION


class TaskPolicy:
    """A task plan: its stage runs and ends, then the plan waits idle for a follow-up or a close;
    the DEFT commands (``next_stage``, ``propose``, ``finish``) are refused
    (``not_an_optimize_plan``)."""

    id = "task"

    def after_stage(self, view: PolicyView) -> Allowed:
        idle = view.status is LoopStatus.IDLE
        entry = (
            _entry(True)
            if idle
            else _entry(
                False, "plan_not_idle",
                f"Plan {view.plan_id} is {view.status.value}: only an idle task plan"
                " takes a follow-up or closes",
                {"status": view.status.value},
            )
        )
        refused = _entry(
            False, "not_an_optimize_plan",
            f"Plan {view.plan_id} is a task plan: it has no supervisor decisions",
            {"loop": self.id},
        )
        return {
            "next_stage": refused,
            "propose": refused,
            "finish": refused,
            "follow_up": dict(entry),
            "close": dict(entry),
        }

    def outcome(self, view: PolicyView) -> LoopStatus:
        return LoopStatus.IDLE


POLICIES: dict[str, LoopPolicy] = {
    "optimize": OptimizePolicy(),
    "task": TaskPolicy(),
}


def policy_of(plan: Plan) -> LoopPolicy:
    """The plan's policy: ``spec.loop`` when the plan was compiled with one, else ``optimize``."""
    return POLICIES[plan.spec.get("loop", "optimize")]
