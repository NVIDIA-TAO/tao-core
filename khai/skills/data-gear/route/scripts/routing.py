# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the failures of a round go: to mining, to generation, to a step of the site, or to a person.

The gap analysis gives a report with ranked failure groups. Every kind of failure that the model's analyzer
knows goes to mining. When the round can also generate, the failures of a cause go to the generator instead
when both are true: the root-cause ledger, which the gap analysis wrote, advises ``generate`` for the cause,
and the generator can make such rows. A failure of an unknown kind goes to a person (``needs_review``).

A site can have a step of its own that makes rows. The groups of failures that the user has approved for it go
there, and nowhere else (``split_own``), whatever the ledger advises and also when their kind is unknown.

These are plain functions: the same report always gets the same routing.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from typing import Any

from khai.core.cv.schema import kind_schemas
from khai.core.cv.validation import digest
from khai.core.cv.vocab import (
    ComponentKind,
    Disposition,
    Operation,
    Role,
    RoutingReason,
    RoutingStatus,
)
from khai.harness.cv.contracts import check_json
from khai.harness.cv.documents import SCHEMA_VERSION

LEDGER_SCHEMA = "khai.root-cause-ledger.v1"  # the gap analysis' root-cause ledger (its router's output)
TO_MINING = "every failure goes to mining"  # a round that generates for no cause
NO_ADVICE = "no cause is advised generate"

Component = Mapping[str, Any]  # what a failure is sent to: {component_id, version, configuration}


def check_routing(report: Mapping[str, Any], rules: Mapping[str, Component]) -> None:
    """``ValidationError`` when the report or the rules are malformed; ``ValueError`` when the report is not
    about the proxy set: failures of any other set must not steer the training."""
    check_json({"report": report, "rules": rules}, kind_schemas(ComponentKind.ROUTING)[0], "routing request")
    if report["context"]["dataset_role"] != Role.PROXY:
        raise ValueError("routing requires proxy evidence")


def route_by_kind(
    report: Mapping[str, Any], rules: Mapping[str, Component], kinds: Collection[str] | None = None
) -> dict[str, Any]:
    """The routing result of a checked proxy ``report`` under ``rules`` (failure kind -> where it goes): each
    failure, by rank, proposed to its kind's component or marked for review when no rule names its kind. With
    ``kinds``, failures of other kinds are left out. The report digest stays the whole report's.

    ``ValueError`` when the failure counts disagree. A failure may list fewer ``sample_ids`` than its
    ``affected_count`` (an analyzer can keep a sample of a large group), never more.
    """
    seen, decisions = set(), []
    for failure in sorted(report["failures"], key=lambda f: (f["rank"], f["id"])):
        if failure["id"] in seen:
            raise ValueError("duplicate failure identity")
        seen.add(failure["id"])
        if (
            len(failure["sample_ids"]) > failure["affected_count"]
            or failure["affected_count"] > failure["support"]
            or failure["support"] > report["sample_count"]
            or not math.isclose(failure["affected_fraction"], failure["affected_count"] / failure["support"])
        ):
            raise ValueError("inconsistent failure support")
        if kinds is not None and failure["kind"] not in kinds:
            continue
        rule = rules.get(failure["kind"])
        reason = RoutingReason.MATCHED_EXPLICIT_RULE if rule else RoutingReason.NO_ROUTING_RULE
        decisions.append(_decision(failure, rule, reason))
    result = {
        "schema_version": SCHEMA_VERSION,
        "task_profile": report["task_profile"],
        "report_digest": digest(report),
        "rules_digest": digest(rules),
        "status": _status(decisions),
        "decisions": decisions,
    }
    check_json(result, kind_schemas(ComponentKind.ROUTING)[1], "routing result")
    return result


def _decision(
    failure: Mapping[str, Any], component: Component | None, reason: RoutingReason
) -> dict[str, Any]:
    return {
        "failure_id": failure["id"],
        "disposition": Disposition.PROPOSE if component else Disposition.REVIEW,
        "reason_code": reason,
        "component": deepcopy(component) if component else None,
        "selectors": deepcopy(failure.get("selectors") or {}),
        "query_sample_ids": failure["sample_ids"][:],
    }


def _status(decisions: Sequence[Mapping[str, Any]]) -> RoutingStatus:
    """A routing's status: ``needs_review`` when a failure has no route, ``proposed`` when every one has,
    ``no_action`` when there is no failure."""
    if any(d["disposition"] == Disposition.REVIEW for d in decisions):
        return RoutingStatus.NEEDS_REVIEW
    return RoutingStatus.PROPOSED if decisions else RoutingStatus.NO_ACTION


def made_groups(
    failure: Mapping[str, Any], cause: Mapping[str, Any] | None, groups: Collection[str]
) -> list[str]:
    """The groups that the generator makes (``groups``) for the cause of a failure. This is the failure group
    itself when the generator can make it. Else the cause has the name of a failure type that a vision model
    defined, not of an attribute group: then they are the attribute groups that its failures violate, the most
    frequent first (``task_groups`` of its latest attempt), as far as the generator can make them. Empty when
    there is none."""
    if failure.get("slice") in groups:
        return [failure["slice"]]
    attempts = (cause or {}).get("attempts") or []
    found = attempts[-1].get("task_groups") or [] if attempts else []
    return [group for group in found if group in groups]


def round_choice(
    report: Mapping[str, Any], ledger: Mapping[str, Any] | None, groups: Collection[str], can_generate: bool
) -> tuple[dict[str, Any], list[Mapping[str, Any]]]:
    """The failures the round generates for and why: ``({share, reason, causes}, [failure])``; every other
    failure goes to mining (``with_advice``).

    The round generates for the failures of the open causes advised ``generate`` (``ledger``: the root-cause
    ledger the round's gap analysis wrote, whose causes are named by their failure group, a failure's
    ``slice``; None when it wrote none) that the generator can make (``groups``) when a generator is
    configured (``can_generate``), however small their part of the failures. ``share`` is that part of the
    open causes' failures: a failure of no ledger cause counts as open; one of a ``fixed`` or ``review``
    cause does not count. A failure type that a vision model defined is made through the attribute groups that
    its failures violate (``made_groups``): then ``causes`` has one entry for each of these groups, with the
    type in ``cause_name``. ``ValueError`` for a ledger of another schema.
    """
    if ledger is None:
        reason = "the gap analysis wrote no root-cause ledger, so there is no advice: " + TO_MINING
        return {"share": 0.0, "reason": reason, "causes": []}, []
    if ledger.get("schema_version") != LEDGER_SCHEMA:
        found = ledger.get("schema_version")
        raise ValueError(f"root-cause ledger schema {found!r}, expected {LEDGER_SCHEMA!r}")
    causes = {cause["name"]: (key, cause) for key, cause in ledger["causes"].items()}
    total, advice, chosen = 0, False, []
    for failure in report["failures"]:
        key, cause = causes.get(failure.get("slice"), (None, None))
        if cause is not None and cause["status"] != "open":
            continue
        total += failure["affected_count"]
        if ((cause or {}).get("suggestion") or {}).get("action") == Operation.GENERATE:
            advice = True
            if made := made_groups(failure, cause, groups):
                chosen.append((key, failure, made))
    if not chosen:
        why = "no cause advised generate is one the generator can make" if advice else NO_ADVICE
        return {"share": 0.0, "reason": f"{why}: {TO_MINING}", "causes": []}, []
    share = sum(failure["affected_count"] for _, failure, _ in chosen) / total
    counts: dict[tuple[str, str], dict[str, Any]] = {}
    for key, failure, made in chosen:
        for group in made:
            entry = counts.setdefault((key, group), {"cause": key, "name": group, "failures": 0})
            if group != failure["slice"]:
                entry["cause_name"] = failure["slice"]
            entry["failures"] += failure["affected_count"]
    keys = ", ".join(dict.fromkeys(key for key, _, _ in chosen))
    held = f"{keys}, advised generate and made by the generator, hold {share:.0%} of the open "
    held += "failures"
    if not can_generate:
        reason = f"{held}, but no generator is configured (/model sdg): {TO_MINING}"
        return {"share": share, "reason": reason, "causes": []}, []
    rest = "mines the others" if len(chosen) < len(report["failures"]) else "has none to mine"
    reason = f"{held}: the round generates for them and {rest}"
    return {"share": share, "reason": reason, "causes": list(counts.values())}, [f for _, f, _ in chosen]


def with_advice(
    routing: Mapping[str, Any],
    report: Mapping[str, Any],
    ledger: Mapping[str, Any] | None,
    groups: Collection[str],
    generator: Component | None,
) -> dict[str, Any]:
    """``routing`` (``route_by_kind``) with the round's choice (``round_choice``): the failures the round
    generates for go to ``generator`` (None: there is none) and every other failure keeps its explicit route
    (to mining), so a round may do both; ``choice.actions`` names the steps that got failures. ``groups``: the
    failure groups the generator can make. ``ledger``: the root-cause ledger, or None."""
    choice, failures = round_choice(report, ledger, set(groups), generator is not None)
    reference = (report.get("provenance") or {}).get("ledger")
    if reference is not None:
        choice["ledger"] = deepcopy(reference)
    sent = {failure["id"] for failure in failures}
    mined = [decision for decision in routing["decisions"] if decision["failure_id"] not in sent]
    generated = [_decision(failure, generator, RoutingReason.ADVISED_GENERATE) for failure in failures]
    steps = ((Operation.MINE, mined), (Operation.GENERATE, generated))
    choice = {"actions": [step.value for step, routed in steps if routed], **choice}
    decisions = mined + generated
    return {**routing, "status": _status(decisions), "decisions": decisions, "choice": choice}


def split_own(
    routing: Mapping[str, Any], report: Mapping[str, Any], groups: Collection[str], own: Component
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Take the failures of ``groups`` out of the ``routing`` of a ``report``, for the step of the site
    (``own``): the routing and the report without them, and their decisions (``with_own`` puts them back)."""
    failures = {one["id"]: one for one in report["failures"] if one.get("slice") in groups}
    routed = [one["failure_id"] for one in routing["decisions"] if one["failure_id"] in failures]
    taken = [_decision(failures[id], own, RoutingReason.MATCHED_EXPLICIT_RULE) for id in routed]
    left = [one for one in routing["decisions"] if one["failure_id"] not in failures]
    others = [one for one in report["failures"] if one["id"] not in failures]
    return {**routing, "decisions": left}, {**report, "failures": others}, taken


def with_own(routing: Mapping[str, Any], own: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``routing`` with the decisions for the step of the site, and the status of them all."""
    decisions = [*routing["decisions"], *own]
    return {**routing, "status": _status(decisions), "decisions": decisions}


__all__ = [
    "LEDGER_SCHEMA",
    "check_routing",
    "made_groups",
    "round_choice",
    "route_by_kind",
    "split_own",
    "with_advice",
    "with_own",
]
