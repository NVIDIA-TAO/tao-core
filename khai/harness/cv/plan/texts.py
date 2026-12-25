# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI says in the chat about a CV plan.

Every number comes from the results that KHAI has saved, never from an agent. A round and a gear get one
sentence each, without its full stop. The end of a plan gets two short paragraphs: the result, and then what
it took and where it is.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from khai.core.workflow.names import PlanStatus
from khai.harness.cv.approval import duration_text
from khai.harness.cv.plan.results import target_text
from khai.harness.cv.plan.spec import TEST_SET_HOURS, PlannedWork
from khai.harness.cv.report.record import START, TEST_NOT_GIVEN
from khai.harness.cv.targets import ACCURACY, wanted
from khai.harness.workflow.plans.records import Plan
from khai.harness.workflow.store import FAILED_ROUND

# Why the work went no further: the reasons of a run, and the names that the report has for some of them
_WHY = {
    "completed": "every step has run",
    "target_met": "the target is met",
    "max_rounds": "every round has run",
    "no_failures": "the gap analysis found nothing left to fix",
    "needs_review": "there is a kind of failure that no rule covers",
    "no_data_left": "no new row was found to train on",
    "budget": "the GPU budget is used up",
    "wall_clock": "its time is up",
    "wall_time": "its time is up",
    "user": "the user stopped it",
    "supervisor": "the plan supervisor ended it",
}
_CUT_OFF = ("user_stop", "budget", "wall_time", "supervisor")  # such an end can come in the middle of a round


def limits_text(constraints: Mapping[str, Any]) -> str:
    """How much a plan may use, and what it does not promise. ``constraints``: the limits as its proposal
    showed them (``execution_constraints``)."""
    budget, runtime = constraints["budget"], constraints.get("runtime")
    gpus, rounds = budget["gpu_count"], constraints["rounds"]
    each = f"; a step on a GPU gets {_count(gpus, 'GPU')}" if gpus else ""
    limits = [f"{budget['limit_hours']:g} GPU-hours (hours x GPUs{each})"]
    if runtime:
        limits.append(f"{duration_text(runtime['limit_seconds'])} from its start")
    loops = "target_met" in rounds["early_stop_reasons"]  # other work is done once
    if loops:
        limits.append(_count(rounds["maximum"], "round"))
    text = [
        f"The plan may use at most {_and(limits)}. When a limit is reached, KHAI stops what runs. That takes"
        " a moment, so it can use a little more."
    ]
    if loops:
        text.append("It ends earlier when the target is met or when more rounds would bring nothing.")
    if hours := budget.get(TEST_SET_HOURS):
        more = f"{hours:g} GPU-hour{'' if hours == 1 else 's'}"
        text.append(f"The score on the test set comes last, and may use {more} on top of that.")
    if target := (constraints.get("deployment") or {}).get("target"):
        text.append(
            f"The plan keeps your deployment target ({', '.join(map(str, target.values()))}), but no step"
            " makes a file for it yet: you get the trained model."
        )
    return " ".join(text)


def why(reason: str, work: PlannedWork) -> str:
    """Why a gear or a plan has ended, as the rest of a sentence."""
    if reason == "no_gain":
        times = "the last round" if work.patience == 1 else f"the last {work.patience} rounds"
        return f"{times} brought no better model"
    if reason == "max_rounds" and not work.is_loop:
        reason = "completed"
    return _WHY.get(reason, f"a step of the workflow said so ({reason.replace('_', ' ')})")


def _model(work: PlannedWork, whose: str = "the") -> str:
    """What a plan's model is: the best of several, the one that it trained, or the one that it only
    looked at."""
    return f"{whose} {'best model' if work.is_judged else 'trained model' if work.trains else 'model'}"


# ---- while the plan runs -----------------------------------------------------------------------------------
def round_text(work: PlannedWork, state: str, made: Mapping[str, Any]) -> str:
    """What a round has brought. ``made``: its record (``khai.harness.cv.report.rounds``)."""
    metric, effect = work.targets[ACCURACY]["metric"], made["effect"]
    name = f"round {made['iteration']} of {work.rounds}"
    if state == FAILED_ROUND:
        return f"{name} has failed, and the plan goes on with the best model so far"
    before, after = effect["metric_before"].get(metric), effect["metric_after"].get(metric)
    if after is None:
        reason = effect["check"]["cause"]
        return f"{name} has trained no model" + (f", because {why(reason, work)}" if reason else "")
    earlier = "" if before is None else f"; the best one before it had {before:.3f}"
    rows = _count(made["action"]["trained_rows"], "row")
    return (
        f"{name} has trained a model on {rows}, which reaches {metric} {after:.3f} on the proxy set{earlier}"
    )


def gear_text(work: PlannedWork, model: str, reason: str, judged: Mapping[str, Mapping[str, Any]]) -> str:
    """What a gear has brought. ``judged``: the targets with the values of its best result."""
    text = f"the work with the model {model} has ended, because {why(reason, work)}"
    goal = judged[ACCURACY]
    if goal["value"] is None:
        return text
    return f"{text}: {_model(work, 'its')} reaches {_score(goal)}"


def _score(judged: Mapping[str, Any]) -> str:
    """A measured value and its target."""
    text = f"{judged['metric']} {judged['value']:.3f} on the proxy set"
    if judged["target"] is None:
        return text
    return f"{text}, and the target is {wanted(judged)}"


# ---- the end -----------------------------------------------------------------------------------------------
def ended_text(plan: Plan, work: PlannedWork) -> str:
    """The result of a plan that has ended, from its delivery (``khai.harness.cv.report.delivery``)."""
    found = plan.delivery
    result = [_how_it_ended(plan, work), *_result(work, found), _test_set(work, found["test"])]
    rest = [_cost(found["gpu_hours"]), _files(found)]
    if found["next"] and plan.status is not PlanStatus.FAILED:
        rest.append(f"What you can do next: {'; '.join(found['next'])}.")
    return "\n\n".join(" ".join(filter(None, block)) for block in (result, rest))


def _how_it_ended(plan: Plan, work: PlannedWork) -> str:
    if plan.status is PlanStatus.FAILED:
        return ""  # the chat has said so, with the error
    over = _rounds_over(plan.delivery)
    after = f" after {_count(over, 'round')}" if over and work.is_loop else ""
    if plan.status is PlanStatus.STOPPED:
        return f"Plan {plan.plan_id} was stopped{after}."
    if plan.status is PlanStatus.CANDIDATE_FOUND:
        return f"Plan {plan.plan_id} has ended{after}."  # the next sentence says that the target was met
    return f"Plan {plan.plan_id} has ended{after}, because {why(plan.delivery['stop'], work)}."


def _rounds_over(found: Mapping[str, Any]) -> int:
    """How many rounds the work has had, without one that was cut off before it had judged its model."""
    rounds = [row for row in found.get("rounds") or () if "choice" in row]  # the others are the start models
    cut_off = found["stop"] in _CUT_OFF
    return sum(row["kept"] is not None or not cut_off for row in rounds)


def _result(work: PlannedWork, found: Mapping[str, Any]) -> Iterator[str]:
    """What came out of the work, one or more sentences for each thing."""
    goal, outcome = found["targets"][ACCURACY], found["outcome"] or {}
    if goal["value"] is not None:
        said = ""
        if work.is_judged and goal["target"] is not None:
            met = all(one["met"] for one in found["targets"].values() if one["target"] is not None)
            said = f"**The target was {'met' if met else 'not met'}:** "
        yield _sentence(f"{said}{_model(work)} reaches {_score(goal)}")
        start = found["kpi_change"]["baseline"]
        if work.trains and found["round"] == START:
            yield "That is the start model: no training has made a better one."
        elif work.trains and start is not None:
            yield f"The start model had {start:.3f}."
    elif work.trains:
        scored = f"{_model(work)} was not scored on the proxy set"
        yield _sentence(scored) if found["model"] else "It has made no model."
    for name, one in found["targets"].items():
        if name != ACCURACY and one["target"] is not None and not one["met"]:
            yield f"Its {target_text(one)}."
    if gaps := outcome.get("gap_analysis"):
        groups = _count(gaps["failure_groups"], "group")
        yield f"The gap analysis{_whose(work, gaps)} found {groups} of failures."
    if mined := outcome.get("mining"):
        yield f"It has mined {_count(mined['mined'], 'row')} from the data pool."


def _whose(work: PlannedWork, gaps: Mapping[str, Any]) -> str:
    """Whose failures a gap analysis found, when the plan has more than one model."""
    if not work.trains:
        return ""
    return f" of {'the start model' if gaps['checkpoint'] == START else _model(work)}"


def _test_set(work: PlannedWork, test: Mapping[str, Any]) -> str:
    """The score of the test set, or why there is none; empty when the user has given no test set."""
    score = test["score"]
    if test["test_set"] == TEST_NOT_GIVEN:
        return ""
    if score is None or "winner" not in score:
        return f"Test set: {test['test_set']}."
    start = "" if score["baseline"] is None else f", and the start model {score['baseline']:.3f}"
    return (
        f"On the test set, which has decided nothing, {_model(work)} has {score['metric']}"
        f" {score['winner']:.3f}{start}."
    )


def _cost(hours: Mapping[str, float]) -> str:
    more = f", plus {hours['test_set']:.2f} for the test set" if hours["test_set"] else ""
    return f"It used {hours['used']:.2f} of {hours['budget']:g} GPU-hours{more}."


def _files(found: Mapping[str, Any]) -> str:
    """Where everything is."""
    things = ["the report"]
    if found["model"]:
        things.insert(0, f"the model ({found['model_size']['text']})")
    if len(found["files"]) > bool(found["model"]):
        things.append("the other files")
    are = "is" if len(things) == 1 else "are"
    return _sentence(f"{_and(things)} {are} in the folder {found['directory']}")


def _and(things: Sequence[str]) -> str:
    """``a, b and c``."""
    return " and ".join(filter(None, [", ".join(things[:-1]), things[-1]]))


def _count(number: int, thing: str) -> str:
    return f"{number:,} {thing}{'' if number == 1 else 's'}"


def _sentence(text: str) -> str:
    """``text`` as a sentence of its own."""
    return f"{text[0].upper()}{text[1:]}."


__all__ = ["ended_text", "gear_text", "limits_text", "round_text", "why"]
