# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI says in the chat about a CV plan.

Every number comes from the results that KHAI has saved, never from an agent. What a round and a gear have
brought says the class of the gear (``khai.harness.cv.plan.gear``), with the words of this module, and a
round adds what it has used. The end of a plan gets two short paragraphs: the result, and then what it took
(GPU-hours and planning-model tokens) and where it is.
"""

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from khai.core.workflow.names import PlanStatus, StepType
from khai.core.workflow.references import has_reference
from khai.harness.cv.limits import most_text
from khai.harness.cv.plan.results import misses_text, number_text, target_text
from khai.harness.cv.plan.spec import (
    EXTRA_GEARS,
    EXTRA_STEPS,
    MINED_ROWS,
    TEST_SET_HOURS,
    PlannedWork,
)
from khai.harness.cv.report.record import START, TEST_NOT_GIVEN
from khai.harness.cv.report.tables import settings_text
from khai.harness.cv.targets import ACCURACY, LATENCY_METRIC, MEMORY_METRIC, wanted
from khai.harness.cv.task import ONE_GPU_MODEL
from khai.harness.workflow.plans.records import Plan
from khai.harness.workflow.words import how_many, listed

if TYPE_CHECKING:
    from khai.harness.cv.plan.gear import Gears

# Why the work went no further: the reasons of a run, and the names that the report has for some of them. The
# gears have more (``Gear.stops``)
_WHY = {
    "completed": "every step has run",
    "target_met": "the target is met",
    "accuracy_met": "the model is accurate enough",
    "max_rounds": "every round has run",
    "budget": "the GPU budget is used up",
    "wall_clock": "its time is up",
    "wall_time": "its time is up",
    "user": "the user stopped it",
    "user_stop": "the user stopped it",
    "supervisor": "the plan supervisor ended it",
}
_CUT_OFF = ("user_stop", "budget", "wall_time", "supervisor")  # such an end can come in the middle of a round


def limits_text(constraints: Mapping[str, Any], gears: "Gears") -> str:
    """How much a plan may use, and what it does not promise. ``constraints``: the limits as its proposal
    showed them (``execution_constraints``)."""
    budget, rounds = constraints["budget"], constraints["rounds"]
    gpus = budget["gpu_count"]
    each = f"a step on a GPU gets {how_many(gpus, 'GPU')}" if gpus else ""
    if budget.get("gpu_count_basis") == ONE_GPU_MODEL:
        each += ", because the model runs on one"
    loops = "target_met" in rounds["early_stop_reasons"]  # other work is done once
    text = [most_text(constraints, each, [how_many(rounds["maximum"], "round")] if loops else [])]
    if loops:
        text.append("It ends earlier when the target is met or when more rounds would bring nothing.")
    if mined := rounds.get(MINED_ROWS):
        text.append(
            "Before a round mines, an agent looks at the failures. It may limit how many rows the round"
            f" takes, to between {mined['min']:,} and {mined['max']:,}. It has no say when you give a number"
            " yourself, or say that you want no limit."
        )
    text += [_step_text(uses, one) for uses, one in (constraints.get(EXTRA_STEPS) or {}).items()]
    has = constraints.get(EXTRA_GEARS) or {}
    text += [gear.limits_text(has[gear.name], constraints) for gear in gears.extra if gear.name in has]
    if hours := budget.get(TEST_SET_HOURS):
        more = f"{hours:g} GPU-hour{'' if hours == 1 else 's'}"
        text.append(f"The score on the test set comes last, and may use {more} on top of that.")
    text += [gear.absent_text(constraints) for gear in gears.extra if gear.name not in has]
    return " ".join(filter(None, text))


def _step_text(uses: str, step: Mapping[str, Any]) -> str:
    """What the plan does with a step of the site's own skills."""
    settings = {name: one for name, one in step["settings"].items() if not has_reference(one)}
    said = [
        settings_text(settings) if settings else "",
        how_many(step["gpus"], "GPU") if step["gpus"] else "no GPU",
        "an agent does it" if step["type"] == StepType.AGENT.value else "",
        f"it calls {listed(step['servers'])}" if step.get("servers") else "",
    ]
    purpose = " ".join(step["purpose"].split()).rstrip(".")
    details = "; ".join(filter(None, said))
    return f'It also runs {uses}, a step that this site has added: "{purpose}" ({details}).'


def why(reason: str, work: PlannedWork, gears: "Gears") -> str:
    """Why a gear or a plan has ended, as the rest of a sentence."""
    if reason == "no_gain":
        times = "the last round" if work.patience == 1 else f"the last {work.patience} rounds"
        return f"{times} brought no better model"
    if reason == "max_rounds" and not work.is_loop:
        reason = "completed"
    if known := gears.stops.get(reason):
        return known.why
    return _WHY.get(reason, f"a step of the workflow said so ({reason.replace('_', ' ')})")


def model_text(work: PlannedWork, whose: str = "the") -> str:
    """What a plan's model is: the best of several, the one that it trained, or the one that it only
    looked at."""
    return f"{whose} {'best model' if work.is_judged else 'trained model' if work.trains else 'model'}"


def shown_of_engine(work: PlannedWork, measured: Collection[str]) -> list[str]:
    """The numbers of an engine that the user hears of: those with a limit, or else the two that people ask
    for first."""
    limited = [one["metric"] for one in work.targets.values() if one["metric"] in measured]
    return list(dict.fromkeys(limited)) or [one for one in (LATENCY_METRIC, MEMORY_METRIC) if one in measured]


def reaches(work: PlannedWork, effect: Mapping[str, Any]) -> str:
    """How good the model of a round is, beside the best one before it; empty without a score."""
    metric = work.targets[ACCURACY]["metric"]
    before, after = effect["metric_before"].get(metric), effect["metric_after"].get(metric)
    if after is None:
        return ""
    earlier = "" if before is None else f"; the best one before it had {before:.3f}"
    return f"reaches {metric} {after:.3f} on the proxy set{earlier}"


def score_text(judged: Mapping[str, Any]) -> str:
    """A measured value and its target."""
    text = f"{judged['metric']} {judged['value']:.3f} on the proxy set"
    if judged["target"] is None:
        return text
    return f"{text}, and the target is {wanted(judged)}"


# ---- the end -----------------------------------------------------------------------------------------------
def ended_text(plan: Plan, work: PlannedWork, gears: "Gears") -> str:
    """The result of a plan that has ended, from its delivery (``khai.harness.cv.report.delivery``)."""
    found = plan.delivery
    result = [_how_it_ended(plan, work, gears), *_result(work, found), _test_set(work, found)]
    rest = [_cost(found["gpu_hours"], found.get("planning_model")), _files(found)]
    if plan.status is not PlanStatus.FAILED:
        if found["next"]:
            rest.append(f"What you can do next: {'; '.join(found['next'])}.")
        if found.get("can_continue") and (found["next"] or plan.status is PlanStatus.STOPPED):
            rest.append("A new plan can go on from this one. It does not repeat the finished steps.")
    return "\n\n".join(" ".join(filter(None, block)) for block in (result, rest))


def _how_it_ended(plan: Plan, work: PlannedWork, gears: "Gears") -> str:
    if plan.status is PlanStatus.FAILED:
        return ""  # the chat has said so, with the error
    over = {
        "round": _rounds_over(plan.delivery) if work.is_loop else 0,
        "trial": sum(map(_is_over, plan.delivery.get("trials") or ())),
        "small copy": sum(map(_is_over, plan.delivery.get("copies") or ())),
    }
    ran = [how_many(number, thing) for thing, number in over.items() if number]
    after = f" after {listed(ran)}" if ran else ""
    if plan.status is PlanStatus.STOPPED:
        return f"Plan {plan.plan_id} was stopped{after}."
    if plan.status is PlanStatus.CANDIDATE_FOUND:
        return f"Plan {plan.plan_id} has ended{after}."  # the next sentence says that the target was met
    return f"Plan {plan.plan_id} has ended{after}, because {why(plan.delivery['stop'], work, gears)}."


def _rounds_over(found: Mapping[str, Any]) -> int:
    """How many rounds the work has had, without one that was cut off before it had judged its model."""
    rounds = [row for row in found.get("rounds") or () if "choice" in row]  # the others are the start models
    cut_off = found["stop"] in _CUT_OFF and not found.get("trials") and not found.get("copies")
    return sum(_is_over(row) or not cut_off for row in rounds)


def _is_over(row: Mapping[str, Any]) -> bool:
    """Whether a round, a trial or a small copy has judged its model, or has failed."""
    return row["kept"] is not None or "failed" in row


def _delivered_copy(found: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The small copy that the user gets; None when it is another model."""
    return next((one for one in found.get("copies") or () if one["copy"] == found["round"]), None)


def _result(work: PlannedWork, found: Mapping[str, Any]) -> Iterator[str]:
    """What came out of the work, one or more sentences for each thing."""
    goal, outcome, copy = found["targets"][ACCURACY], found["outcome"] or {}, _delivered_copy(found)
    trained_in = copy["made_from"] if copy else found["round"]
    tried = [trial["settings"] for trial in found.get("trials") or () if trial["trial"] == trained_in]
    if goal["value"] is not None:
        said = _how_the_targets_stand(found["targets"]) if work.is_judged else ""
        model = f"the small copy at {copy['precision']}" if copy else model_text(work)
        yield _sentence(f"{said}{model} reaches {score_text(goal)}")
        if copy:
            yield from _engine_of(work, copy, found["targets"])
        for settings in tried:
            made = "the model that it was made from" if copy else "it"
            yield f"A trial of the search has made {made}, with {settings_text(settings)}."
        start = found["kpi_change"]["baseline"]
        if work.trains and trained_in == START:
            yield f"That is {'a copy of ' if copy else ''}the start model: no training has made a better one."
        elif (work.trains or copy) and start is not None:
            yield f"The start model had {start:.3f}."
    elif work.trains:
        scored = f"{model_text(work)} was not scored on the proxy set"
        yield _sentence(scored) if found["model"] else "It has made no model."
    # an earlier model may have copies too, which say nothing about this one
    of_it = [one for one in found.get("copies") or () if one["made_from"] == found["round"]]
    of_copies = [one for one in of_it if one["misses"]]
    for name, one in found["targets"].items():
        known = any(one["metric"] in other["measured"] for other in of_copies) and one["value"] is None
        if name != ACCURACY and one["target"] is not None and not one["met"] and not known:
            yield f"Its {target_text(one)}."
    if of_copies:
        missing = [misses_text({**one, "metrics": one["scores"]}, found["targets"]) for one in of_copies]
        yield f"No small copy of it meets every target: {'; '.join(missing)}."
    elif work.makes_copies and copy is None and goal["value"] is not None:
        yield "There is no finished small copy of it."
    if gaps := outcome.get("gap_analysis"):
        groups = how_many(gaps["failure_groups"], "group")
        yield f"The gap analysis{_whose(work, gaps, bool(tried))} found {groups} of failures."
    if mined := outcome.get("mining"):
        yield f"It has mined {how_many(mined['mined'], 'row')} from the data pool."
    if made := outcome.get("generation"):
        rows = f", which are {how_many(made['rows'], 'training row')}" if made["rows"] else ""
        yield f"It has made {how_many(made['images'], 'synthetic image')} of {listed(made['groups'])}{rows}."
        if made.get("reason"):
            yield _sentence(f"the reason is: {made['reason']}")


def _how_the_targets_stand(targets: Mapping[str, Mapping[str, Any]]) -> str:
    """Whether the targets were met, as the start of a sentence; empty for a plan without a target."""
    met = [bool(one["met"]) for one in targets.values() if one["target"] is not None]
    if not met:
        return ""
    if len(met) == 1:
        return f"**The target was {'met' if met[0] else 'not met'}:** "
    said = (
        "Every target was met"
        if all(met)
        else "Not every target was met"
        if any(met)
        else "No target was met"
    )
    return f"**{said}:** "


def _engine_of(
    work: PlannedWork, copy: Mapping[str, Any], targets: Mapping[str, Mapping[str, Any]]
) -> Iterator[str]:
    """What was measured of the engine of the small copy, beside the limits of the user."""
    measured = copy["measured"]
    limited = [one for name, one in targets.items() if name != ACCURACY and one["metric"] in measured]
    told = [target_text(one) for one in limited]
    told = told or [f"{one} is {number_text(measured[one])}" for one in shown_of_engine(work, measured)]
    if told:
        yield f"Its engine was measured on {copy['measured_on']}: {'; '.join(told)}."


def _whose(work: PlannedWork, gaps: Mapping[str, Any], searched: bool) -> str:
    """Whose failures a gap analysis found, when the plan has more than one model. ``searched``: the best one
    comes from a search, which analyses nothing."""
    if not work.trains:
        return ""
    if gaps["checkpoint"] == START:
        return " of the start model"
    return f" of {'the model before the search' if searched else model_text(work)}"


def _test_set(work: PlannedWork, found: Mapping[str, Any]) -> str:
    """The score of the test set, or why there is none; empty when the user has given no test set."""
    test, model = found["test"], "the small copy" if _delivered_copy(found) else model_text(work)
    score = test["score"]
    if test["test_set"] == TEST_NOT_GIVEN:
        return ""
    if score is None or "winner" not in score:
        return f"Test set: {test['test_set']}."
    others = {"the model that it was made from": score.get("original"), "the start model": score["baseline"]}
    told = [
        f"{model} has {score['metric']} {score['winner']:.3f}",
        *(f"{name} {value:.3f}" for name, value in others.items() if value is not None),
    ]
    text = f"On the test set, which has decided nothing, {_clauses(told)}."
    if before := score.get("taken_from"):
        text += f" The score is the one of {listed(before)}, because the model is the same."
    if (used := score.get("times_used") or 1) > 1:
        text += f" {used} plans have used this test set by now, which makes its score a weaker proof."
    return text


def round_cost_text(cost: Mapping[str, Any]) -> str:
    """What one round has used, as a clause to put after the sentence about the round: its GPU-hours, its
    hours and the planning model's tokens, each when it is known. Empty when none is."""
    used = [f"{cost['gpu_hours']:.2f} GPU-hours"] if cost.get("gpu_hours") is not None else []
    if cost.get("wall_hours") is not None:
        used.append(f"{cost['wall_hours']:.2f} hours")
    if cost.get("planning_model"):
        used.append(_tokens_text(cost["planning_model"]))
    return f"; it used {listed(used)}" if used else ""


def _cost(hours: Mapping[str, float], usage: Mapping[str, int] | None) -> str:
    """``usage``: the planning model's calls and tokens; None when nobody counted them."""
    more = f", plus {hours['test_set']:.2f} for the test set" if hours["test_set"] else ""
    tokens = f", and {_tokens_text(usage)}" if usage else ""
    return f"It used {hours['used']:.2f} of {hours['budget']:g} GPU-hours{more}{tokens}."


def _tokens_text(usage: Mapping[str, int]) -> str:
    total = usage["input_tokens"] + usage["output_tokens"]
    return f"{total:,} planning-model tokens in {how_many(usage['calls'], 'call')}"


def _files(found: Mapping[str, Any]) -> str:
    """Where everything is."""
    things = ["the report"]
    if found["model"]:
        things.insert(0, f"the model ({found['model_size']['text']})")
    if len(found["files"]) > bool(found["model"]):
        things.append("the other files")
    are = "is" if len(things) == 1 else "are"
    return _sentence(f"{listed(things)} {are} in the folder {found['directory']}")


def _clauses(clauses: Sequence[str]) -> str:
    """``a, b, and c``: for longer parts of a sentence."""
    return ", and ".join(filter(None, [", ".join(clauses[:-1]), clauses[-1]]))


def _sentence(text: str) -> str:
    """``text`` as a sentence of its own."""
    return f"{text[0].upper()}{text[1:]}."


__all__ = [
    "ended_text",
    "limits_text",
    "model_text",
    "reaches",
    "round_cost_text",
    "score_text",
    "shown_of_engine",
    "why",
]
