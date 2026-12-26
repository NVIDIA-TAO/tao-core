# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI says in the chat about a CV plan.

Every number comes from the results that KHAI has saved, never from an agent. A round, a trial of a search, a
small copy of the model and a gear get one sentence each, without its full stop. The end of a plan gets two
short paragraphs: the result, and then what it took and where it is.
"""

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

from khai.core.workflow.names import PlanStatus, StepType
from khai.core.workflow.references import has_reference
from khai.harness.cv.approval import duration_text
from khai.harness.cv.plan.copies import LOCAL, PRECISIONS
from khai.harness.cv.plan.results import misses_text, number_text, target_text
from khai.harness.cv.plan.spec import (
    EXTRA_GEARS,
    EXTRA_STEPS,
    HPO_GEAR,
    MINED_ROWS,
    MODEL_GEAR,
    TEST_SET_HOURS,
    WHY_NOT,
    PlannedWork,
    kind_of,
)
from khai.harness.cv.report.record import START, TEST_NOT_GIVEN, settings_text
from khai.harness.cv.targets import ACCURACY, LATENCY_METRIC, MEMORY_METRIC, wanted
from khai.harness.workflow.plans.records import Plan
from khai.harness.workflow.store import FAILED_ROUND

# Why the work went no further: the reasons of a run, and the names that the report has for some of them
_WHY = {
    "completed": "every step has run",
    "target_met": "the target is met",
    "accuracy_met": "the model is accurate enough",
    "max_rounds": "every round has run",
    "max_trials": "every trial has run",
    "no_settings_left": "the search has no other settings to try",
    "no_failures": "the gap analysis found nothing left to fix",
    "needs_review": "there is a kind of failure that no rule covers",
    "no_data_left": "no new row was found to train on",
    "no_fit": "no small copy of the model meets every target",
    "budget": "the GPU budget is used up",
    "wall_clock": "its time is up",
    "wall_time": "its time is up",
    "user": "the user stopped it",
    "user_stop": "the user stopped it",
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
    if mined := rounds.get(MINED_ROWS):
        text.append(
            "Before a round mines, an agent looks at the failures. It may limit how many rows the round"
            f" takes, to between {mined['min']:,} and {mined['max']:,}. It has no say when you give a number"
            " yourself, or say that you want no limit."
        )
    text += [_step_text(uses, one) for uses, one in (constraints.get(EXTRA_STEPS) or {}).items()]
    gears, deployment = constraints.get(EXTRA_GEARS) or {}, constraints.get("deployment")
    if search := gears.get(HPO_GEAR):
        text.append(_search_text(search, gpus))
    if copies := gears.get(MODEL_GEAR):
        text.append(_copies_text(copies, deployment["target"]))
    if hours := budget.get(TEST_SET_HOURS):
        more = f"{hours:g} GPU-hour{'' if hours == 1 else 's'}"
        text.append(f"The score on the test set comes last, and may use {more} on top of that.")
    if deployment and MODEL_GEAR not in gears:
        target = ", ".join(map(str, deployment["target"].values()))
        text.append(f"The plan keeps your deployment target ({target}), but makes no file for it.")
        if reasons := deployment.get(WHY_NOT):
            text.append(f"KHAI cannot build an engine for it here: {'; '.join(reasons)}.")
        else:
            text.append("If you want an engine for it, ask for small copies of the model (the Model Gear).")
    return " ".join(text)


def _step_text(uses: str, step: Mapping[str, Any]) -> str:
    """What the plan does with a step of the site's own skills."""
    settings = {name: one for name, one in step["settings"].items() if not has_reference(one)}
    said = [
        settings_text(settings) if settings else "",
        _count(step["gpus"], "GPU") if step["gpus"] else "no GPU",
        "an agent does it" if step["type"] == StepType.AGENT.value else "",
        f"it calls {_and(step['servers'])}" if step.get("servers") else "",
    ]
    purpose = " ".join(step["purpose"].split()).rstrip(".")
    details = "; ".join(filter(None, said))
    return f'It also runs {uses}, a step that this site has added: "{purpose}" ({details}).'


def _search_text(search: Mapping[str, Any], gpus: int | None) -> str:
    """What the search for better training settings may do. ``gpus``: how many the other steps get."""
    each = "one training"
    if search["epochs"]:
        each += f" of {_count(search['epochs'], 'epoch')}"
    if search["gpus_per_trial"] != gpus:
        each += f" on {_count(search['gpus_per_trial'], 'GPU')}"
    names = _and(sorted(search["space"]["params"]))
    return (
        "Unless the target is met by then, it may go on with a search for better training settings (HPO) of"
        f" at most {_count(search['trials'], 'trial')}. A trial is {each} with other values of {names}."
    )


def _copies_text(copies: Mapping[str, Any], place: Mapping[str, Any]) -> str:
    """What the Model Gear may do. ``place``: where the model will run."""
    gpu = "the GPU that the plan runs on" if place["device"] == LOCAL else f"the GPU {place['device']}"
    precisions = " and then at ".join(copies[PRECISIONS])
    return (
        f"For your deployment it may make small copies of its best model, at {precisions}. It builds a"
        f" TensorRT engine of each copy and measures it on {gpu}. The first copy that meets every target is"
        " the result. KHAI scores the copy, not its engine."
    )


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
    name, effect = f"round {made['iteration']} of {work.rounds}", made["effect"]
    if state == FAILED_ROUND:
        return f"{name} has failed, and the plan goes on with the best model so far: {effect['failed']}"
    scored = _reaches(work, effect)
    if not scored:
        reason = effect["check"]["cause"]
        return f"{name} has trained no model" + (f", because {why(reason, work)}" if reason else "")
    return f"{name} has trained a model on {_count(made['action']['trained_rows'], 'row')}, which {scored}"


def trial_text(work: PlannedWork, state: str, made: Mapping[str, Any]) -> str:
    """What a trial of a search has brought; empty for one that was stopped before it had a score. ``made``:
    its record."""
    settings = settings_text(made["action"]["settings"])
    name = f"trial {made['iteration']} of {work.extra_gears[HPO_GEAR]['trials']} ({settings})"
    if state == FAILED_ROUND:
        return f"{name} has failed, and the search goes on: {made['effect']['failed']}"
    scored = _reaches(work, made["effect"])
    return f"{name} {scored}" if scored else ""


def copy_text(work: PlannedWork, state: str, made: Mapping[str, Any]) -> str:
    """What a small copy of the model has brought; empty for one that was stopped before it was measured.
    ``made``: its record."""
    copy, effect = made["copy"], made["effect"]
    number = len(work.extra_gears[MODEL_GEAR][PRECISIONS])
    name = f"small copy {made['iteration']} of {number} ({copy['precision']})"
    if state == FAILED_ROUND:
        return f"{name} has failed, and the plan goes on without it: {effect['failed']}"
    metric = work.targets[ACCURACY]["metric"]
    before, after = effect["metric_before"].get(metric), effect["metric_after"].get(metric)
    if after is None or copy["misses"] is None:
        return ""
    model = "" if before is None else f", and the model that it was made from {before:.3f}"
    measured = copy["measured"]
    engine = [f"{one} {number_text(measured[one])}" for one in _shown_of_engine(work, measured)]
    fast = f"; its engine has {_and(engine)}" if engine else ""
    text = f"{name} has {metric} {after:.3f} on the proxy set{model}{fast}"
    if not work.has_target:
        return text
    misses = f"misses the target for {_and(copy['misses'])}" if copy["misses"] else "meets every target"
    return f"{text}. It {misses}"


def _shown_of_engine(work: PlannedWork, measured: Collection[str]) -> list[str]:
    """The numbers of an engine that the user hears of: those with a limit, or else the two that people ask
    for first."""
    limited = [one["metric"] for one in work.targets.values() if one["metric"] in measured]
    return list(dict.fromkeys(limited)) or [one for one in (LATENCY_METRIC, MEMORY_METRIC) if one in measured]


def _reaches(work: PlannedWork, effect: Mapping[str, Any]) -> str:
    """How good the model of a round is, beside the best one before it; empty without a score."""
    metric = work.targets[ACCURACY]["metric"]
    before, after = effect["metric_before"].get(metric), effect["metric_after"].get(metric)
    if after is None:
        return ""
    earlier = "" if before is None else f"; the best one before it had {before:.3f}"
    return f"reaches {metric} {after:.3f} on the proxy set{earlier}"


def gear_text(
    work: PlannedWork,
    gear: str,
    model: str,
    stop: str,
    judged: Mapping[str, Mapping[str, Any]],
    better: bool = True,
) -> str:
    """What a gear has brought. ``stop``: why it has ended, as the report names it. ``judged``: the targets
    with the values of its best result. ``better``: for a search, whether a trial was better than the model
    before it."""
    searched, copied = kind_of(gear) == HPO_GEAR, kind_of(gear) == MODEL_GEAR
    what = "the search for better training settings" if searched else f"the work with the model {model}"
    if copied:
        what = f"the work on small copies of the model {model}"
    text = f"{what} has ended, because {why(stop, work)}"
    goal = judged[ACCURACY]
    if goal["value"] is None:
        return text
    if searched and not better:
        return f"{text}: no trial was better than the model before it, which reaches {_score(goal)}"
    return f"{text}: {'the small copy' if copied else _model(work, 'its')} reaches {_score(goal)}"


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
    result = [_how_it_ended(plan, work), *_result(work, found), _test_set(work, found)]
    rest = [_cost(found["gpu_hours"]), _files(found)]
    if plan.status is not PlanStatus.FAILED:
        if found["next"]:
            rest.append(f"What you can do next: {'; '.join(found['next'])}.")
        if found.get("can_continue") and (found["next"] or plan.status is PlanStatus.STOPPED):
            rest.append("A new plan can go on from this one. It does not repeat the finished steps.")
    return "\n\n".join(" ".join(filter(None, block)) for block in (result, rest))


def _how_it_ended(plan: Plan, work: PlannedWork) -> str:
    if plan.status is PlanStatus.FAILED:
        return ""  # the chat has said so, with the error
    over = {
        "round": _rounds_over(plan.delivery) if work.is_loop else 0,
        "trial": sum(map(_is_over, plan.delivery.get("trials") or ())),
        "small copy": sum(map(_is_over, plan.delivery.get("copies") or ())),
    }
    ran = [_count(number, thing) for thing, number in over.items() if number]
    after = f" after {_and(ran)}" if ran else ""
    if plan.status is PlanStatus.STOPPED:
        return f"Plan {plan.plan_id} was stopped{after}."
    if plan.status is PlanStatus.CANDIDATE_FOUND:
        return f"Plan {plan.plan_id} has ended{after}."  # the next sentence says that the target was met
    return f"Plan {plan.plan_id} has ended{after}, because {why(plan.delivery['stop'], work)}."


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
        model = f"the small copy at {copy['precision']}" if copy else _model(work)
        yield _sentence(f"{said}{model} reaches {_score(goal)}")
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
        scored = f"{_model(work)} was not scored on the proxy set"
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
        groups = _count(gaps["failure_groups"], "group")
        yield f"The gap analysis{_whose(work, gaps, bool(tried))} found {groups} of failures."
    if mined := outcome.get("mining"):
        yield f"It has mined {_count(mined['mined'], 'row')} from the data pool."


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
    told = told or [f"{one} is {number_text(measured[one])}" for one in _shown_of_engine(work, measured)]
    if told:
        yield f"Its engine was measured on {copy['measured_on']}: {'; '.join(told)}."


def _whose(work: PlannedWork, gaps: Mapping[str, Any], searched: bool) -> str:
    """Whose failures a gap analysis found, when the plan has more than one model. ``searched``: the best one
    comes from a search, which analyses nothing."""
    if not work.trains:
        return ""
    if gaps["checkpoint"] == START:
        return " of the start model"
    return f" of {'the model before the search' if searched else _model(work)}"


def _test_set(work: PlannedWork, found: Mapping[str, Any]) -> str:
    """The score of the test set, or why there is none; empty when the user has given no test set."""
    test, model = found["test"], "the small copy" if _delivered_copy(found) else _model(work)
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
    text = f"On the test set, which has decided nothing, {_listed(told)}."
    if before := score.get("taken_from"):
        text += f" The score is the one of {_and(before)}, because the model is the same."
    if (used := score.get("times_used") or 1) > 1:
        text += f" {used} plans have used this test set by now, which makes its score a weaker proof."
    return text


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


def _listed(clauses: Sequence[str]) -> str:
    """``a, b, and c``: for longer parts of a sentence."""
    return ", and ".join(filter(None, [", ".join(clauses[:-1]), clauses[-1]]))


def _count(number: int, thing: str) -> str:
    several = f"{thing[:-1]}ies" if thing.endswith("y") else f"{thing}s"
    return f"{number:,} {thing if number == 1 else several}"


def _sentence(text: str) -> str:
    """``text`` as a sentence of its own."""
    return f"{text[0].upper()}{text[1:]}."


__all__ = ["copy_text", "ended_text", "gear_text", "limits_text", "round_text", "trial_text", "why"]
